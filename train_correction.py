"""Stage-B trainer for Top-1 N/C-preserving E/non-E correction head, Kill Test control, and C1-C4 ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from analyze_errors import (
    conditional_probabilities,
    fit_binary_temperature,
    lexical_jaccard,
    nli_metrics,
    oracle_diagnostics,
    overlap_false_entailment,
    pair_both_correct,
    softmax,
)
from nli.conditional_correction import (
    AlignScalarHead,
    BinaryTempBiasHead,
    ConstantBiasHead,
    FrozenModernBertCorrection,
    KLConstraintDual,
    LossNormalizers,
    MatchedMeanScalarHead,
    MeanThreeLogitResidual,
    apply_conditional_temperature,
    bernoulli_kl_from_logits,
    conditional_correction_loss,
    three_class_kl_from_logits,
)
from nli.data import (
    Example,
    PairUnitCollator,
    UnitDataset,
    ValidatedPair,
    build_epoch_units,
    encode_with_content_masks,
    filter_untruncated_pairs,
    load_prepared_records,
    load_validated_pairs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("nli.train_correction")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name in sorted(module.state_dict().keys()):
        t = module.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def make_head_optimizer(model: torch.nn.Module, lr: float = 3e-4, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 or name.endswith(".bias") else decay).append(p)
    if not decay and not no_decay:
        raise ValueError("No trainable parameters in correction head.")
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def build_correction_head(
    variant: str,
    d: int,
    *,
    k: int = 128,
    rmax: float = 4.0,
    dropout: float = 0.1,
    uniform_align: bool = False,
    use_negation: bool = True,
) -> torch.nn.Module:
    if variant == "top1_align":
        return AlignScalarHead(
            d=d,
            k=k,
            rmax=rmax,
            dropout=dropout,
            out_dim=1,
            uniform_align=uniform_align,
            use_negation=use_negation,
        )
    if variant == "c4_align_3logit":
        return AlignScalarHead(
            d=d,
            k=k,
            rmax=rmax,
            dropout=dropout,
            out_dim=3,
            uniform_align=uniform_align,
            use_negation=use_negation,
        )
    if variant == "c3_mean_scalar":
        return MatchedMeanScalarHead(d=d, hidden_dim=117, rmax=rmax, dropout=dropout)
    if variant == "c1_bias":
        return ConstantBiasHead(d=d, rmax=rmax)
    if variant == "c2_temp_bias":
        return BinaryTempBiasHead(d=d, rmax=rmax)
    if variant == "kill_control":
        return MeanThreeLogitResidual(d=d)
    raise ValueError(f"Unknown correction variant: {variant}")


def successful_update(
    model: FrozenModernBertCorrection,
    microbatches: Sequence[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: torch.amp.GradScaler,
    dual: Optional[KLConstraintDual],
    device: torch.device,
    *,
    amp_dtype: Optional[torch.dtype] = None,
    lambda_flip: float = 0.2,
    lambda_inv: float = 0.5,
    margin: float = 1.0,
    use_three_class_kl: bool = False,
    pure_ce_only: bool = False,
) -> Dict[str, Any]:
    """Execute one effective optimizer update over accumulated microbatches using global normalizers."""
    if not microbatches:
        raise ValueError("Empty microbatch list.")
    counts = [LossNormalizers.from_meta(b["meta"]) for b in microbatches]
    totals = LossNormalizers(**{key: sum(getattr(c, key) for c in counts) for key in ("id", "cf", "flip", "inv")})

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step_lambda = 0.0 if (dual is None or pure_ce_only) else dual.value
    kappa = 0.01 if dual is None else dual.kappa
    kl_sum, loss_sum = 0.0, 0.0

    for batch in microbatches:
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch["inputs"].items()}
        labels = batch["labels"].to(device)
        meta = {k: v.to(device) for k, v in batch["meta"].items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(**inputs)
            res = conditional_correction_loss(
                outputs,
                labels,
                meta,
                dual_lambda=step_lambda,
                kappa=kappa,
                lambda_flip=0.0 if pure_ce_only else lambda_flip,
                lambda_inv=0.0 if pure_ce_only else lambda_inv,
                margin=margin,
                use_three_class_kl=use_three_class_kl,
                normalizers=totals,
            )
        scaler.scale(res["loss"]).backward()
        kl_sum += float(res["kl_sum"].item())
        loss_sum += float(res["loss"].detach().item())

    scaler.unscale_(optimizer)
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    if not scaler.is_enabled() and not bool(torch.isfinite(grad_norm)):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Nonfinite gradient with GradScaler disabled.")

    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    applied = scaler.get_scale() >= before
    if applied and scheduler is not None:
        scheduler.step()
    if dual is not None and not pure_ce_only:
        dual.update(kl_sum, totals.id, successful_step=applied)
    optimizer.zero_grad(set_to_none=True)
    return {
        "optimizer_applied": applied,
        "loss": loss_sum,
        "id_kl": kl_sum / max(1, totals.id),
        "dual_lambda": dual.value if dual is not None else 0.0,
        "gradient_norm": float(grad_norm.detach().item()),
    }


@torch.no_grad()
def predict_records(
    model: FrozenModernBertCorrection,
    tokenizer,
    premises: Sequence[str],
    hypotheses: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 64,
    max_length: int = 256,
    amp_dtype: Optional[torch.dtype] = None,
    T_E: float = 1.0,
) -> Dict[str, np.ndarray]:
    model.eval()
    logits_list, logits0_list, a0_list, a_list, r_list, kl_list = [], [], [], [], [], []
    use_3class_kl = model.out_dim == 3

    for start in range(0, len(premises), batch_size):
        end = min(len(premises), start + batch_size)
        enc = encode_with_content_masks(
            tokenizer,
            premises[start:end],
            hypotheses[start:end],
            max_length=max_length,
            pad_to_multiple_of=8,
        )
        inputs = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(**inputs)
        logits0 = out["logits0"].float()
        a = out["a"].float()
        if abs(T_E - 1.0) > 1e-9 and model.out_dim == 1:
            logits = apply_conditional_temperature(a, logits0[:, 1:], T_E=T_E)
            a_eff = a / float(T_E)
        else:
            logits = out["logits"].float()
            a_eff = a
        if use_3class_kl:
            kl = three_class_kl_from_logits(logits0, logits)
        else:
            kl = bernoulli_kl_from_logits(out["a0"].float(), a_eff)

        logits_list.append(logits.cpu().numpy())
        logits0_list.append(logits0.cpu().numpy())
        a0_list.append(out["a0"].float().cpu().numpy())
        a_list.append(a_eff.cpu().numpy())
        r_list.append(out["r"].float().cpu().numpy())
        kl_list.append(kl.cpu().numpy())

    logits_np = np.concatenate(logits_list, axis=0)
    logits0_np = np.concatenate(logits0_list, axis=0)
    return {
        "logits": logits_np,
        "logits0": logits0_np,
        "probs": softmax(logits_np),
        "probs0": softmax(logits0_np),
        "a0": np.concatenate(a0_list, axis=0),
        "a": np.concatenate(a_list, axis=0),
        "r": np.concatenate(r_list, axis=0),
        "kl": np.concatenate(kl_list, axis=0),
    }


def evaluate_cf_pairs(
    model: FrozenModernBertCorrection,
    tokenizer,
    pairs: Sequence[ValidatedPair],
    device: torch.device,
    *,
    batch_size: int = 64,
    max_length: int = 256,
    amp_dtype: Optional[torch.dtype] = None,
    T_E: float = 1.0,
) -> Dict[str, Any]:
    if not pairs:
        return {"count": 0}
    premises, hypotheses, labels, idx_pairs = [], [], [], []
    for p in pairs:
        i0 = len(labels)
        premises.append(p.original.premise)
        hypotheses.append(p.original.hypothesis)
        labels.append(p.original.label)
        i1 = len(labels)
        premises.append(p.edited.premise)
        hypotheses.append(p.edited.hypothesis)
        labels.append(p.edited.label)
        idx_pairs.append((i0, i1))
    pred = predict_records(
        model, tokenizer, premises, hypotheses, device, batch_size=batch_size, max_length=max_length, amp_dtype=amp_dtype, T_E=T_E
    )
    jacc = [lexical_jaccard(p, h) for p, h in zip(premises, hypotheses)]
    return {
        "count": len(pairs),
        "both_correct": pair_both_correct(pred["probs"], labels, idx_pairs),
        "base_both_correct": pair_both_correct(pred["probs0"], labels, idx_pairs),
        "endpoint_metrics": nli_metrics(pred["probs"], labels),
        "high_overlap_false_e": overlap_false_entailment(pred["probs"], labels, jacc),
        "base_high_overlap_false_e": overlap_false_entailment(pred["probs0"], labels, jacc),
        "oracle_upper_bound": oracle_diagnostics(pred["logits0"], labels, rmax=4.0),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Stage-B N/C-preserving correction head or Kill-Test/C1-C4 controls.")
    p.add_argument("--base-model-dir", type=str, required=True, help="Directory of fine-tuned HF base model (best_hf_model)")
    p.add_argument("--T0", type=float, default=None, help="Base calibration temperature (defaults to reading calibration.json)")
    p.add_argument("--prepared-data-dir", type=str, required=True, help="Directory containing mnli/mnli_{fit,select,cal_b}.jsonl")
    p.add_argument("--cf-train-path", type=str, required=True, help="Validated counterfactual/equiv pairs JSONL for training")
    p.add_argument("--cf-select-path", type=str, default=None, help="Validated CF pairs JSONL for checkpoint selection")
    p.add_argument(
        "--variant",
        choices=["top1_align", "kill_control", "c1_bias", "c2_temp_bias", "c3_mean_scalar", "c4_align_3logit"],
        default="top1_align",
    )
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--rmax", type=float, default=4.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--uniform-align", action="store_true", help="D4 ablation: uniform premise attention")
    p.add_argument("--no-negation", action="store_true", help="D5 ablation: drop explicit negation alignment channels")

    p.add_argument("--max-id-anchors", type=int, default=None, help="Optional cap on fit ID anchor pool (e.g. 8192 for Kill Test)")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--units-per-microbatch", type=int, default=16, help="Units per microbatch (2=16GB, 4=24GB, 16=80GB)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-updates", type=int, default=None, help="Optional update cap (e.g. 320 for Kill Test)")
    p.add_argument("--eval-every", type=int, default=125)

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--lambda-flip", type=float, default=0.2)
    p.add_argument("--lambda-inv", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--kappa", type=float, default=0.01)
    p.add_argument("--dual-init", type=float, default=1.0)
    p.add_argument("--dual-lr", type=float, default=0.01)
    p.add_argument("--no-kl-dual", action="store_true", help="D3 ablation: disable KL dual constraint")
    p.add_argument("--fit-binary-temp", action="store_true", help="B4: fit conditional T_E on cal_b with ID guardrail")

    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--output-dir", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type != "cuda" or args.amp == "none":
        amp_dtype = None
    elif args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    T0 = args.T0
    if T0 is None:
        cal_json = os.path.join(os.path.dirname(os.path.abspath(args.base_model_dir)), "calibration.json")
        if os.path.exists(cal_json):
            with open(cal_json, "r", encoding="utf-8") as f:
                T0 = float(json.load(f).get("T0", 1.0))
        else:
            T0 = 1.0
    logger.info("Loading frozen base from %s (T0=%.5f)", args.base_model_dir, T0)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir)
    base_model = AutoModelForSequenceClassification.from_pretrained(args.base_model_dir)
    if hasattr(base_model.config, "reference_compile"):
        base_model.config.reference_compile = False
    base_hash_before = state_dict_sha256(base_model)

    head = build_correction_head(
        args.variant,
        int(base_model.config.hidden_size),
        k=args.k,
        rmax=args.rmax,
        dropout=args.dropout,
        uniform_align=args.uniform_align,
        use_negation=not args.no_negation,
    )
    model = FrozenModernBertCorrection(base_model, T0=T0, head=head).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Variant=%s | Trainable head params=%d | AMP=%s", args.variant, trainable_params, amp_dtype)

    # Load ID anchors, select, cal_b, and validated CF pairs.
    fit_rows = load_prepared_records(
        os.path.join(args.prepared_data_dir, "mnli", "mnli_fit.jsonl"), max_samples=args.max_id_anchors
    )
    id_examples = [
        Example(
            id=str(r.get("id", i)),
            family_id=str(r["family_id"]),
            premise=str(r["premise"]),
            hypothesis=str(r["hypothesis"]),
            label=int(r["label"]),
            is_id=True,
        )
        for i, r in enumerate(fit_rows)
    ]
    sel_rows = load_prepared_records(os.path.join(args.prepared_data_dir, "mnli", "mnli_select.jsonl"))
    sel_p = [str(r["premise"]) for r in sel_rows]
    sel_h = [str(r["hypothesis"]) for r in sel_rows]
    sel_y = [int(r["label"]) for r in sel_rows]

    flip_train, equiv_train = load_validated_pairs(args.cf_train_path)
    flip_train, rej_f = filter_untruncated_pairs(flip_train, tokenizer, max_length=args.max_length)
    equiv_train, rej_e = filter_untruncated_pairs(equiv_train, tokenizer, max_length=args.max_length)
    logger.info("Train CF pairs: flip=%d (rejected=%d), equiv=%d (rejected=%d)", len(flip_train), rej_f, len(equiv_train), rej_e)

    flip_sel, equiv_sel = ([], [])
    if args.cf_select_path and os.path.exists(args.cf_select_path):
        flip_sel, equiv_sel = load_validated_pairs(args.cf_select_path)
        flip_sel, _ = filter_untruncated_pairs(flip_sel, tokenizer, max_length=args.max_length)
        equiv_sel, _ = filter_untruncated_pairs(equiv_sel, tokenizer, max_length=args.max_length)

    # Step-0 baseline & oracle pre-check
    step0_sel = predict_records(model, tokenizer, sel_p, sel_h, device, max_length=args.max_length, amp_dtype=amp_dtype)
    base_sel_metrics = nli_metrics(step0_sel["probs0"], sel_y)
    base_sel_oracle = oracle_diagnostics(step0_sel["logits0"], sel_y, rmax=args.rmax)
    step0_cf_flip = evaluate_cf_pairs(model, tokenizer, flip_sel, device, max_length=args.max_length, amp_dtype=amp_dtype)
    logger.info(
        "Step 0 select: base_acc=%.4f macro_f1=%.4f | oracle_rmax=%.4f (fixable_share=%s)",
        base_sel_metrics["accuracy"],
        base_sel_metrics["macro_f1"],
        base_sel_oracle["oracle_accuracy_rmax"],
        base_sel_oracle["fixable_error_share_rmax"],
    )

    optimizer = make_head_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    first_units = build_epoch_units(id_examples, flip_train, equiv_train, seed=args.seed, epoch=0)
    micro_per_epoch = max(1, (len(first_units) + args.units_per_microbatch - 1) // args.units_per_microbatch)
    updates_per_epoch = max(1, (micro_per_epoch + args.grad_accum - 1) // args.grad_accum)
    planned_updates = updates_per_epoch * args.epochs
    total_updates = min(planned_updates, args.max_updates) if args.max_updates else planned_updates
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_updates * args.warmup_ratio), num_training_steps=total_updates
    )
    use_dual = (not args.no_kl_dual) and (args.variant != "kill_control")
    dual = KLConstraintDual(value=args.dual_init, kappa=args.kappa, dual_lr=args.dual_lr) if use_dual else None
    pure_ce_only = args.variant == "kill_control"
    use_3class_kl = model.out_dim == 3

    collator = PairUnitCollator(tokenizer, max_length=args.max_length, pad_to_multiple_of=8)
    best_head_path = os.path.join(args.output_dir, "best_correction_head.pt")
    best_key: Optional[Tuple[float, float, float, int]] = None
    best_eval_record: Optional[Dict[str, Any]] = None

    def _run_select_eval(update_idx: int) -> None:
        nonlocal best_key, best_eval_record
        pred = predict_records(model, tokenizer, sel_p, sel_h, device, max_length=args.max_length, amp_dtype=amp_dtype)
        m = nli_metrics(pred["probs"], sel_y)
        mean_kl = float(pred["kl"].mean())
        cf_f = evaluate_cf_pairs(model, tokenizer, flip_sel, device, max_length=args.max_length, amp_dtype=amp_dtype)
        cf_e = evaluate_cf_pairs(model, tokenizer, equiv_sel, device, max_length=args.max_length, amp_dtype=amp_dtype)
        sel_jacc = [lexical_jaccard(p, h) for p, h in zip(sel_p, sel_h)]
        sel_fe = overlap_false_entailment(pred["probs"], sel_y, sel_jacc)

        passes_id = (
            m["accuracy"] >= base_sel_metrics["accuracy"] - 0.003
            and m["macro_f1"] >= base_sel_metrics["macro_f1"] - 0.003
            and (mean_kl <= args.kappa + 1e-6 or not use_dual)
        )
        flip_score = float(cf_f.get("both_correct") or 0.0)
        fe_rate = float(cf_f.get("high_overlap_false_e", {}).get("false_e_rate") or sel_fe.get("false_e_rate") or 1.0)
        cand_key = (flip_score, -fe_rate, -m["nll"], -update_idx)
        logger.info(
            "Update %d | select acc=%.4f f1=%.4f kl=%.5f | flip_both=%.4f | fe=%.4f | pass=%s",
            update_idx,
            m["accuracy"],
            m["macro_f1"],
            mean_kl,
            flip_score,
            fe_rate,
            passes_id,
        )
        if passes_id and (best_key is None or cand_key > best_key):
            best_key = cand_key
            best_eval_record = {
                "update": update_idx,
                "select_metrics": m,
                "select_mean_kl": mean_kl,
                "select_high_overlap_false_e": sel_fe,
                "cf_select_flip": cf_f,
                "cf_select_equiv": cf_e,
            }
            torch.save(
                {
                    "variant": args.variant,
                    "head_state_dict": model.correction.state_dict(),
                    "T0": T0,
                    "T_E": 1.0,
                    "update": update_idx,
                    "dual_state_dict": dual.state_dict() if dual else None,
                    "args": vars(args),
                },
                best_head_path,
            )

    t0 = time.time()
    global_updates = 0
    stop_early = False

    for epoch in range(args.epochs):
        if stop_early:
            break
        units = first_units if epoch == 0 else build_epoch_units(id_examples, flip_train, equiv_train, seed=args.seed, epoch=epoch)
        loader = DataLoader(UnitDataset(units), batch_size=args.units_per_microbatch, shuffle=False, collate_fn=collator)
        buf: List[Dict[str, Any]] = []
        for batch in loader:
            buf.append(batch)
            if len(buf) == args.grad_accum:
                successful_update(
                    model,
                    buf,
                    optimizer,
                    scheduler,
                    scaler,
                    dual,
                    device,
                    amp_dtype=amp_dtype,
                    lambda_flip=args.lambda_flip,
                    lambda_inv=args.lambda_inv,
                    margin=args.margin,
                    use_three_class_kl=use_3class_kl,
                    pure_ce_only=pure_ce_only,
                )
                buf.clear()
                global_updates += 1
                if args.eval_every > 0 and global_updates % args.eval_every == 0:
                    _run_select_eval(global_updates)
                if args.max_updates and global_updates >= args.max_updates:
                    stop_early = True
                    break
        if buf and not stop_early:
            successful_update(
                model,
                buf,
                optimizer,
                scheduler,
                scaler,
                dual,
                device,
                amp_dtype=amp_dtype,
                lambda_flip=args.lambda_flip,
                lambda_inv=args.lambda_inv,
                margin=args.margin,
                use_three_class_kl=use_3class_kl,
                pure_ce_only=pure_ce_only,
            )
            buf.clear()
            global_updates += 1
        _run_select_eval(global_updates)

    # Verify frozen base weights remained bit-identical.
    base_hash_after = state_dict_sha256(model.base)
    if base_hash_before != base_hash_after:
        raise RuntimeError("Frozen base weight hash changed during Stage-B training!")

    # Optional B4 conditional binary temperature calibration on cal_b with ID guardrail.
    T_E = 1.0
    cal_b_report = None
    if os.path.exists(best_head_path):
        saved = torch.load(best_head_path, map_location=device, weights_only=False)
        model.correction.load_state_dict(saved["head_state_dict"])
        if args.fit_binary_temp and model.out_dim == 1:
            cal_b_path = os.path.join(args.prepared_data_dir, "mnli", "mnli_cal_b.jsonl")
            if os.path.exists(cal_b_path):
                cal_rows = load_prepared_records(cal_b_path)
                cb_pred = predict_records(
                    model,
                    tokenizer,
                    [str(r["premise"]) for r in cal_rows],
                    [str(r["hypothesis"]) for r in cal_rows],
                    device,
                    max_length=args.max_length,
                    amp_dtype=amp_dtype,
                )
                cand_te = fit_binary_temperature(cb_pred["a"], [int(r["label"]) for r in cal_rows])
                sel_before = predict_records(model, tokenizer, sel_p, sel_h, device, max_length=args.max_length, amp_dtype=amp_dtype, T_E=1.0)
                sel_after = predict_records(model, tokenizer, sel_p, sel_h, device, max_length=args.max_length, amp_dtype=amp_dtype, T_E=cand_te)
                mb = nli_metrics(sel_before["probs"], sel_y)
                ma = nli_metrics(sel_after["probs"], sel_y)
                accept = (
                    ma["accuracy"] >= base_sel_metrics["accuracy"] - 0.003
                    and ma["macro_f1"] >= base_sel_metrics["macro_f1"] - 0.003
                    and ma["nll"] <= mb["nll"] + 1e-6
                )
                T_E = cand_te if accept else 1.0
                cal_b_report = {"candidate_T_E": cand_te, "accepted": accept, "final_T_E": T_E, "select_before": mb, "select_after": ma}
                saved["T_E"] = T_E
                torch.save(saved, best_head_path)

    summary = {
        "variant": args.variant,
        "trainable_params": trainable_params,
        "T0": T0,
        "T_E": T_E,
        "base_hash_verified_unchanged": True,
        "total_updates": global_updates,
        "duration_sec": round(time.time() - t0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0,
        "base_select_metrics": base_sel_metrics,
        "base_select_oracle": base_sel_oracle,
        "step0_cf_select_flip": step0_cf_flip,
        "best_selected": best_eval_record,
        "cal_b_temperature": cal_b_report,
        "delivered_fallback_to_base": best_eval_record is None,
    }
    with open(os.path.join(args.output_dir, "correction_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Saved Stage-B summary to %s", os.path.join(args.output_dir, "correction_summary.json"))


if __name__ == "__main__":
    main()
