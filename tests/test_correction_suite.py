"""Self-contained CPU verification suite for ModernBERT native head, LLRD, Top-1 correction, and metrics.

Zero network / zero GPU / zero legacy-file dependencies so it runs identically on laptop and H100 server.
Verifies every runtime invariant required before GPU training:
  1. ModernBERT native classifier + LLRD parameter grouping + LoRA target selection (no MLP.Wo leak)
  2. AlignScalarHead exact parameter count (361,089 for d=768, k=128)
  3. r=0 zero-init equivalence to native ModernBertForSequenceClassification logits
  4. Exact N:C conditional ratio invariance (<1e-5) after non-zero updates + TV/KL identities
  5. Base weights frozen (grad is None) & bit-identical SHA-256 hash after 2 optimizer steps
  6. Finite gradients in both output layer and early alignment layers
  7. Microbatch accumulation (2x1 vs 1x2) exact loss & gradient equivalence with dropout=0
  8. Right-padding invariance of logits and residuals
  9. Truncated edit-span rejection in PairUnitCollator & negation char-span alignment
  10. KLConstraintDual state_dict roundtrip + skipped-step invariance
  11. Control arms (kill_control, C1, C2, C3, C4) forward/backward smoke tests
  12. Calibration (T0, T_E), oracle_mask (inf & bounded), HANS dual rules, ChaosNLI soft metrics, bootstrap CI
  13. Unix LF line endings on server shell scripts
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from analyze_errors import (
    conditional_probabilities,
    evaluate_hans_by_heuristic,
    fit_binary_temperature,
    fit_global_temperature,
    hans_predictions,
    nli_metrics,
    oracle_diagnostics,
    oracle_mask,
    overlap_false_entailment,
    pair_both_correct,
    paired_accuracy_ci,
    softmax,
)
from nli.conditional_correction import (
    CANONICAL_ID2LABEL,
    AlignScalarHead,
    FrozenModernBertCorrection,
    KLConstraintDual,
    LossNormalizers,
    apply_conditional_temperature,
    bernoulli_kl_from_logits,
    conditional_correction_loss,
    three_class_kl_from_logits,
)
from nli.data import (
    Example,
    PairUnitCollator,
    ValidatedPair,
    build_epoch_units,
    filter_untruncated_pairs,
)
from nli.models import NativeSequenceClassifierNLI, _infer_lora_targets
from nli.optim import ScheduleFreeAdamW
from scripts.generate_cf_vllm import compute_edit_span, wilson_lower_bound, word_edit_distance
from train import build_optimizer, train_and_evaluate
from train_correction import build_correction_head, make_head_optimizer, state_dict_sha256, successful_update


def _make_tiny_modernbert(hidden_size: int = 32, num_layers: int = 2) -> ModernBertForSequenceClassification:
    cfg = ModernBertConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        max_position_embeddings=128,
        local_attention=32,
        global_attn_every_n_layers=2,
        num_labels=3,
        id2label=dict(CANONICAL_ID2LABEL),
        label2id={v: k for k, v in CANONICAL_ID2LABEL.items()},
        classifier_pooling="mean",
        classifier_dropout=0.0,
        attention_dropout=0.0,
        embedding_dropout=0.0,
        mlp_dropout=0.0,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
        reference_compile=False,
    )
    model = ModernBertForSequenceClassification(cfg)
    model.eval()
    return model


def _make_synthetic_batch(batch_size: int = 8, seq_len: int = 16, pad_tail: int = 0) -> dict:
    assert batch_size == 8
    total_len = seq_len + pad_tail
    g = torch.Generator().manual_seed(17)
    core_ids = torch.randint(5, 250, (batch_size, seq_len), generator=g)
    core_ids[:, 0] = 1  # CLS
    core_ids[:, 7] = 2  # SEP
    core_ids[:, seq_len - 1] = 2  # final SEP
    input_ids = torch.zeros((batch_size, total_len), dtype=torch.long)
    input_ids[:, :seq_len] = core_ids
    attention_mask = torch.zeros((batch_size, total_len), dtype=torch.long)
    attention_mask[:, :seq_len] = 1
    premise_mask = torch.zeros((batch_size, total_len), dtype=torch.bool)
    hypothesis_mask = torch.zeros((batch_size, total_len), dtype=torch.bool)
    negation_mask = torch.zeros((batch_size, total_len), dtype=torch.float32)

    premise_mask[:, 1:7] = True
    hypothesis_mask[:, 8 : seq_len - 1] = True
    negation_mask[1, 9] = 1.0
    negation_mask[5, 3] = 1.0

    labels = torch.tensor([0, 1, 2, 0, 0, 2, 1, 1], dtype=torch.long)
    meta = {
        "is_id": torch.tensor([True, True, True, True, False, False, False, False], dtype=torch.bool),
        "flip_pairs": torch.tensor([[4, 5]], dtype=torch.long),
        "inv_pairs": torch.tensor([[6, 7]], dtype=torch.long),
    }
    return {
        "inputs": {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "premise_mask": premise_mask,
            "hypothesis_mask": hypothesis_mask,
            "negation_mask": negation_mask,
        },
        "labels": labels,
        "meta": meta,
    }


def test_align_head_exact_param_count():
    head = AlignScalarHead(d=768, k=128, rmax=4.0, dropout=0.1)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == 361089, f"Expected 361089 params, got {n_params}"


def test_modernbert_lora_targets_and_llrd():
    base = _make_tiny_modernbert(hidden_size=32, num_layers=3)
    targets = _infer_lora_targets(base)
    assert targets == ["attn.Wqkv", "attn.Wo"], f"Unexpected ModernBERT LoRA targets: {targets}"

    wrapped = NativeSequenceClassifierNLI(hf_model=base)
    opt = build_optimizer(wrapped, lr=2e-5, head_lr=1e-4, weight_decay=0.01, llrd=0.95)
    lrs = sorted({round(g["lr"], 10) for g in opt.param_groups})
    assert max(lrs) == 1e-4, f"Expected head lr 1e-4, got {lrs}"
    assert min(lrs) < 2e-5, f"Expected decayed lower-layer lr < 2e-5, got {lrs}"


def test_r0_equivalence_frozen_hash_nc_ratio_and_gradients():
    torch.manual_seed(17)
    base = _make_tiny_modernbert(hidden_size=32, num_layers=2)
    base_hash_0 = state_dict_sha256(base)
    T0 = 1.35
    head = AlignScalarHead(d=32, k=16, rmax=4.0, dropout=0.0)
    model = FrozenModernBertCorrection(base, T0=T0, head=head)
    batch = _make_synthetic_batch(8, 16)

    # 1. r=0 equivalence at initialization
    with torch.no_grad():
        ref_logits = base(
            input_ids=batch["inputs"]["input_ids"], attention_mask=batch["inputs"]["attention_mask"]
        ).logits.float() / T0
        out0 = model(**batch["inputs"])
    assert torch.allclose(out0["r"], torch.zeros_like(out0["r"]), atol=1e-7)
    assert torch.allclose(out0["logits"], ref_logits, atol=1e-5), "r=0 wrapper logits diverge from native ModernBERT!"

    # 2. Verify two optimizer steps keep base frozen & produce finite gradients in early + final layers
    opt = make_head_optimizer(model, lr=1e-2, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    dual = KLConstraintDual(value=1.0, kappa=0.01, warmup_steps=1)
    for _ in range(2):
        info = successful_update(model, [batch], opt, None, scaler, dual, torch.device("cpu"))
        assert info["optimizer_applied"] is True
        assert np.isfinite(info["gradient_norm"]) and info["gradient_norm"] > 0.0

    for p in model.base.parameters():
        assert p.grad is None
    assert state_dict_sha256(model.base) == base_hash_0, "Frozen base weights changed!"

    # Check non-zero gradients reached both early (q_proj) and final (out) layers on a fresh backward
    model.zero_grad(set_to_none=True)
    out = model(**batch["inputs"])
    loss_d = conditional_correction_loss(out, batch["labels"], batch["meta"], dual_lambda=1.0)
    loss_d["loss"].backward()
    assert model.correction.out.weight.grad is not None and torch.isfinite(model.correction.out.weight.grad).all()
    assert model.correction.q_proj.weight.grad is not None and torch.isfinite(model.correction.q_proj.weight.grad).all()
    assert float(model.correction.q_proj.weight.grad.abs().sum()) > 0.0

    # 3. Verify exact N:C ratio invariance, exact KL & TV identities, and |r| < rmax
    with torch.no_grad():
        out_after = model(**batch["inputs"])
        p0 = torch.softmax(out_after["logits0"], dim=-1)
        p1 = torch.softmax(out_after["logits"], dim=-1)
        nc_ratio_0 = p0[:, 1] / p0[:, 2]
        nc_ratio_1 = p1[:, 1] / p1[:, 2]
        assert torch.allclose(nc_ratio_0, nc_ratio_1, rtol=1e-5, atol=1e-6), "N:C ratio not preserved!"
        assert float(out_after["r"].abs().max()) < 4.0

        kl_bin = bernoulli_kl_from_logits(out_after["a0"], out_after["a"])
        kl_3 = three_class_kl_from_logits(out_after["logits0"], out_after["logits"])
        assert torch.allclose(kl_bin, kl_3, atol=1e-5), "3-class KL != Bernoulli KL under fixed N:C!"

        tv_3 = 0.5 * (p0 - p1).abs().sum(dim=-1)
        tv_e = (p0[:, 0] - p1[:, 0]).abs()
        assert torch.allclose(tv_3, tv_e, atol=1e-5), "TV identity failed!"

        # Conditional binary temperature also preserves N:C ratio
        lg_te = apply_conditional_temperature(out_after["a"], out_after["logits0"][:, 1:], T_E=1.7)
        p_te = torch.softmax(lg_te, dim=-1)
        assert torch.allclose(p_te[:, 1] / p_te[:, 2], nc_ratio_0, rtol=1e-5, atol=1e-6)


def test_grad_accum_equivalence_and_padding_invariance():
    torch.manual_seed(17)
    base = _make_tiny_modernbert(hidden_size=32, num_layers=2)
    head_a = AlignScalarHead(d=32, k=16, rmax=4.0, dropout=0.0)
    # Give non-zero output weights so early gradients are immediately non-zero on step 1
    with torch.no_grad():
        head_a.out.weight.fill_(0.05)
    head_b = copy.deepcopy(head_a)

    model_a = FrozenModernBertCorrection(base, T0=1.0, head=head_a)
    model_b = FrozenModernBertCorrection(base, T0=1.0, head=head_b)

    mb1 = _make_synthetic_batch(8, 16)
    mb2 = _make_synthetic_batch(8, 16)
    # Build combined 16-row single batch
    full_batch = {
        "inputs": {k: torch.cat([mb1["inputs"][k], mb2["inputs"][k]], dim=0) for k in mb1["inputs"]},
        "labels": torch.cat([mb1["labels"], mb2["labels"]], dim=0),
        "meta": {
            "is_id": torch.cat([mb1["meta"]["is_id"], mb2["meta"]["is_id"]], dim=0),
            "flip_pairs": torch.cat([mb1["meta"]["flip_pairs"], mb2["meta"]["flip_pairs"] + 8], dim=0),
            "inv_pairs": torch.cat([mb1["meta"]["inv_pairs"], mb2["meta"]["inv_pairs"] + 8], dim=0),
        },
    }

    totals = LossNormalizers.from_meta(full_batch["meta"])
    model_a.zero_grad(set_to_none=True)
    loss_a = 0.0
    for mb in (mb1, mb2):
        res = conditional_correction_loss(model_a(**mb["inputs"]), mb["labels"], mb["meta"], normalizers=totals)
        res["loss"].backward()
        loss_a += float(res["loss"].item())

    model_b.zero_grad(set_to_none=True)
    res_b = conditional_correction_loss(model_b(**full_batch["inputs"]), full_batch["labels"], full_batch["meta"], normalizers=totals)
    res_b["loss"].backward()
    loss_b = float(res_b["loss"].item())

    assert abs(loss_a - loss_b) < 1e-5, f"Accum loss {loss_a} != full batch loss {loss_b}"
    for (na, pa), (nb, pb) in zip(model_a.correction.named_parameters(), model_b.correction.named_parameters()):
        assert na == nb
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5), f"Grad mismatch in {na}"

    # Padding invariance check
    b_short = _make_synthetic_batch(8, 16, pad_tail=0)
    b_padded = _make_synthetic_batch(8, 16, pad_tail=8)
    with torch.no_grad():
        o_short = model_a(**b_short["inputs"])
        o_pad = model_a(**b_padded["inputs"])
    assert torch.allclose(o_short["r"], o_pad["r"], atol=1e-5), "Residual changed under right-padding!"
    assert torch.allclose(o_short["logits"], o_pad["logits"], atol=1e-5), "Logits changed under right-padding!"


def test_all_control_variants_forward_backward():
    base = _make_tiny_modernbert(hidden_size=32, num_layers=2)
    batch = _make_synthetic_batch(8, 16)
    for variant in ("kill_control", "c1_bias", "c2_temp_bias", "c3_mean_scalar", "c4_align_3logit", "top1_align"):
        head = build_correction_head(variant, d=32, k=16, rmax=4.0, dropout=0.0)
        model = FrozenModernBertCorrection(base, T0=1.0, head=head)
        opt = make_head_optimizer(model, lr=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        dual = KLConstraintDual(value=1.0, kappa=0.01)
        info = successful_update(
            model,
            [batch],
            opt,
            None,
            scaler,
            dual,
            torch.device("cpu"),
            use_three_class_kl=(model.out_dim == 3),
            pure_ce_only=(variant == "kill_control"),
        )
        assert info["optimizer_applied"] is True and np.isfinite(info["loss"])


def test_dual_controller_and_truncation_and_metrics():
    dual = KLConstraintDual(value=1.0, kappa=0.01, dual_lr=0.01, beta=0.9, warmup_steps=2)
    dual.update(0.5, 10, successful_step=False)
    assert dual.successful_steps == 0 and dual.ema_kl is None and dual.value == 1.0
    dual.update(0.2, 10, successful_step=True)  # step 1 (warmup)
    dual.update(0.2, 10, successful_step=True)  # step 2 (warmup)
    assert dual.value == 1.0
    dual.update(0.2, 10, successful_step=True)  # step 3 (> warmup, ema=0.02 > 0.01)
    assert dual.value > 1.0
    st = dual.state_dict()
    dual2 = KLConstraintDual()
    dual2.load_state_dict(st)
    assert dual2.state_dict() == st

    # Span & Wilson helpers
    span = compute_edit_span("The dog runs fast.", "The dog does not run fast.")
    assert span is not None and span[1] > span[0]
    assert word_edit_distance("The dog runs.", "The dog does not run.") >= 2
    assert wilson_lower_bound(294, 300) >= 0.95
    assert wilson_lower_bound(280, 300) < 0.95

    # Metrics, HANS dual rules, oracle bounds, calibration, and paired bootstrap
    logits = np.array([[2.0, 0.2, -1.0], [0.4, 0.35, 0.25], [-1.0, 1.5, 0.5], [-0.5, 0.2, 1.8]])
    probs = softmax(logits)
    labels = np.array([0, 1, 1, 2])
    m = nli_metrics(probs, labels, human_dist=np.array([[0.9, 0.1, 0.0], [0.2, 0.6, 0.2], [0.0, 0.8, 0.2], [0.0, 0.1, 0.9]]))
    assert 0.0 <= m["ece15"] <= 1.0 and 0.0 <= m["soft_ece15"] <= 1.0 and m["human_kl"] >= 0.0

    # Explicit HANS decision-rule counterexample p=(0.40, 0.35, 0.25)
    p_hans = np.array([[0.40, 0.35, 0.25]])
    assert int(hans_predictions(p_hans, "argmax_then_collapse")[0]) == 0
    assert int(hans_predictions(p_hans, "probability_collapse")[0]) == 1
    h_res = evaluate_hans_by_heuristic(probs, [0, 1, 1, 1], ["lexical_overlap", "lexical_overlap", "subsequence", "constituent"])
    assert len(h_res["by_heuristic"]) == 3

    od = oracle_diagnostics(logits, labels, rmax=4.0)
    assert od["oracle_accuracy_rmax"] >= od["base_accuracy"]
    assert oracle_mask(logits, labels, rmax=None).sum() >= oracle_mask(logits, labels, rmax=4.0).sum()

    t0 = fit_global_temperature(logits, labels)
    assert 0.05 <= t0 <= 10.0
    a = logits[:, 0] - np.log(np.exp(logits[:, 1]) + np.exp(logits[:, 2]))
    te = fit_binary_temperature(a, labels)
    assert 0.5 <= te <= 5.0
    cp = conditional_probabilities(a, logits[:, 1:], temperature=te)
    assert np.allclose(cp.sum(1), 1.0, atol=1e-6)

    ci = paired_accuracy_ci(labels, [0, 0, 1, 2], [0, 1, 1, 2], ["f1", "f2", "f3", "f4"], repetitions=500, seed=17)
    assert ci["delta"] > 0.0
    fe = overlap_false_entailment(probs, labels, [0.8, 0.7, 0.2, 0.6])
    assert fe["non_e_high_overlap_count"] == 2
    assert pair_both_correct(probs, labels, [[0, 2], [1, 3]]) == 0.5


def test_fast_tokenizer_collator_and_truncation_rejection():
    # Minimal mock fast tokenizer supporting sequence_ids + offset_mapping
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "the": 4, "dog": 5, "not": 6, "ran": 7, "away": 8, "fast": 9}
    raw_tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    raw_tok.pre_tokenizer = pre_tokenizers.Whitespace()
    raw_tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=raw_tok, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]")

    id_ex = [Example(f"id{i}", f"fam{i}", "the dog ran", "the dog ran", 0, is_id=True) for i in range(8)]
    good_flip = ValidatedPair(
        pair_id="p1",
        family_id="cf1",
        pair_type="flip",
        original=Example("p1_o", "cf1", "the dog ran", "the dog ran", 0, is_id=False),
        edited=Example("p1_e", "cf1", "the dog ran", "the dog not ran", 2, is_id=False),
        edit_side="hypothesis",
        edit_span=(8, 11),
    )
    truncated_flip = ValidatedPair(
        pair_id="p2",
        family_id="cf2",
        pair_type="flip",
        original=Example("p2_o", "cf2", "the dog ran away fast", "the dog ran away fast", 0, is_id=False),
        edited=Example("p2_e", "cf2", "the dog ran away fast", "the dog ran away fast the dog not", 2, is_id=False),
        edit_side="hypothesis",
        edit_span=(30, 33),  # falls beyond max_length=10!
    )
    kept, rej = filter_untruncated_pairs([good_flip, truncated_flip], tok, max_length=10)
    assert len(kept) == 1 and rej == 1, f"Expected 1 kept / 1 rejected, got {len(kept)}/{rej}"

    equiv = ValidatedPair(
        pair_id="e1",
        family_id="cf3",
        pair_type="equiv",
        original=Example("e1_o", "cf3", "the dog ran", "the dog ran", 0, is_id=False),
        edited=Example("e1_e", "cf3", "the dog ran", "the dog ran fast", 0, is_id=False),
    )
    units = build_epoch_units(id_ex, kept, [equiv], seed=17, epoch=0)
    batch = PairUnitCollator(tok, max_length=32, pad_to_multiple_of=8)(units)
    assert batch["labels"].shape[0] == 8
    assert int(batch["meta"]["flip_pairs"].shape[0]) == 1
    assert int(batch["meta"]["inv_pairs"].shape[0]) == 1
    # Row 5 is edited hypothesis "the dog not ran" -> negation_mask must fire on "not"
    assert float(batch["inputs"]["negation_mask"][5].sum()) >= 1.0


def test_schedule_free_and_dora():
    # Verify ScheduleFreeAdamW reduces quadratic loss and cleanly swaps y <-> x in train()/eval().
    w = torch.nn.Parameter(torch.tensor([3.0, -2.0]))
    opt = ScheduleFreeAdamW([w], lr=0.2, warmup_steps=2, weight_decay=0.0)
    opt.train()
    init_loss = float((w ** 2).sum().item())
    for _ in range(25):
        opt.zero_grad()
        loss = (w ** 2).sum()
        loss.backward()
        opt.step()
    y_snapshot = w.detach().clone()
    opt.eval()
    x_snapshot = w.detach().clone()
    assert float((x_snapshot ** 2).sum().item()) < init_loss * 0.25, "ScheduleFreeAdamW did not converge!"
    opt.train()
    assert torch.allclose(w.detach(), y_snapshot, atol=1e-6), "ScheduleFreeAdamW eval()->train() roundtrip drift!"

    # Verify DoRA integration when peft is installed (e.g., on server <conda_env>).
    try:
        import peft  # noqa: F401
    except ImportError:
        return
    base = _make_tiny_modernbert(hidden_size=32, num_layers=2)
    dora_model = NativeSequenceClassifierNLI(hf_model=base, use_dora=True, lora_r=4, lora_alpha=8)
    trainable_names = [n for n, p in dora_model.named_parameters() if p.requires_grad]
    assert any("lora_magnitude_vector" in n for n in trainable_names), "DoRA magnitude vectors missing!"
    assert not any("mlp.Wo" in n and "lora_" in n for n in trainable_names), "DoRA leaked into MLP.Wo!"


def test_stop_after_epoch_and_resume():
    import json
    from torch.utils.data import DataLoader, Dataset

    class _TinyDS(Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, idx):
            return {
                "input_ids": torch.tensor([1, 10 + idx, 11, 2, 12, 13, 2, 0], dtype=torch.long),
                "attention_mask": torch.tensor([1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.long),
                "labels": torch.tensor(idx % 3, dtype=torch.long),
            }

    loader = DataLoader(_TinyDS(), batch_size=4, shuffle=False)
    raw = (["p"] * 8, ["h"] * 8, [i % 3 for i in range(8)])
    model = NativeSequenceClassifierNLI(hf_model=_make_tiny_modernbert(hidden_size=32, num_layers=2))

    with tempfile.TemporaryDirectory() as tmp:
        r1 = train_and_evaluate(
            model=model,
            train_loader=loader,
            eval_loaders={"val_select": loader},
            raw_eval_splits={"val_select": raw},
            primary_val="val_select",
            device=torch.device("cpu"),
            output_dir=tmp,
            epochs=2,
            stop_after_epoch=1,
            eval_steps=1,
            lr=1e-3,
            amp_mode="none",
        )
        assert r1["status"] == "paused_for_sync" and r1["completed_epochs"] == 1
        assert os.path.exists(os.path.join(tmp, "checkpoint.pt"))
        assert os.path.exists(os.path.join(tmp, "epoch_progress.json"))
        prog1 = json.load(open(os.path.join(tmp, "epoch_progress.json"), encoding="utf-8"))
        assert prog1["completed_epochs"] == 1 and prog1["has_resume_checkpoint"] is True

        r2 = train_and_evaluate(
            model=model,
            train_loader=loader,
            eval_loaders={"val_select": loader},
            raw_eval_splits={"val_select": raw},
            primary_val="val_select",
            device=torch.device("cpu"),
            output_dir=tmp,
            epochs=2,
            resume=True,
            lr=1e-3,
            amp_mode="none",
        )
        assert len(r2["train_loss_history"]) == 2
        assert os.path.exists(os.path.join(tmp, "metrics.json"))


def test_server_scripts_lf_line_endings():
    for rel in ("scripts/run_all_server.sh", "scripts/run_server_plan.sh"):
        fp = os.path.join(ROOT, rel)
        with open(fp, "rb") as f:
            assert b"\r\n" not in f.read(), f"{rel} has CRLF line endings!"


if __name__ == "__main__":
    test_align_head_exact_param_count()
    test_modernbert_lora_targets_and_llrd()
    test_r0_equivalence_frozen_hash_nc_ratio_and_gradients()
    test_grad_accum_equivalence_and_padding_invariance()
    test_all_control_variants_forward_backward()
    test_dual_controller_and_truncation_and_metrics()
    test_fast_tokenizer_collator_and_truncation_rejection()
    test_schedule_free_and_dora()
    test_stop_after_epoch_and_resume()
    test_server_scripts_lf_line_endings()
    print("ALL CORRECTION & MODERNBERT SUITE TESTS PASSED")
