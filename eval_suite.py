"""Multi-benchmark NLI evaluation suite: MNLI (ID), HANS (shortcut), ANLI R1-R3 (OOD), ChaosNLI (calibration).

Supports evaluating:
  1. A fine-tuned native HuggingFace sequence classifier (`--hf-model-dir`, optional `--T0`)
  2. A Stage-B FrozenModernBertCorrection head (`--hf-model-dir` + `--correction-ckpt`)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from analyze_errors import (
    evaluate_hans_by_heuristic,
    lexical_jaccard,
    nli_metrics,
    oracle_diagnostics,
    overlap_false_entailment,
    softmax,
)
from nli.conditional_correction import CANONICAL_ID2LABEL, FrozenModernBertCorrection, apply_conditional_temperature
from nli.data import NEGATION_RE, encode_with_content_masks, load_prepared_records
from train_correction import build_correction_head


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    tokenizer,
    premises: Sequence[str],
    hypotheses: Sequence[str],
    device: torch.device,
    *,
    is_correction: bool,
    T0: float = 1.0,
    T_E: float = 1.0,
    batch_size: int = 64,
    max_length: int = 256,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, np.ndarray]:
    model.eval()
    logits_all, logits0_all = [], []
    t_start = time.time()

    for start in range(0, len(premises), batch_size):
        end = min(len(premises), start + batch_size)
        if is_correction:
            enc = encode_with_content_masks(
                tokenizer, premises[start:end], hypotheses[start:end], max_length=max_length, pad_to_multiple_of=8
            )
            inputs = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(**inputs)
            lg0 = out["logits0"].float()
            if abs(T_E - 1.0) > 1e-9 and model.out_dim == 1:
                lg = apply_conditional_temperature(out["a"].float(), lg0[:, 1:], T_E=T_E)
            else:
                lg = out["logits"].float()
            logits_all.append(lg.cpu().numpy())
            logits0_all.append(lg0.cpu().numpy())
        else:
            enc = tokenizer(
                list(premises[start:end]),
                list(hypotheses[start:end]),
                padding=True,
                truncation="longest_first",
                max_length=max_length,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
            model_type = str(getattr(model.config, "model_type", "")).lower()
            if model_type in ("roberta", "distilbert", "modernbert"):
                enc.pop("token_type_ids", None)
            inputs = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                raw_lg = model(**inputs).logits.float()
            lg = raw_lg / float(T0)
            logits_all.append(lg.cpu().numpy())
            logits0_all.append(lg.cpu().numpy())

    elapsed = max(1e-6, time.time() - t_start)
    logits_np = np.concatenate(logits_all, axis=0)
    logits0_np = np.concatenate(logits0_all, axis=0)
    return {
        "logits": logits_np,
        "logits0": logits0_np,
        "probs": softmax(logits_np),
        "instances_per_sec": round(len(premises) / elapsed, 2),
    }


def slice_diagnostics(premises: Sequence[str], hypotheses: Sequence[str], labels: Sequence[int], probs: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    preds = probs.argmax(1)
    neg_mask = np.asarray([bool(NEGATION_RE.search(p) or NEGATION_RE.search(h)) for p, h in zip(premises, hypotheses)])
    jacc = [lexical_jaccard(p, h) for p, h in zip(premises, hypotheses)]
    return {
        "negation_count": int(neg_mask.sum()),
        "negation_accuracy": float((preds[neg_mask] == y[neg_mask]).mean()) if neg_mask.any() else None,
        "high_overlap_false_e": overlap_false_entailment(probs, y, jacc, threshold=0.5),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate NLI model on MNLI, HANS, ANLI R1-R3, and ChaosNLI.")
    p.add_argument("--hf-model-dir", type=str, required=True, help="Fine-tuned HF sequence classifier directory")
    p.add_argument("--correction-ckpt", type=str, default=None, help="Optional Stage-B best_correction_head.pt")
    p.add_argument("--T0", type=float, default=None, help="Optional global temperature (auto-read from calibration.json if omitted)")
    p.add_argument("--prepared-data-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--max-samples", type=int, default=None, help="Optional cap per split for smoke testing")
    args = p.parse_args()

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

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model_dir)
    if os.path.exists(os.path.join(args.hf_model_dir, "adapter_config.json")):
        from peft import AutoPeftModelForSequenceClassification

        base_model = AutoPeftModelForSequenceClassification.from_pretrained(
            args.hf_model_dir,
            num_labels=3,
            id2label=dict(CANONICAL_ID2LABEL),
            label2id={v: k for k, v in CANONICAL_ID2LABEL.items()},
        )
        base_model = base_model.merge_and_unload()
    else:
        base_model = AutoModelForSequenceClassification.from_pretrained(args.hf_model_dir)
    if hasattr(base_model.config, "reference_compile"):
        base_model.config.reference_compile = False

    T0 = args.T0
    if T0 is None:
        cal_json = os.path.join(os.path.dirname(os.path.abspath(args.hf_model_dir)), "calibration.json")
        if os.path.exists(cal_json):
            with open(cal_json, "r", encoding="utf-8") as f:
                T0 = float(json.load(f).get("T0", 1.0))
        else:
            T0 = 1.0

    T_E = 1.0
    is_correction = False
    if args.correction_ckpt:
        ckpt = torch.load(args.correction_ckpt, map_location="cpu", weights_only=False)
        T0 = float(ckpt.get("T0", T0))
        T_E = float(ckpt.get("T_E", 1.0))
        cargs = ckpt.get("args") or {}
        head = build_correction_head(
            str(ckpt["variant"]),
            int(base_model.config.hidden_size),
            k=int(cargs.get("k", 128)),
            rmax=float(cargs.get("rmax", 4.0)),
            dropout=float(cargs.get("dropout", 0.1)),
            uniform_align=bool(cargs.get("uniform_align", False)),
            use_negation=not bool(cargs.get("no_negation", False)),
        )
        head.load_state_dict(ckpt["head_state_dict"])
        model = FrozenModernBertCorrection(base_model, T0=T0, head=head).to(device)
        is_correction = True
    else:
        model = base_model.to(device)

    results: Dict[str, Any] = {
        "hf_model_dir": args.hf_model_dir,
        "correction_ckpt": args.correction_ckpt,
        "T0": T0,
        "T_E": T_E,
        "benchmarks": {},
    }

    # 1. Standard 3-class splits: MNLI matched/mismatched + ANLI R1/R2/R3 test
    three_class_files = {
        "mnli_val_matched": os.path.join(args.prepared_data_dir, "mnli", "mnli_val_matched.jsonl"),
        "mnli_val_mismatched": os.path.join(args.prepared_data_dir, "mnli", "mnli_val_mismatched.jsonl"),
        "anli_test_r1": os.path.join(args.prepared_data_dir, "anli", "anli_test_r1.jsonl"),
        "anli_test_r2": os.path.join(args.prepared_data_dir, "anli", "anli_test_r2.jsonl"),
        "anli_test_r3": os.path.join(args.prepared_data_dir, "anli", "anli_test_r3.jsonl"),
    }
    for name, fp in three_class_files.items():
        if not os.path.exists(fp):
            continue
        rows = load_prepared_records(fp, max_samples=args.max_samples)
        ps = [str(r["premise"]) for r in rows]
        hs = [str(r["hypothesis"]) for r in rows]
        ys = [int(r["label"]) for r in rows]
        inf = run_inference(
            model, tokenizer, ps, hs, device, is_correction=is_correction, T0=T0, T_E=T_E, batch_size=args.batch_size, max_length=args.max_length, amp_dtype=amp_dtype
        )
        results["benchmarks"][name] = {
            **nli_metrics(inf["probs"], ys),
            **slice_diagnostics(ps, hs, ys, inf["probs"]),
            "oracle_upper_bound": oracle_diagnostics(inf["logits0"], ys, rmax=4.0),
            "instances_per_sec": inf["instances_per_sec"],
        }
        pred_out = os.path.join(args.output_dir, f"preds_{name}.jsonl")
        with open(pred_out, "w", encoding="utf-8") as f:
            for r, prob, lg in zip(rows, inf["probs"].tolist(), inf["logits"].tolist()):
                f.write(
                    json.dumps(
                        {
                            "id": r.get("id"),
                            "family_id": r.get("family_id"),
                            "label": int(r["label"]),
                            "pred": int(np.argmax(prob)),
                            "probs": [round(x, 6) for x in prob],
                            "logits": [round(x, 6) for x in lg],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    # 2. HANS (binary shortcut benchmark, both argmax_then_collapse and probability_collapse)
    hans_fp = os.path.join(args.prepared_data_dir, "hans", "hans_validation.jsonl")
    if os.path.exists(hans_fp):
        rows = load_prepared_records(hans_fp, max_samples=args.max_samples)
        ps = [str(r["premise"]) for r in rows]
        hs = [str(r["hypothesis"]) for r in rows]
        ys = [int(r["label_binary"]) for r in rows]
        heurs = [str(r.get("heuristic", "")) for r in rows]
        inf = run_inference(
            model, tokenizer, ps, hs, device, is_correction=is_correction, T0=T0, T_E=T_E, batch_size=args.batch_size, max_length=args.max_length, amp_dtype=amp_dtype
        )
        results["benchmarks"]["hans_validation"] = {
            "primary_argmax_then_collapse": evaluate_hans_by_heuristic(inf["probs"], ys, heurs, rule="argmax_then_collapse"),
            "secondary_probability_collapse": evaluate_hans_by_heuristic(inf["probs"], ys, heurs, rule="probability_collapse"),
            "instances_per_sec": inf["instances_per_sec"],
        }

    # 3. ChaosNLI (snli & mnli_m reported separately with human-distribution metrics)
    for cfg in ("snli", "mnli_m"):
        chaos_fp = os.path.join(args.prepared_data_dir, "chaosnli", f"chaosnli_{cfg}.jsonl")
        if not os.path.exists(chaos_fp):
            continue
        rows = load_prepared_records(chaos_fp, max_samples=args.max_samples)
        ps = [str(r["premise"]) for r in rows]
        hs = [str(r["hypothesis"]) for r in rows]
        ys = [int(r["label"]) for r in rows]
        q_dist = [r["label_dist"] for r in rows]
        inf = run_inference(
            model, tokenizer, ps, hs, device, is_correction=is_correction, T0=T0, T_E=T_E, batch_size=args.batch_size, max_length=args.max_length, amp_dtype=amp_dtype
        )
        results["benchmarks"][f"chaosnli_{cfg}"] = {
            **nli_metrics(inf["probs"], ys, human_dist=q_dist),
            "instances_per_sec": inf["instances_per_sec"],
        }

    out_path = os.path.join(args.output_dir, "eval_suite_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
