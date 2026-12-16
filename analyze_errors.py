"""Diagnostic NLI error analysis: confusion matrix, negation slice, lexical-overlap bias, and hard errors."""

import argparse
import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    HAS_PLOT = True
except ImportError:
    plt = None
    sns = None
    HAS_PLOT = False

from nli.data import LABEL_NAMES, NEGATION_RE

WORD_RE = re.compile(r"[a-z0-9']+")


def softmax(z: Any) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64)
    return np.exp(arr - logsumexp(arr, axis=-1, keepdims=True))


def macro_f1(y: Any, pred: Any, nclasses: int = 3) -> float:
    y_arr, p_arr = np.asarray(y), np.asarray(pred)
    vals = []
    for c in range(nclasses):
        tp = np.sum((y_arr == c) & (p_arr == c))
        fp = np.sum((y_arr != c) & (p_arr == c))
        fn = np.sum((y_arr == c) & (p_arr != c))
        denom = 2 * tp + fp + fn
        vals.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(vals))


def ece(probabilities: Any, y: Any, bins: int = 15, human_dist: Optional[Any] = None) -> float:
    p = np.asarray(probabilities, dtype=np.float64)
    y_arr = np.asarray(y)
    pred, conf = p.argmax(1), p.max(1)
    correctness = (pred == y_arr).astype(np.float64)
    if human_dist is not None:
        q = np.asarray(human_dist, dtype=np.float64)
        correctness = q[np.arange(len(q)), pred]
    indices = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = indices == b
        if mask.any():
            total += float(mask.mean()) * abs(float(correctness[mask].mean()) - float(conf[mask].mean()))
    return float(total)


def nli_metrics(probabilities: Any, labels: Any, human_dist: Optional[Any] = None) -> Dict[str, Any]:
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.shape != (len(y), 3) or len(y) == 0 or np.any((y < 0) | (y > 2)):
        raise ValueError("Need nonempty [N, 3] probabilities and E=0/N=1/C=2 labels.")
    if np.any(p < 0) or not np.allclose(p.sum(1), 1.0, atol=1e-4):
        raise ValueError("Invalid probability distribution.")
    pred = p.argmax(1)
    onehot = np.eye(3)[y]
    out: Dict[str, Any] = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": macro_f1(y, pred),
        "ece15": ece(p, y, bins=15),
        "nll": float(-np.log(np.clip(p[np.arange(len(p)), y], 1e-12, 1.0)).mean()),
        "brier": float(((p - onehot) ** 2).sum(1).mean()),
    }
    if human_dist is not None:
        q = np.asarray(human_dist, dtype=np.float64)
        if q.shape != p.shape or np.any(q < 0) or not np.allclose(q.sum(1), 1.0, atol=1e-4):
            raise ValueError("Invalid E/N/C human distributions.")
        p_c = np.clip(p, 1e-12, 1.0)
        lp = np.log(p_c)
        m = np.clip(0.5 * (p + q), 1e-12, 1.0)
        lm = np.log(m)
        q_log_q = np.where(q > 0, q * np.log(np.clip(q, 1e-12, 1.0)), 0.0)
        human_kl = float((q_log_q - q * lp).sum(1).mean())
        jsd = float((0.5 * (q_log_q - q * lm) + 0.5 * (p * (lp - lm))).sum(1).mean())
        out.update(
            {
                "soft_ece15": ece(p, y, bins=15, human_dist=q),
                "soft_nll": float(-(q * lp).sum(1).mean()),
                "human_kl": max(0.0, human_kl),
                "human_jsd": max(0.0, jsd),
            }
        )
    return out


def hans_predictions(probabilities: Any, rule: str = "argmax_then_collapse") -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if rule == "argmax_then_collapse":
        return np.where(p.argmax(1) == 0, 0, 1)
    if rule == "probability_collapse":
        return np.where(p[:, 0] >= 0.5, 0, 1)
    raise ValueError(f"Unknown HANS decision rule: {rule}")


def evaluate_hans_by_heuristic(
    probabilities: Any,
    labels_binary: Sequence[int],
    heuristics: Sequence[str],
    rule: str = "argmax_then_collapse",
) -> Dict[str, Any]:
    y = np.asarray(labels_binary, dtype=np.int64)
    pred = hans_predictions(probabilities, rule=rule)
    heur = np.asarray(list(heuristics))
    out: Dict[str, Any] = {
        "rule": rule,
        "overall_accuracy": float((pred == y).mean()),
        "entailment_accuracy": float((pred[y == 0] == 0).mean()) if np.any(y == 0) else None,
        "non_entailment_accuracy": float((pred[y == 1] == 1).mean()) if np.any(y == 1) else None,
        "by_heuristic": {},
    }
    for h in sorted(set(heur.tolist())):
        m = heur == h
        out["by_heuristic"][h] = {
            "count": int(m.sum()),
            "accuracy": float((pred[m] == y[m]).mean()),
            "entailment_accuracy": float((pred[m & (y == 0)] == 0).mean()) if np.any(m & (y == 0)) else None,
            "non_entailment_accuracy": float((pred[m & (y == 1)] == 1).mean()) if np.any(m & (y == 1)) else None,
        }
    return out


def oracle_mask(logits0: Any, labels: Any, rmax: Optional[float] = None) -> np.ndarray:
    """Boolean mask of examples fixable by an E-only residual r (unbounded or |r| <= rmax)."""
    z = np.asarray(logits0, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    nc = 1 + z[:, 1:].argmax(1)
    if rmax is None:
        return (y == 0) | ((y != 0) & (y == nc))
    row = np.arange(len(y))
    return ((y == 0) & (z[:, 0] + rmax >= z[:, 1:].max(1))) | (
        (y != 0) & (y == nc) & (z[row, y] > z[:, 0] - rmax)
    )


def oracle_diagnostics(logits0: Any, labels: Any, rmax: float = 4.0) -> Dict[str, Any]:
    z = np.asarray(logits0, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    base_correct = z.argmax(1) == y
    err_mask = ~base_correct
    om_inf = oracle_mask(z, y, rmax=None)
    om_r = oracle_mask(z, y, rmax=rmax)
    n_err = int(err_mask.sum())
    fixable_inf = int((err_mask & om_inf).sum())
    fixable_r = int((err_mask & om_r).sum())
    return {
        "base_accuracy": float(base_correct.mean()),
        "oracle_accuracy_inf": float(om_inf.mean()),
        "oracle_accuracy_rmax": float(om_r.mean()),
        "rmax": float(rmax),
        "total_errors": n_err,
        "fixable_errors_inf": fixable_inf,
        "fixable_errors_rmax": fixable_r,
        "fixable_error_share_inf": float(fixable_inf / n_err) if n_err else None,
        "fixable_error_share_rmax": float(fixable_r / n_err) if n_err else None,
    }


def fit_global_temperature(logits: Any, labels: Any) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    rows = np.arange(len(y))

    def objective(logt: float) -> float:
        scaled = z / np.exp(logt)
        return float((logsumexp(scaled, axis=1) - scaled[rows, y]).mean())

    res = minimize_scalar(objective, bounds=(np.log(0.25), np.log(5.0)), method="bounded")
    return float(np.exp(res.x)) if res.success and res.fun <= objective(0.0) else 1.0


def fit_binary_temperature(a: Any, labels: Any) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b = (np.asarray(labels, dtype=np.int64) == 0).astype(np.float64)

    def objective(logt: float) -> float:
        scaled = a_arr / np.exp(logt)
        return float((np.logaddexp(0.0, scaled) - b * scaled).mean())

    res = minimize_scalar(objective, bounds=(np.log(0.5), np.log(5.0)), method="bounded")
    return float(np.exp(res.x)) if res.success and res.fun <= objective(0.0) else 1.0


def conditional_probabilities(a: Any, logits0_nc: Any, temperature: float = 1.0) -> np.ndarray:
    s = expit(np.asarray(a, dtype=np.float64) / float(temperature))
    q = softmax(np.asarray(logits0_nc, dtype=np.float64))
    return np.column_stack([s, (1.0 - s)[:, None] * q])


def paired_accuracy_ci(
    labels: Any,
    pred_a: Any,
    pred_b: Any,
    family_ids: Sequence[Any],
    repetitions: int = 5000,
    seed: int = 17,
) -> Dict[str, Any]:
    """Family-grouped paired bootstrap for Acc(B) - Acc(A); 5% quantile is one-sided 95% lower bound."""
    y = np.asarray(labels)
    delta = (np.asarray(pred_b) == y).astype(np.float64) - (np.asarray(pred_a) == y).astype(np.float64)
    _, inverse = np.unique(np.asarray(list(family_ids)), return_inverse=True)
    size = np.bincount(inverse)
    total = np.bincount(inverse, weights=delta)
    rng = np.random.default_rng(seed)
    results = np.empty(repetitions, dtype=np.float64)
    n_groups = len(size)
    for i in range(repetitions):
        sel = rng.integers(0, n_groups, n_groups)
        results[i] = total[sel].sum() / size[sel].sum()
    q05 = float(np.quantile(results, 0.05))
    return {
        "delta": float(delta.mean()),
        "lower95_one_sided": q05,
        "ci95_two_sided": [float(x) for x in np.quantile(results, [0.025, 0.975])],
        "noninferior_margin_003": bool(q05 > -0.003),
    }


def overlap_false_entailment(probabilities: Any, labels: Any, jaccard_values: Any, threshold: float = 0.5) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    mask = (np.asarray(jaccard_values, dtype=np.float64) >= threshold) & (y != 0)
    numerator = int(((p.argmax(1) == 0) & mask).sum())
    denominator = int(mask.sum())
    return {
        "false_e_count": numerator,
        "non_e_high_overlap_count": denominator,
        "false_e_rate": (numerator / denominator) if denominator else None,
    }


def pair_both_correct(probabilities: Any, labels: Any, pairs: Any) -> Optional[float]:
    p = np.asarray(probabilities)
    y = np.asarray(labels)
    correct = p.argmax(1) == y
    pair_arr = np.asarray(pairs, dtype=int).reshape(-1, 2)
    return float(correct[pair_arr].all(1).mean()) if len(pair_arr) else None


def lexical_jaccard(premise: str, hypothesis: str) -> float:
    p_toks = set(WORD_RE.findall(premise.lower()))
    h_toks = set(WORD_RE.findall(hypothesis.lower()))
    union = p_toks | h_toks
    return len(p_toks & h_toks) / len(union) if union else 0.0


def analyze_predictions_file(pred_path: str, overlap_threshold: float = 0.5, top_k_errors: int = 50) -> Dict[str, object]:
    rows: List[Dict[str, object]] = []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty predictions file: {pred_path}")

    labels = [int(r["label"]) for r in rows]
    preds = [int(r["pred"]) for r in rows]

    neg_y, neg_p = [], []
    high_ov_y, high_ov_p = [], []
    high_ov_non_ent_total = 0
    high_ov_false_ent = 0
    mistakes = []

    for r in rows:
        p, h = str(r["premise"]), str(r["hypothesis"])
        y, pred = int(r["label"]), int(r["pred"])
        probs = r.get("probs", [])
        ov = lexical_jaccard(p, h)
        has_neg = bool(NEGATION_RE.search(p) or NEGATION_RE.search(h))

        if has_neg:
            neg_y.append(y)
            neg_p.append(pred)
        if ov >= overlap_threshold:
            high_ov_y.append(y)
            high_ov_p.append(pred)
            if y != 0:
                high_ov_non_ent_total += 1
                if pred == 0:
                    high_ov_false_ent += 1

        if y != pred:
            conf = float(probs[pred]) if probs and pred < len(probs) else 0.0
            mistakes.append(
                {
                    "premise": p,
                    "hypothesis": h,
                    "gold": LABEL_NAMES[y],
                    "pred": LABEL_NAMES[pred],
                    "pred_conf": round(conf, 4),
                    "lexical_jaccard": round(ov, 3),
                    "has_negation": has_neg,
                }
            )

    mistakes.sort(key=lambda x: x["pred_conf"], reverse=True)
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
    report = classification_report(
        labels, preds, labels=[0, 1, 2], target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )

    out_dir = os.path.dirname(os.path.abspath(pred_path))
    stem = os.path.splitext(os.path.basename(pred_path))[0].replace("predictions_", "")

    cm_path = os.path.join(out_dir, f"confusion_matrix_{stem}.png")
    if HAS_PLOT:
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
        plt.title(f"Confusion Matrix ({stem})")
        plt.ylabel("Gold")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(cm_path, dpi=150)
        plt.close()
    else:
        cm_path = None

    hard_path = os.path.join(out_dir, f"hard_errors_{stem}.jsonl")
    with open(hard_path, "w", encoding="utf-8") as f:
        for m in mistakes[:top_k_errors]:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    cal_metrics = None
    if all(isinstance(r.get("probs"), list) and len(r["probs"]) == 3 for r in rows):
        probs_arr = np.asarray([r["probs"] for r in rows], dtype=np.float64)
        probs_arr = probs_arr / np.clip(probs_arr.sum(1, keepdims=True), 1e-12, None)
        cal_metrics = nli_metrics(probs_arr, labels)

    oracle_info = None
    if all(isinstance(r.get("logits"), list) and len(r["logits"]) == 3 for r in rows):
        logits_arr = np.asarray([r["logits"] for r in rows], dtype=np.float64)
        oracle_info = oracle_diagnostics(logits_arr, labels, rmax=4.0)

    summary = {
        "split": stem,
        "num_samples": len(rows),
        "accuracy": round(float(accuracy_score(labels, preds)), 5),
        "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 5),
        "calibration": cal_metrics,
        "oracle_upper_bound": oracle_info,
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in LABEL_NAMES
        },
        "slices": {
            "negation": {
                "count": len(neg_y),
                "accuracy": round(float(accuracy_score(neg_y, neg_p)), 5) if neg_y else None,
            },
            "high_lexical_overlap": {
                "threshold": overlap_threshold,
                "count": len(high_ov_y),
                "accuracy": round(float(accuracy_score(high_ov_y, high_ov_p)), 5) if high_ov_y else None,
                "non_entailment_count": high_ov_non_ent_total,
                "false_entailment_rate": (
                    round(high_ov_false_ent / high_ov_non_ent_total, 5) if high_ov_non_ent_total else None
                ),
            },
        },
        "confusion_matrix": cm.tolist(),
        "artifacts": {"confusion_matrix_png": cm_path, "hard_errors_jsonl": hard_path},
    }

    report_path = os.path.join(out_dir, f"error_analysis_{stem}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run diagnostic error analysis on predictions_*.jsonl.")
    parser.add_argument("target", help="Path to a predictions_*.jsonl file or a run output directory")
    parser.add_argument("--overlap-threshold", type=float, default=0.5)
    parser.add_argument("--top-k-errors", type=int, default=50)
    args = parser.parse_args()

    files = (
        sorted(glob.glob(os.path.join(args.target, "predictions_*.jsonl")))
        if os.path.isdir(args.target)
        else [args.target]
    )
    if not files:
        raise FileNotFoundError(f"No predictions_*.jsonl found under {args.target}")

    for fp in files:
        res = analyze_predictions_file(fp, overlap_threshold=args.overlap_threshold, top_k_errors=args.top_k_errors)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
