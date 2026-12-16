"""Offline counterfactual (flip) & semantic-equivalence (equiv) NLI pair generator via vLLM + QC.

Generates balanced training/selection pools for Stage-B Top-1 correction:
  - Flip pairs (4 directions balanced): E->N, N->E, E->C, C->E
  - Equiv pairs (balanced so total CF endpoints have equal E / N / C prior):
      ratio 1 : 2.5 : 2.5 for E : N : C (e.g. 1,000 E, 2,500 N, 2,500 C for 6,000 flip + 6,000 equiv)
Includes:
  1. Strict JSON & minimal-edit validation + exact [start, end) character span extraction
  2. Independent blind verification pass (no target label revealed to verifier prompt)
  3. Cross-split family disjointness assertion & deduplication
  4. Stratified human-audit CSV export + Wilson 95% lower-bound scorer (--score-audit)
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import os
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nli.data import LABEL_MAP, LABEL_NAMES, load_prepared_records

FLIP_TARGETS = {
    0: [1, 2],  # E -> N or C
    1: [0],     # N -> E
    2: [0],     # C -> E
}


def compute_edit_span(orig: str, edited: str) -> Optional[Tuple[int, int]]:
    """Return minimal [start, end) character span in `edited` covering all changes from `orig`."""
    if orig == edited:
        return None
    sm = difflib.SequenceMatcher(None, orig, edited)
    changed = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not changed:
        return None
    start = changed[0][3]
    end = changed[-1][4]
    if end <= start:
        start = max(0, min(start, len(edited) - 1))
        end = min(len(edited), start + 1)
    return (int(start), int(end))


def word_edit_distance(a: str, b: str) -> int:
    wa = re.findall(r"[A-Za-z0-9']+", a.lower())
    wb = re.findall(r"[A-Za-z0-9']+", b.lower())
    sm = difflib.SequenceMatcher(None, wa, wb)
    diff = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diff += max(i2 - i1, j2 - j1)
    return diff


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p_hat = successes / total
    denom = 1.0 + (z ** 2) / total
    center = p_hat + (z ** 2) / (2.0 * total)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z ** 2) / (4.0 * total * total))
    return float((center - margin) / denom)


def build_generation_prompt(premise: str, hypothesis: str, orig_label: int, target_label: int, pair_type: str) -> str:
    orig_name = LABEL_NAMES[orig_label]
    tgt_name = LABEL_NAMES[target_label]
    if pair_type == "flip":
        instruction = (
            f"Make a minimal, natural edit (1 to 8 words) ONLY to the Hypothesis so that the NLI label "
            f"relative to the Premise changes from '{orig_name}' to '{tgt_name}'. "
            "Rely strictly on the Premise; do not introduce external world facts or break grammar."
        )
    else:
        instruction = (
            f"Rewrite ONLY the Hypothesis with a small, natural paraphrase (1 to 8 words changed) that keeps "
            f"the exact same truth conditions and NLI label ('{orig_name}') relative to the Premise."
        )
    return (
        "You are a precise NLI linguistic editor. Respond with a single JSON object only: "
        '{"edited_hypothesis": "...", "rationale": "..."}.\n\n'
        f"Premise: {premise}\n"
        f"Original Hypothesis: {hypothesis}\n"
        f"Original Label: {orig_name}\n"
        f"Target Label: {tgt_name}\n"
        f"Task: {instruction}\n"
        "JSON:"
    )


def build_blind_verify_prompt(premise: str, hypothesis: str) -> str:
    return (
        "Classify the NLI relationship between Premise and Hypothesis using ONLY the Premise. "
        'Reply with JSON only: {"label": "entailment" | "neutral" | "contradiction"}.\n\n'
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "JSON:"
    )


def build_equiv_verify_prompt(premise: str, h1: str, h2: str) -> str:
    return (
        "Given the Premise, determine whether Hypothesis A and Hypothesis B express the same meaning "
        "and must have the exact same entailment/neutral/contradiction label. "
        'Reply with JSON only: {"equivalent": true | false}.\n\n'
        f"Premise: {premise}\n"
        f"Hypothesis A: {h1}\n"
        f"Hypothesis B: {h2}\n"
        "JSON:"
    )


def select_seed_tasks(
    records: Sequence[Dict[str, Any]],
    n_flip: int,
    n_equiv: int,
    seed: int,
    oversample_factor: float = 1.6,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_label: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in records:
        lbl = int(r["label"])
        if lbl in by_label:
            by_label[lbl].append(r)
    for k in by_label:
        rng.shuffle(by_label[k])

    tasks: List[Dict[str, Any]] = []
    # Flip quotas: equal across E->N, N->E, E->C, C->E
    per_dir = max(1, int(math.ceil((n_flip / 4.0) * oversample_factor)))
    flip_plan = [(0, 1, per_dir), (1, 0, per_dir), (0, 2, per_dir), (2, 0, per_dir)]
    cursors = {0: 0, 1: 0, 2: 0}
    for src_lbl, tgt_lbl, need in flip_plan:
        pool = by_label[src_lbl]
        for _ in range(min(need, len(pool) - cursors[src_lbl])):
            row = pool[cursors[src_lbl]]
            cursors[src_lbl] += 1
            tasks.append({"row": row, "pair_type": "flip", "target_label": tgt_lbl})

    # Equiv quotas: 1 : 2.5 : 2.5 for E : N : C -> total endpoints 1:1:1
    eq_e = max(1, int(math.ceil((n_equiv / 6.0) * oversample_factor)))
    eq_nc = max(1, int(math.ceil((n_equiv * 2.5 / 6.0) * oversample_factor)))
    equiv_plan = [(0, 0, eq_e), (1, 1, eq_nc), (2, 2, eq_nc)]
    for src_lbl, tgt_lbl, need in equiv_plan:
        pool = by_label[src_lbl]
        for _ in range(min(need, len(pool) - cursors[src_lbl])):
            row = pool[cursors[src_lbl]]
            cursors[src_lbl] += 1
            tasks.append({"row": row, "pair_type": "equiv", "target_label": tgt_lbl})

    rng.shuffle(tasks)
    return tasks


def export_audit_sample(pairs: Sequence[Dict[str, Any]], out_csv: str, sample_size: int = 300, seed: int = 17) -> None:
    rng = random.Random(seed)
    by_bucket: Dict[str, List[Dict[str, Any]]] = {}
    for p in pairs:
        key = f"{p['pair_type']}_{p['orig_label']}->{p['edit_label']}"
        by_bucket.setdefault(key, []).append(p)
    chosen: List[Dict[str, Any]] = []
    buckets = sorted(by_bucket.keys())
    per_bucket = max(1, sample_size // max(1, len(buckets)))
    for b in buckets:
        items = list(by_bucket[b])
        rng.shuffle(items)
        chosen.extend(items[:per_bucket])
    rng.shuffle(chosen)
    chosen = chosen[:sample_size]

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "pair_type",
                "orig_label",
                "edit_label",
                "orig_premise",
                "orig_hypothesis",
                "edit_hypothesis",
                "human_valid",
                "notes",
            ],
        )
        writer.writeheader()
        for p in chosen:
            writer.writerow(
                {
                    "pair_id": p["pair_id"],
                    "pair_type": p["pair_type"],
                    "orig_label": LABEL_NAMES[int(p["orig_label"])],
                    "edit_label": LABEL_NAMES[int(p["edit_label"])],
                    "orig_premise": p["orig_premise"],
                    "orig_hypothesis": p["orig_hypothesis"],
                    "edit_hypothesis": p["edit_hypothesis"],
                    "human_valid": "",
                    "notes": "",
                }
            )


def score_audit_csv(csv_path: str) -> None:
    total, valid = 0, 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val = str(row.get("human_valid", "")).strip().lower()
            if val in ("1", "true", "yes", "y"):
                total += 1
                valid += 1
            elif val in ("0", "false", "no", "n"):
                total += 1
    lb = wilson_lower_bound(valid, total)
    report = {
        "audit_csv": csv_path,
        "graded_pairs": total,
        "valid_pairs": valid,
        "point_accuracy": (valid / total) if total else None,
        "wilson_95_lower_bound": round(lb, 5),
        "passes_095_threshold": bool(total >= 300 and lb >= 0.95),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description="Offline vLLM counterfactual & equivalence pair generator + QC.")
    p.add_argument("--score-audit", type=str, default=None, help="Score a graded human audit CSV and exit")
    p.add_argument("--seed-jsonl", type=str, default=None, help="Source MNLI split JSONL (e.g. mnli_fit.jsonl)")
    p.add_argument("--forbid-family-jsonl", type=str, nargs="*", default=[], help="Other split JSONLs whose family_ids must not overlap")
    p.add_argument("--out-jsonl", type=str, default=None)
    p.add_argument("--audit-csv", type=str, default=None)
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--n-flip", type=int, default=512, help="Target flip pairs (512 for Kill Test, 6000 for full)")
    p.add_argument("--n-equiv", type=int, default=512, help="Target equiv pairs (512 for Kill Test, 6000 for full)")
    p.add_argument("--max-word-edits", type=int, default=10)
    p.add_argument("--oversample-factor", type=float, default=2.2)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--enforce-eager", action="store_true")
    args = p.parse_args()

    if args.score_audit:
        score_audit_csv(args.score_audit)
        return
    if not args.seed_jsonl or not args.out_jsonl:
        raise ValueError("Provide --seed-jsonl and --out-jsonl (or --score-audit).")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    forbidden_fams = set()
    for fp in args.forbid_family_jsonl:
        if os.path.exists(fp):
            for r in load_prepared_records(fp):
                forbidden_fams.add(str(r["family_id"]))

    seeds = [r for r in load_prepared_records(args.seed_jsonl) if str(r["family_id"]) not in forbidden_fams]
    tasks = select_seed_tasks(
        seeds, args.n_flip, args.n_equiv, seed=args.seed, oversample_factor=args.oversample_factor
    )
    print(f"[generate_cf_vllm] Loaded {len(seeds)} eligible seeds -> {len(tasks)} candidate generation prompts.")

    tok = AutoTokenizer.from_pretrained(args.model)

    def _fmt(prompt: str) -> str:
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
    )
    gen_params = SamplingParams(temperature=0.3, top_p=0.9, max_tokens=160)
    ver_params = SamplingParams(temperature=0.0, max_tokens=64)

    gen_prompts = [
        _fmt(
            build_generation_prompt(
                str(t["row"]["premise"]),
                str(t["row"]["hypothesis"]),
                int(t["row"]["label"]),
                int(t["target_label"]),
                t["pair_type"],
            )
        )
        for t in tasks
    ]
    gen_outs = llm.generate(gen_prompts, gen_params)

    candidates: List[Dict[str, Any]] = []
    seen_texts = set()
    for idx, (task, out) in enumerate(zip(tasks, gen_outs)):
        obj = extract_json_object(out.outputs[0].text)
        if not obj or not isinstance(obj.get("edited_hypothesis"), str):
            continue
        row = task["row"]
        orig_p = str(row["premise"])
        orig_h = str(row["hypothesis"])
        edit_h = " ".join(obj["edited_hypothesis"].split()).strip()
        if not edit_h or edit_h.lower() == orig_h.lower():
            continue
        ed_words = word_edit_distance(orig_h, edit_h)
        if ed_words == 0 or ed_words > args.max_word_edits:
            continue
        span = compute_edit_span(orig_h, edit_h)
        if span is None:
            continue
        dedup_key = (orig_p.lower(), edit_h.lower())
        if dedup_key in seen_texts:
            continue
        seen_texts.add(dedup_key)
        candidates.append(
            {
                "pair_id": f"cf_{args.seed}_{idx}",
                "source_id": str(row.get("id", "")),
                "family_id": str(row["family_id"]),
                "pair_type": task["pair_type"],
                "orig_premise": orig_p,
                "orig_hypothesis": orig_h,
                "orig_label": int(row["label"]),
                "edit_premise": orig_p,
                "edit_hypothesis": edit_h,
                "edit_label": int(task["target_label"]),
                "edit_side": "hypothesis",
                "edit_span": list(span),
                "word_edits": ed_words,
                "generator_model": args.model,
            }
        )

    print(f"[generate_cf_vllm] {len(candidates)} candidates passed format/span/dedup checks. Running blind verification...")
    ver_prompts = [_fmt(build_blind_verify_prompt(c["edit_premise"], c["edit_hypothesis"])) for c in candidates]
    ver_outs = llm.generate(ver_prompts, ver_params)

    equiv_cands = [i for i, c in enumerate(candidates) if c["pair_type"] == "equiv"]
    eq_prompts = [
        _fmt(
            build_equiv_verify_prompt(
                candidates[i]["orig_premise"], candidates[i]["orig_hypothesis"], candidates[i]["edit_hypothesis"]
            )
        )
        for i in equiv_cands
    ]
    eq_outs = llm.generate(eq_prompts, ver_params) if eq_prompts else []
    eq_pass_map = {}
    for i, out in zip(equiv_cands, eq_outs):
        obj = extract_json_object(out.outputs[0].text)
        eq_pass_map[i] = bool(obj and obj.get("equivalent") is True)

    verified: List[Dict[str, Any]] = []
    for i, (cand, vout) in enumerate(zip(candidates, ver_outs)):
        obj = extract_json_object(vout.outputs[0].text)
        pred_name = str(obj.get("label", "")).strip().lower() if obj else ""
        if pred_name not in LABEL_MAP:
            continue
        if LABEL_MAP[pred_name] != cand["edit_label"]:
            continue
        if cand["pair_type"] == "equiv" and not eq_pass_map.get(i, False):
            continue
        cand["blind_verified"] = True
        verified.append(cand)

    # Cap to exact balanced quotas per direction/class.
    quotas = {
        ("flip", 0, 1): args.n_flip // 4,
        ("flip", 1, 0): args.n_flip // 4,
        ("flip", 0, 2): args.n_flip // 4,
        ("flip", 2, 0): args.n_flip - 3 * (args.n_flip // 4),
        ("equiv", 0, 0): args.n_equiv // 6,
        ("equiv", 1, 1): (args.n_equiv * 5) // 12,
        ("equiv", 2, 2): args.n_equiv - (args.n_equiv // 6) - ((args.n_equiv * 5) // 12),
    }
    kept_counts: Counter = Counter()
    final_pairs: List[Dict[str, Any]] = []
    for c in verified:
        key = (c["pair_type"], c["orig_label"], c["edit_label"])
        if kept_counts[key] < quotas.get(key, 0):
            kept_counts[key] += 1
            final_pairs.append(c)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8", newline="\n") as f:
        for item in final_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if args.audit_csv:
        export_audit_sample(final_pairs, args.audit_csv, sample_size=min(300, len(final_pairs)), seed=args.seed)

    endpoint_counts = Counter()
    for c in final_pairs:
        endpoint_counts[c["orig_label"]] += 1
        endpoint_counts[c["edit_label"]] += 1
    print(
        json.dumps(
            {
                "out_jsonl": args.out_jsonl,
                "total_pairs": len(final_pairs),
                "by_bucket": {f"{k[0]}_{k[1]}->{k[2]}": v for k, v in sorted(kept_counts.items())},
                "endpoint_label_counts": {LABEL_NAMES[k]: endpoint_counts[k] for k in (0, 1, 2)},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
