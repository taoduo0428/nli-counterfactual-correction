"""Download, standardize, and group-split core NLI datasets into a self-contained directory.

Datasets prepared (all canonical labels: entailment=0, neutral=1, contradiction=2):
  1. MNLI (nyu-mll/multi_nli): premise/family-grouped fit / select / cal_a / cal_b + val_matched / val_mismatched
  2. HANS (official GitHub TSV): validation (30k) + train (30k), preserving heuristic/subcase/template
  3. ANLI (facebook/anli): dev_r1..r3 + test_r1..r3 (optional train_r1..r3)
  4. ChaosNLI (earino/chaosnli): snli (1,514) + mnli_m (1,599) with 100-vote human label distributions
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import unicodedata
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from datasets import load_dataset

PINNED_REVISIONS = {
    "nyu-mll/multi_nli": "da70db2af9d09693783c3320c4249840212ee221",
    "facebook/anli": "8e4813d81f46d313dac7892e1c28076917cfcdf9",
    "earino/chaosnli": "bf8d66a1d3434ac8b90ffc392b1b5e44bdf7e439",
}

HANS_URLS = {
    "train": [
        "https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_train_set.txt",
        "https://ghfast.top/https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_train_set.txt",
    ],
    "validation": [
        "https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt",
        "https://ghfast.top/https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt",
    ],
}

MAJORITY_MAP = {"e": 0, "n": 1, "c": 2, "entailment": 0, "neutral": 1, "contradiction": 2}


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).split()).lower()


def make_family_id(premise: str) -> str:
    return hashlib.sha1(normalize_text(premise).encode("utf-8")).hexdigest()[:16]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> Tuple[int, str]:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count, sha256_file(path)


def load_hf_with_fallback(
    dataset_id: str,
    config: Optional[str] = None,
    split: Optional[str] = None,
) -> Tuple[Any, str]:
    pinned = PINNED_REVISIONS.get(dataset_id)
    kwargs: Dict[str, Any] = {}
    if split is not None:
        kwargs["split"] = split
    if pinned:
        try:
            ds = load_dataset(dataset_id, config, revision=pinned, **kwargs) if config else load_dataset(dataset_id, revision=pinned, **kwargs)
            return ds, pinned
        except Exception as exc:
            print(f"[warn] pinned revision {pinned} for {dataset_id} failed ({exc}); falling back to default branch.")
    ds = load_dataset(dataset_id, config, **kwargs) if config else load_dataset(dataset_id, **kwargs)
    return ds, "default"


def prepare_mnli(out_dir: str, seed: int, target_select: int, target_cal_a: int, target_cal_b: int) -> Dict[str, Any]:
    print("[1/4] Preparing MNLI (nyu-mll/multi_nli)...")
    ds_all, used_rev = load_hf_with_fallback("nyu-mll/multi_nli")
    train_raw = ds_all["train"]

    # Group identical normalized (premise, hypothesis) pairs to exclude conflicting labels cleanly.
    pair_buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    invalid_rows = 0
    for idx, item in enumerate(train_raw):
        lbl = int(item.get("label", -1))
        p = str(item.get("premise") or "")
        h = str(item.get("hypothesis") or "")
        if lbl not in (0, 1, 2) or not p.strip() or not h.strip():
            invalid_rows += 1
            continue
        key = (normalize_text(p), normalize_text(h))
        pair_buckets[key].append(
            {
                "id": str(item.get("pairID") or f"mnli_train_{idx}"),
                "family_id": make_family_id(p),
                "premise": p,
                "hypothesis": h,
                "label": lbl,
                "genre": str(item.get("genre") or ""),
            }
        )

    clean_rows: List[Dict[str, Any]] = []
    conflict_rows: List[Dict[str, Any]] = []
    exact_dups_dropped = 0
    for bucket in pair_buckets.values():
        distinct_labels = {r["label"] for r in bucket}
        if len(distinct_labels) > 1:
            conflict_rows.extend(bucket)
        else:
            clean_rows.append(bucket[0])
            exact_dups_dropped += len(bucket) - 1

    # Group by premise family_id so no premise family crosses split boundaries.
    families: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in clean_rows:
        families[row["family_id"]].append(row)

    family_ids = sorted(families.keys())
    rng = random.Random(seed)
    rng.shuffle(family_ids)

    splits: Dict[str, List[Dict[str, Any]]] = {"cal_b": [], "cal_a": [], "select": [], "fit": []}
    split_fams: Dict[str, set] = {k: set() for k in splits}
    targets = [("cal_b", target_cal_b), ("cal_a", target_cal_a), ("select", target_select)]

    t_idx = 0
    for fid in family_ids:
        while t_idx < len(targets) and len(splits[targets[t_idx][0]]) >= targets[t_idx][1]:
            t_idx += 1
        bucket_name = targets[t_idx][0] if t_idx < len(targets) else "fit"
        splits[bucket_name].extend(families[fid])
        split_fams[bucket_name].add(fid)

    # Strict family disjointness assertion across train-derived splits.
    names = list(split_fams.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_fams[names[i]] & split_fams[names[j]]
            if overlap:
                raise RuntimeError(f"Family leakage between {names[i]} and {names[j]}: {len(overlap)} families")

    mnli_dir = os.path.join(out_dir, "mnli")
    files_meta: Dict[str, Any] = {}
    for split_name, rows in splits.items():
        path = os.path.join(mnli_dir, f"mnli_{split_name}.jsonl")
        n, digest = write_jsonl(path, rows)
        files_meta[split_name] = {
            "path": os.path.relpath(path, out_dir).replace("\\", "/"),
            "count": n,
            "families": len(split_fams[split_name]),
            "sha256": digest,
        }

    if conflict_rows:
        c_path = os.path.join(mnli_dir, "mnli_train_conflicts.jsonl")
        cn, cd = write_jsonl(c_path, conflict_rows)
        files_meta["train_conflicts"] = {
            "path": os.path.relpath(c_path, out_dir).replace("\\", "/"),
            "count": cn,
            "sha256": cd,
        }

    for hf_split, out_name in (("validation_matched", "val_matched"), ("validation_mismatched", "val_mismatched")):
        eval_rows = []
        for idx, item in enumerate(ds_all[hf_split]):
            lbl = int(item.get("label", -1))
            if lbl not in (0, 1, 2):
                continue
            p = str(item.get("premise") or "")
            h = str(item.get("hypothesis") or "")
            eval_rows.append(
                {
                    "id": str(item.get("pairID") or f"mnli_{out_name}_{idx}"),
                    "family_id": make_family_id(p),
                    "premise": p,
                    "hypothesis": h,
                    "label": lbl,
                    "genre": str(item.get("genre") or ""),
                }
            )
        path = os.path.join(mnli_dir, f"mnli_{out_name}.jsonl")
        n, digest = write_jsonl(path, eval_rows)
        files_meta[out_name] = {
            "path": os.path.relpath(path, out_dir).replace("\\", "/"),
            "count": n,
            "sha256": digest,
        }

    return {
        "dataset_id": "nyu-mll/multi_nli",
        "revision": used_rev,
        "seed": seed,
        "raw_train_count": len(train_raw),
        "invalid_rows_skipped": invalid_rows,
        "exact_duplicates_dropped": exact_dups_dropped,
        "conflict_rows_excluded": len(conflict_rows),
        "family_disjoint_verified": True,
        "splits": files_meta,
    }


def download_file_with_fallback(urls: List[str], dest_path: str) -> Tuple[str, str]:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nli-data-prep/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            return url, sha256_file(dest_path)
        except Exception as exc:
            last_err = exc
            print(f"[warn] download failed from {url}: {exc}")
    raise RuntimeError(f"All HANS download URLs failed: {last_err}")


def prepare_hans(out_dir: str) -> Dict[str, Any]:
    print("[2/4] Preparing HANS (official TSV)...")
    hans_dir = os.path.join(out_dir, "hans")
    raw_dir = os.path.join(hans_dir, "raw")
    splits_meta: Dict[str, Any] = {}
    label_map = {"entailment": 0, "non-entailment": 1}

    for split_name, urls in HANS_URLS.items():
        raw_path = os.path.join(raw_dir, f"hans_{split_name}.tsv")
        used_url, raw_sha = download_file_with_fallback(urls, raw_path)
        rows = []
        with open(raw_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for idx, r in enumerate(reader):
                gold = r.get("gold_label", "").strip()
                if gold not in label_map:
                    continue
                p = str(r.get("sentence1") or "")
                h = str(r.get("sentence2") or "")
                rows.append(
                    {
                        "id": str(r.get("pairID") or f"hans_{split_name}_{idx}"),
                        "family_id": make_family_id(p),
                        "premise": p,
                        "hypothesis": h,
                        "label_binary": label_map[gold],
                        "gold_label": gold,
                        "heuristic": str(r.get("heuristic") or ""),
                        "subcase": str(r.get("subcase") or ""),
                        "template": str(r.get("template") or ""),
                    }
                )
        out_path = os.path.join(hans_dir, f"hans_{split_name}.jsonl")
        n, digest = write_jsonl(out_path, rows)
        splits_meta[split_name] = {
            "source_url": used_url,
            "raw_sha256": raw_sha,
            "path": os.path.relpath(out_path, out_dir).replace("\\", "/"),
            "count": n,
            "sha256": digest,
        }
    return {"dataset_id": "tommccoy1/hans (official TSV)", "splits": splits_meta}


def prepare_anli(out_dir: str, include_train: bool = False) -> Dict[str, Any]:
    print("[3/4] Preparing ANLI (facebook/anli)...")
    ds_all, used_rev = load_hf_with_fallback("facebook/anli")
    anli_dir = os.path.join(out_dir, "anli")
    target_splits = ["dev_r1", "test_r1", "dev_r2", "test_r2", "dev_r3", "test_r3"]
    if include_train:
        target_splits = ["train_r1", "train_r2", "train_r3"] + target_splits

    splits_meta: Dict[str, Any] = {}
    for split_name in target_splits:
        rows = []
        for idx, item in enumerate(ds_all[split_name]):
            lbl = int(item.get("label", -1))
            if lbl not in (0, 1, 2):
                continue
            p = str(item.get("premise") or "")
            h = str(item.get("hypothesis") or "")
            rows.append(
                {
                    "id": str(item.get("uid") or f"anli_{split_name}_{idx}"),
                    "family_id": make_family_id(p),
                    "premise": p,
                    "hypothesis": h,
                    "label": lbl,
                    "reason": str(item.get("reason") or ""),
                }
            )
        out_path = os.path.join(anli_dir, f"anli_{split_name}.jsonl")
        n, digest = write_jsonl(out_path, rows)
        splits_meta[split_name] = {
            "path": os.path.relpath(out_path, out_dir).replace("\\", "/"),
            "count": n,
            "sha256": digest,
        }
    return {"dataset_id": "facebook/anli", "revision": used_rev, "splits": splits_meta}


def prepare_chaosnli(out_dir: str) -> Dict[str, Any]:
    print("[4/4] Preparing ChaosNLI (earino/chaosnli: snli + mnli_m)...")
    chaos_dir = os.path.join(out_dir, "chaosnli")
    splits_meta: Dict[str, Any] = {}
    used_rev = "default"
    for cfg in ("snli", "mnli_m"):
        ds, used_rev = load_hf_with_fallback("earino/chaosnli", config=cfg, split="validation")
        rows = []
        for idx, item in enumerate(ds):
            ex = item.get("example") or {}
            p = str(ex.get("premise") or item.get("premise") or "")
            h = str(ex.get("hypothesis") or item.get("hypothesis") or "")
            dist = [float(x) for x in item["label_dist"]]
            if len(dist) != 3:
                raise ValueError(f"Unexpected ChaosNLI label_dist length: {len(dist)}")
            maj_raw = str(item.get("majority_label") or "").lower()
            maj = MAJORITY_MAP.get(maj_raw, int(max(range(3), key=lambda k: dist[k])))
            rows.append(
                {
                    "id": str(item.get("uid") or f"chaosnli_{cfg}_{idx}"),
                    "family_id": make_family_id(p),
                    "premise": p,
                    "hypothesis": h,
                    "label": maj,
                    "label_dist": dist,
                    "label_count": [int(x) for x in item.get("label_count", [])],
                    "majority_label": maj_raw,
                    "old_label": str(item.get("old_label") or ""),
                }
            )
        out_path = os.path.join(chaos_dir, f"chaosnli_{cfg}.jsonl")
        n, digest = write_jsonl(out_path, rows)
        splits_meta[cfg] = {
            "path": os.path.relpath(out_path, out_dir).replace("\\", "/"),
            "count": n,
            "sha256": digest,
        }
    return {"dataset_id": "earino/chaosnli", "revision": used_rev, "splits": splits_meta}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and standardize core NLI datasets.")
    parser.add_argument("--out-dir", type=str, required=True, help="Target data directory (e.g. ~/bert/data)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--target-select", type=int, default=10000)
    parser.add_argument("--target-cal-a", type=int, default=5000)
    parser.add_argument("--target-cal-b", type=int, default=5000)
    parser.add_argument("--include-anli-train", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest: Dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_label_map": {"entailment": 0, "neutral": 1, "contradiction": 2},
        "hf_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        "datasets": {},
    }
    manifest["datasets"]["mnli"] = prepare_mnli(
        args.out_dir, args.seed, args.target_select, args.target_cal_a, args.target_cal_b
    )
    manifest["datasets"]["hans"] = prepare_hans(args.out_dir)
    manifest["datasets"]["anli"] = prepare_anli(args.out_dir, include_train=args.include_anli_train)
    manifest["datasets"]["chaosnli"] = prepare_chaosnli(args.out_dir)

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved manifest to {manifest_path}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
