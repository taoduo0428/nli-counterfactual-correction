"""Pre-download base pretrained models into a local directory (CPU-only, ModelScope first + HF fallback)."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# (short_dir_name, modelscope_candidates, hf_repo_id, ignore_bin_files)
BASE_SPECS: List[Tuple[str, List[str], str, bool]] = [
    ("ModernBERT-base", ["answerdotai/ModernBERT-base"], "answerdotai/ModernBERT-base", True),
    ("deberta-v3-base", ["microsoft/deberta-v3-base", "AI-ModelScope/deberta-v3-base"], "microsoft/deberta-v3-base", False),
    ("bert-base-uncased", ["google-bert/bert-base-uncased", "AI-ModelScope/bert-base-uncased"], "bert-base-uncased", True),
    (
        "static-retrieval-mrl-en-v1",
        ["sentence-transformers/static-retrieval-mrl-en-v1"],
        "sentence-transformers/static-retrieval-mrl-en-v1",
        True,
    ),
]

OPTIONAL_SPECS: Dict[str, Tuple[str, List[str], str, bool]] = {
    "deberta_large": (
        "deberta-v3-large",
        ["microsoft/deberta-v3-large", "AI-ModelScope/deberta-v3-large"],
        "microsoft/deberta-v3-large",
        False,
    ),
    "ettin_150m": ("ettin-encoder-150m", ["jhu-clsp/ettin-encoder-150m"], "jhu-clsp/ettin-encoder-150m", False),
    "qwen7b": ("Qwen2.5-7B-Instruct", ["Qwen/Qwen2.5-7B-Instruct"], "Qwen/Qwen2.5-7B-Instruct", True),
}

BASE_IGNORE = [
    "*.h5",
    "*.msgpack",
    "*.ot",
    "*.onnx",
    "*.onnx_data",
    "onnx/*",
    "openvino/*",
    "tf_model*",
    "flax_model*",
    "rust_model*",
]


def download_one(
    short_name: str,
    ms_candidates: List[str],
    hf_repo: str,
    ignore_bin: bool,
    models_root: str,
) -> Dict[str, Any]:
    local_dir = os.path.join(models_root, short_name)
    os.makedirs(local_dir, exist_ok=True)
    ignores = list(BASE_IGNORE) + (["*.bin"] if ignore_bin else [])

    # 1. Try ModelScope first (high-speed domestic mirror, avoids HF egress throttling)
    try:
        from modelscope.hub.snapshot_download import snapshot_download as ms_download

        for ms_id in ms_candidates:
            try:
                print(f"[cache:modelscope] Downloading {ms_id} -> {local_dir} ...", flush=True)
                path = ms_download(ms_id, local_dir=local_dir, ignore_patterns=ignores)
                print(f"[cache:modelscope] Ready: {short_name} ({ms_id})", flush=True)
                return {"source": "modelscope", "repo_id": ms_id, "local_dir": path}
            except Exception as exc:
                print(f"[warn] ModelScope {ms_id} failed: {exc}", flush=True)
    except ImportError:
        pass

    # 2. Fallback to Hugging Face Hub
    from huggingface_hub import snapshot_download as hf_download

    print(f"[cache:hf] Downloading {hf_repo} -> {local_dir} ...", flush=True)
    path = hf_download(
        repo_id=hf_repo,
        local_dir=local_dir,
        ignore_patterns=ignores,
        max_workers=2,
        etag_timeout=30,
    )
    print(f"[cache:hf] Ready: {short_name} ({hf_repo})", flush=True)
    return {"source": "huggingface", "repo_id": hf_repo, "local_dir": path}


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-download base NLI models into local models_root on CPU.")
    p.add_argument("--models-root", type=str, required=True, help="Directory such as ./workspace/models")
    p.add_argument("--include-deberta-large", action="store_true")
    p.add_argument("--include-ettin", action="store_true")
    p.add_argument("--include-qwen7b", action="store_true")
    args = p.parse_args()

    os.makedirs(args.models_root, exist_ok=True)
    specs = list(BASE_SPECS)
    if args.include_deberta_large:
        specs.append(OPTIONAL_SPECS["deberta_large"])
    if args.include_ettin:
        specs.append(OPTIONAL_SPECS["ettin_150m"])
    if args.include_qwen7b:
        specs.append(OPTIONAL_SPECS["qwen7b"])

    manifest: Dict[str, Any] = {
        "cached_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_root": args.models_root,
        "models": {},
    }
    for short_name, ms_cands, hf_repo, ignore_bin in specs:
        manifest["models"][short_name] = download_one(short_name, ms_cands, hf_repo, ignore_bin, args.models_root)

    manifest_path = os.path.join(args.models_root, "models_manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved models manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
