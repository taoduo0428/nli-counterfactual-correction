#!/usr/bin/env bash
set -euo pipefail

# Optional on mainland China cloud GPU servers (e.g. AutoDL):
# export HF_ENDPOINT="https://hf-mirror.com"

# Set SMOKE=1 for a quick sanity run before launching full 392k MNLI training:
#   SMOKE=1 bash scripts/run_all_server.sh
SMOKE="${SMOKE:-0}"
SEED=42
DATASET="multi_nli"
OUT_ROOT="outputs"

# Auto-detect GPU VRAM (MiB) and CPU cores so the same script works on T4/V100/3090/4090/A10/A100/H100
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 0)
CPU_CORES=$(nproc 2>/dev/null || echo 4)
NUM_WORKERS="${NUM_WORKERS:-$(( CPU_CORES < 8 ? CPU_CORES : 8 ))}"

# Keep effective batch size = 128 for BERT & DeBERTa across all GPU tiers via grad_accum
if [ "${VRAM_MB:-0}" -ge 40000 ]; then
  TIER=">=40GB (A100/H100)"
  BERT_BS="${BERT_BS:-128}"; BERT_GA="${BERT_GA:-1}"
  DEBERTA_BS="${DEBERTA_BS:-64}"; DEBERTA_GA="${DEBERTA_GA:-2}"
  BILSTM_BS="${BILSTM_BS:-256}"
elif [ "${VRAM_MB:-0}" -ge 20000 ]; then
  TIER="24GB (3090/4090/A10/L4)"
  BERT_BS="${BERT_BS:-64}"; BERT_GA="${BERT_GA:-2}"
  DEBERTA_BS="${DEBERTA_BS:-32}"; DEBERTA_GA="${DEBERTA_GA:-4}"
  BILSTM_BS="${BILSTM_BS:-128}"
else
  TIER="<=16GB (T4/V100/small GPU)"
  BERT_BS="${BERT_BS:-32}"; BERT_GA="${BERT_GA:-4}"
  DEBERTA_BS="${DEBERTA_BS:-16}"; DEBERTA_GA="${DEBERTA_GA:-8}"
  BILSTM_BS="${BILSTM_BS:-64}"
fi

echo ">>> Detected GPU VRAM=${VRAM_MB} MiB [${TIER}], workers=${NUM_WORKERS}"
echo ">>> Batch plan: BiLSTM=${BILSTM_BS} | BERT=${BERT_BS}x${BERT_GA} | DeBERTa=${DEBERTA_BS}x${DEBERTA_GA} (amp=auto)"

if [ "$SMOKE" = "1" ]; then
  EXTRA_ARGS=(--max-train-samples 1000 --max-val-samples 300)
  EPOCHS_BILSTM=1
  EPOCHS_TRANSFORMER=1
  OUT_ROOT="outputs_smoke"
  echo ">>> Running in SMOKE mode (1000 train / 300 val, 1 epoch) -> ${OUT_ROOT}/"
else
  EXTRA_ARGS=()
  EPOCHS_BILSTM=6
  EPOCHS_TRANSFORMER=3
  echo ">>> Running FULL MNLI benchmark -> ${OUT_ROOT}/"
fi

echo "=== 1/5: BiLSTM + Masked GatedAttention baseline ==="
python train.py \
  --arch bilstm \
  --dataset "$DATASET" \
  --batch-size "$BILSTM_BS" \
  --num-workers "$NUM_WORKERS" \
  --amp auto \
  --epochs "$EPOCHS_BILSTM" \
  --lr 2e-4 \
  --seed "$SEED" \
  --output-dir "${OUT_ROOT}/bilstm_gated" \
  "${EXTRA_ARGS[@]}"
python analyze_errors.py "${OUT_ROOT}/bilstm_gated"

echo "=== 2/5: BERT-base Full Fine-Tuning ([CLS] pooling) ==="
python train.py \
  --arch transformer \
  --model-name bert-base-uncased \
  --pooling cls \
  --dataset "$DATASET" \
  --batch-size "$BERT_BS" \
  --grad-accum "$BERT_GA" \
  --num-workers "$NUM_WORKERS" \
  --amp auto \
  --epochs "$EPOCHS_TRANSFORMER" \
  --lr 5e-5 \
  --warmup-ratio 0.1 \
  --seed "$SEED" \
  --output-dir "${OUT_ROOT}/bert_cls" \
  "${EXTRA_ARGS[@]}"
python analyze_errors.py "${OUT_ROOT}/bert_cls"

echo "=== 3/5: BERT-base Full Fine-Tuning (Mean pooling ablation) ==="
python train.py \
  --arch transformer \
  --model-name bert-base-uncased \
  --pooling mean \
  --dataset "$DATASET" \
  --batch-size "$BERT_BS" \
  --grad-accum "$BERT_GA" \
  --num-workers "$NUM_WORKERS" \
  --amp auto \
  --epochs "$EPOCHS_TRANSFORMER" \
  --lr 5e-5 \
  --warmup-ratio 0.1 \
  --seed "$SEED" \
  --output-dir "${OUT_ROOT}/bert_mean" \
  "${EXTRA_ARGS[@]}"
python analyze_errors.py "${OUT_ROOT}/bert_mean"

echo "=== 4/5: BERT-base LoRA Fine-Tuning (PEFT ablation) ==="
python train.py \
  --arch transformer \
  --model-name bert-base-uncased \
  --pooling cls \
  --use-lora \
  --lora-r 8 \
  --lora-alpha 16 \
  --dataset "$DATASET" \
  --batch-size "$BERT_BS" \
  --grad-accum "$BERT_GA" \
  --num-workers "$NUM_WORKERS" \
  --amp auto \
  --epochs "$EPOCHS_TRANSFORMER" \
  --lr 2e-4 \
  --warmup-ratio 0.1 \
  --seed "$SEED" \
  --output-dir "${OUT_ROOT}/bert_lora" \
  "${EXTRA_ARGS[@]}"
python analyze_errors.py "${OUT_ROOT}/bert_lora"

echo "=== 5/5: DeBERTa-v3-base Full Fine-Tuning (Verifier backbone) ==="
python train.py \
  --arch transformer \
  --model-name microsoft/deberta-v3-base \
  --pooling cls \
  --dataset "$DATASET" \
  --batch-size "$DEBERTA_BS" \
  --grad-accum "$DEBERTA_GA" \
  --num-workers "$NUM_WORKERS" \
  --amp auto \
  --epochs "$EPOCHS_TRANSFORMER" \
  --lr 3e-5 \
  --warmup-ratio 0.1 \
  --seed "$SEED" \
  --output-dir "${OUT_ROOT}/deberta_v3_base" \
  "${EXTRA_ARGS[@]}"
python analyze_errors.py "${OUT_ROOT}/deberta_v3_base"

echo "=== Verifier Quick Check on DeBERTa-v3-base ==="
python verifier.py \
  --run-dir "${OUT_ROOT}/deberta_v3_base" \
  --premise "The method achieved 84.2% accuracy on MNLI matched without using external data." \
  --hypothesis "External training data was required to reach 84.2% accuracy."

echo "=== Benchmark Summary Table ==="
OUT_ROOT="$OUT_ROOT" python - <<'PY'
import glob, json, os
out_root = os.environ["OUT_ROOT"]
print("| Run | Trainable Params | Peak VRAM (MB) | Time (s) | Matched Acc / F1 | Mismatched Acc / F1 | Negation Acc (m) | High-Overlap False-Ent (m) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for fp in sorted(glob.glob(f"{out_root}/*/metrics.json")):
    run_dir = os.path.dirname(fp)
    run = os.path.basename(run_dir)
    d = json.load(open(fp, encoding="utf-8"))
    ev = d["final_eval"]
    m = ev.get("val_matched", {})
    mm = ev.get("val_mismatched", {})
    err_fp = os.path.join(run_dir, "error_analysis_val_matched.json")
    neg_acc, false_ent = "-", "-"
    if os.path.exists(err_fp):
        err = json.load(open(err_fp, encoding="utf-8"))
        na = err["slices"]["negation"]["accuracy"]
        fe = err["slices"]["high_lexical_overlap"]["false_entailment_rate"]
        neg_acc = f"{na:.4f}" if na is not None else "-"
        false_ent = f"{fe:.4f}" if fe is not None else "-"
    print(
        f"| {run} | {d['trainable_params']:,} ({d['trainable_ratio_pct']:.2f}%) | "
        f"{d['peak_vram_mb']:.0f} | {d['training_duration_sec']:.0f} | "
        f"{m.get('accuracy', 0):.4f} / {m.get('macro_f1', 0):.4f} | "
        f"{mm.get('accuracy', 0):.4f} / {mm.get('macro_f1', 0):.4f} | "
        f"{neg_acc} | {false_ent} |"
    )
PY
