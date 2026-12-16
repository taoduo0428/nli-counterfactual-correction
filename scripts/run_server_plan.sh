#!/usr/bin/env bash
# Audited GPU server launcher (Phase 1 benchmarks + Phase 2 counterfactual correction).
# Override BERT_ROOT / PYTHON / DATA_DIR / MODELS_DIR / OUT_ROOT via environment variables.
# Does NOT run automatically on upload. Invoke with a specific subcommand when GPUs are free:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_server_plan.sh phase1_modernbert
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_server_plan.sh phase1_deberta
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_server_plan.sh eval <hf_model_dir> <out_dir> [correction_ckpt]
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_server_plan.sh cf_kill
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_server_plan.sh kill_test
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_server_plan.sh stage_b_full
set -euo pipefail

BERT_ROOT="${BERT_ROOT:-$PWD/workspace}"
PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-$BERT_ROOT/data}"
MODELS_DIR="${MODELS_DIR:-$BERT_ROOT/models}"
OUT_ROOT="${OUT_ROOT:-$BERT_ROOT/outputs}"
export HF_HOME="${HF_HOME:-$BERT_ROOT/hf_cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

resolve_model() {
  local short="$1"
  local fallback="$2"
  if [ -d "$MODELS_DIR/$short" ]; then
    echo "$MODELS_DIR/$short"
  else
    echo "$fallback"
  fi
}

SEED="${SEED:-17}"
GENTLE="${GENTLE:-0}"
RESUME="${RESUME:-0}"
STOP_AFTER_EPOCH="${STOP_AFTER_EPOCH:-}"
EVAL_STEPS="${EVAL_STEPS:-2000}"

if [ "$GENTLE" = "1" ]; then
  # Shared-GPU gentle mode: ~4-6 GB VRAM, low CPU priority, keeps resumable checkpoint.pt per epoch.
  BS_FULL=32
  ACCUM_FULL=2
  WORKERS="${WORKERS:-2}"
  PREFIX=(nice -n 10)
  SAVE_FLAGS=()
else
  BS_FULL=64
  ACCUM_FULL=1
  WORKERS="${WORKERS:-4}"
  PREFIX=()
  SAVE_FLAGS=(--save-only-best)
fi

RESUME_FLAGS=()
if [ "$RESUME" = "1" ]; then
  RESUME_FLAGS+=(--resume)
fi
if [ -n "$STOP_AFTER_EPOCH" ]; then
  RESUME_FLAGS+=(--stop-after-epoch "$STOP_AFTER_EPOCH")
fi

CMD="${1:-help}"
shift || true

case "$CMD" in
  phase1_modernbert)
    MOD="$(resolve_model ModernBERT-base answerdotai/ModernBERT-base)"
    LR_VAL="${LR:-3e-5}"
    LLRD_VAL="${LLRD:-0.95}"
    TAG="${TAG:-modernbert_a2_s${SEED}}"
    echo "[Phase 1] ModernBERT-base ($MOD, native mean head, bs=${BS_FULL}x${ACCUM_FULL}, lr=$LR_VAL, head_lr=1e-4, llrd=$LLRD_VAL, seed=$SEED, gentle=$GENTLE)"
    "${PREFIX[@]}" "$PYTHON" train.py \
      --arch transformer \
      --model-name "$MOD" \
      --head-mode native \
      --prepared-data-dir "$DATA_DIR" \
      --max-length 256 \
      --batch-size "$BS_FULL" \
      --grad-accum "$ACCUM_FULL" \
      --epochs 3 \
      --eval-steps "$EVAL_STEPS" \
      --lr "$LR_VAL" \
      --head-lr 1e-4 \
      --llrd "$LLRD_VAL" \
      --warmup-ratio 0.06 \
      --amp bf16 \
      --num-workers "$WORKERS" \
      --seed "$SEED" \
      "${SAVE_FLAGS[@]}" \
      "${RESUME_FLAGS[@]}" \
      --output-dir "$OUT_ROOT/$TAG"
    ;;

  phase1_deberta)
    MOD="$(resolve_model deberta-v3-base microsoft/deberta-v3-base)"
    LR_VAL="${LR:-2e-5}"
    echo "[Phase 1] DeBERTa-v3-base accuracy anchor ($MOD, native head, lr=$LR_VAL, llrd=0.95, seed=$SEED, gentle=$GENTLE)"
    "${PREFIX[@]}" "$PYTHON" train.py \
      --arch transformer \
      --model-name "$MOD" \
      --head-mode native \
      --prepared-data-dir "$DATA_DIR" \
      --max-length 256 \
      --batch-size 32 \
      --grad-accum 2 \
      --epochs 3 \
      --eval-steps "$EVAL_STEPS" \
      --lr "$LR_VAL" \
      --head-lr 1e-4 \
      --llrd 0.95 \
      --warmup-ratio 0.06 \
      --amp none \
      --num-workers "$WORKERS" \
      --seed "$SEED" \
      "${SAVE_FLAGS[@]}" \
      "${RESUME_FLAGS[@]}" \
      --output-dir "$OUT_ROOT/deberta_v3_base_s${SEED}"
    ;;

  phase1_ettin)
    MOD="$(resolve_model ettin-encoder-150m jhu-clsp/ettin-encoder-150m)"
    LR_VAL="${LR:-3e-5}"
    echo "[Phase 1] Ettin-150m (ICLR 2026, $MOD, native head, bs=${BS_FULL}x${ACCUM_FULL}, lr=$LR_VAL, llrd=0.95, seed=$SEED, gentle=$GENTLE)"
    "${PREFIX[@]}" "$PYTHON" train.py \
      --arch transformer \
      --model-name "$MOD" \
      --head-mode native \
      --prepared-data-dir "$DATA_DIR" \
      --max-length 256 \
      --batch-size "$BS_FULL" \
      --grad-accum "$ACCUM_FULL" \
      --epochs 3 \
      --eval-steps "$EVAL_STEPS" \
      --lr "$LR_VAL" \
      --head-lr 1e-4 \
      --llrd 0.95 \
      --warmup-ratio 0.06 \
      --amp bf16 \
      --num-workers "$WORKERS" \
      --seed "$SEED" \
      "${SAVE_FLAGS[@]}" \
      "${RESUME_FLAGS[@]}" \
      --output-dir "$OUT_ROOT/ettin_150m_s${SEED}"
    ;;

  phase1_modernbert_sf)
    MOD="$(resolve_model ModernBERT-base answerdotai/ModernBERT-base)"
    # Schedule-Free AdamW (Defazio et al., NeurIPS 2024) requires ~2-3x larger LR than decayed AdamW.
    LR_VAL="${LR:-5e-5}"
    echo "[Phase 1] ModernBERT-base + Schedule-Free AdamW (NeurIPS 2024, bs=${BS_FULL}x${ACCUM_FULL}, lr=$LR_VAL, seed=$SEED, gentle=$GENTLE)"
    "${PREFIX[@]}" "$PYTHON" train.py \
      --arch transformer \
      --model-name "$MOD" \
      --head-mode native \
      --optimizer schedule_free \
      --prepared-data-dir "$DATA_DIR" \
      --max-length 256 \
      --batch-size "$BS_FULL" \
      --grad-accum "$ACCUM_FULL" \
      --epochs 3 \
      --eval-steps "$EVAL_STEPS" \
      --lr "$LR_VAL" \
      --head-lr 2e-4 \
      --llrd 0.95 \
      --warmup-ratio 0.06 \
      --amp bf16 \
      --num-workers "$WORKERS" \
      --seed "$SEED" \
      "${SAVE_FLAGS[@]}" \
      "${RESUME_FLAGS[@]}" \
      --output-dir "$OUT_ROOT/modernbert_sf_s${SEED}"
    ;;

  phase1_modernbert_lora)
    MOD="$(resolve_model ModernBERT-base answerdotai/ModernBERT-base)"
    echo "[Phase 1] ModernBERT-base + LoRA r=8 control for DoRA (seed=$SEED)"
    "$PYTHON" train.py \
      --arch transformer \
      --model-name "$MOD" \
      --head-mode native \
      --use-lora \
      --lora-r 8 \
      --lora-alpha 16 \
      --prepared-data-dir "$DATA_DIR" \
      --max-length 256 \
      --batch-size 64 \
      --grad-accum 1 \
      --epochs 3 \
      --eval-steps "$EVAL_STEPS" \
      --lr 2e-4 \
      --warmup-ratio 0.06 \
      --amp bf16 \
      --num-workers "$WORKERS" \
      --seed "$SEED" \
      --save-only-best \
      --output-dir "$OUT_ROOT/modernbert_lora_s${SEED}"
    ;;

  phase1_modernbert_dora)
    MOD="$(resolve_model ModernBERT-base answerdotai/ModernBERT-base)"
    echo "[Phase 1] ModernBERT-base + DoRA r=8 (ICML 2024, seed=$SEED)"
    "$PYTHON" train.py \
      --arch transformer \
      --model-name "$MOD" \
      --head-mode native \
      --use-dora \
      --lora-r 8 \
      --lora-alpha 16 \
      --prepared-data-dir "$DATA_DIR" \
      --max-length 256 \
      --batch-size 64 \
      --grad-accum 1 \
      --epochs 3 \
      --eval-steps "$EVAL_STEPS" \
      --lr 2e-4 \
      --warmup-ratio 0.06 \
      --amp bf16 \
      --num-workers "$WORKERS" \
      --seed "$SEED" \
      --save-only-best \
      --output-dir "$OUT_ROOT/modernbert_dora_s${SEED}"
    ;;

  phase1_legacy_baselines)
    BERT_MOD="$(resolve_model bert-base-uncased bert-base-uncased)"
    SBERT_MOD="$(resolve_model static-retrieval-mrl-en-v1 sentence-transformers/static-retrieval-mrl-en-v1)"
    echo "[Phase 1] Historical baselines (BiLSTM+GatedAttn 8ep@3e-4, BERT CLS/Mean/LoRA 3ep, seed=$SEED)"
    "$PYTHON" train.py --arch bilstm --model-name "$SBERT_MOD" --prepared-data-dir "$DATA_DIR" --max-length 128 --batch-size 128 --epochs 8 --lr 3e-4 --warmup-ratio 0.06 --amp bf16 --num-workers "$WORKERS" --seed "$SEED" --save-only-best --output-dir "$OUT_ROOT/o1_bilstm_s${SEED}"
    "$PYTHON" train.py --arch transformer --model-name "$BERT_MOD" --head-mode custom --pooling cls --prepared-data-dir "$DATA_DIR" --max-length 256 --batch-size 64 --epochs 3 --eval-steps "$EVAL_STEPS" --lr 3e-5 --warmup-ratio 0.06 --amp bf16 --num-workers "$WORKERS" --seed "$SEED" --save-only-best --output-dir "$OUT_ROOT/o2_bert_cls_s${SEED}"
    "$PYTHON" train.py --arch transformer --model-name "$BERT_MOD" --head-mode custom --pooling mean --prepared-data-dir "$DATA_DIR" --max-length 256 --batch-size 64 --epochs 3 --eval-steps "$EVAL_STEPS" --lr 3e-5 --warmup-ratio 0.06 --amp bf16 --num-workers "$WORKERS" --seed "$SEED" --save-only-best --output-dir "$OUT_ROOT/o3_bert_mean_s${SEED}"
    "$PYTHON" train.py --arch transformer --model-name "$BERT_MOD" --head-mode custom --pooling cls --use-lora --lora-r 8 --lora-alpha 16 --prepared-data-dir "$DATA_DIR" --max-length 256 --batch-size 64 --epochs 3 --eval-steps "$EVAL_STEPS" --lr 2e-4 --warmup-ratio 0.06 --amp bf16 --num-workers "$WORKERS" --seed "$SEED" --save-only-best --output-dir "$OUT_ROOT/o4_bert_lora_s${SEED}"
    ;;

  eval)
    HF_DIR="${1:?Pass hf_model_dir}"
    EVAL_OUT="${2:?Pass output_dir}"
    CORR_CKPT="${3:-}"
    EXTRA=()
    if [ -n "$CORR_CKPT" ]; then
      EXTRA+=(--correction-ckpt "$CORR_CKPT")
    fi
    "$PYTHON" eval_suite.py \
      --hf-model-dir "$HF_DIR" \
      --prepared-data-dir "$DATA_DIR" \
      --output-dir "$EVAL_OUT" \
      --batch-size 128 \
      --max-length 256 \
      --amp bf16 \
      "${EXTRA[@]}"
    ;;

  cf_kill)
    QWEN_MOD="$(resolve_model Qwen2.5-7B-Instruct Qwen/Qwen2.5-7B-Instruct)"
    echo "[Phase 2] Generating Kill-Test CF pairs via $QWEN_MOD (vLLM)"
    mkdir -p "$DATA_DIR/cf"
    "$PYTHON" scripts/generate_cf_vllm.py \
      --model "$QWEN_MOD" \
      --seed-jsonl "$DATA_DIR/mnli/mnli_fit.jsonl" \
      --forbid-family-jsonl "$DATA_DIR/mnli/mnli_select.jsonl" "$DATA_DIR/mnli/mnli_cal_a.jsonl" "$DATA_DIR/mnli/mnli_cal_b.jsonl" \
      --out-jsonl "$DATA_DIR/cf/cf_kill_train.jsonl" \
      --audit-csv "$DATA_DIR/cf/cf_kill_audit300.csv" \
      --n-flip 512 --n-equiv 512 --seed "$SEED"
    "$PYTHON" scripts/generate_cf_vllm.py \
      --model "$QWEN_MOD" \
      --seed-jsonl "$DATA_DIR/mnli/mnli_select.jsonl" \
      --forbid-family-jsonl "$DATA_DIR/mnli/mnli_fit.jsonl" "$DATA_DIR/mnli/mnli_cal_a.jsonl" "$DATA_DIR/mnli/mnli_cal_b.jsonl" \
      --out-jsonl "$DATA_DIR/cf/cf_kill_select.jsonl" \
      --n-flip 1000 --n-equiv 1000 --seed "$((SEED + 1))"
    ;;

  kill_test)
    BASE_DIR="${1:-$OUT_ROOT/modernbert_a2_s${SEED}/best_hf_model}"
    # 512 Units / 16 units_per_microbatch = 32 updates/epoch -> 10 epochs = exact 320 updates!
    echo "[Phase 2] Running 320-update Kill-Test control arm vs Top-1 AlignScalarHead on $BASE_DIR"
    "$PYTHON" train_correction.py \
      --base-model-dir "$BASE_DIR" \
      --prepared-data-dir "$DATA_DIR" \
      --cf-train-path "$DATA_DIR/cf/cf_kill_train.jsonl" \
      --cf-select-path "$DATA_DIR/cf/cf_kill_select.jsonl" \
      --variant kill_control \
      --max-id-anchors 8192 \
      --units-per-microbatch 16 --grad-accum 1 --epochs 10 --max-updates 320 --eval-every 64 \
      --amp bf16 --seed "$SEED" \
      --output-dir "$OUT_ROOT/kill_control_s${SEED}"

    "$PYTHON" train_correction.py \
      --base-model-dir "$BASE_DIR" \
      --prepared-data-dir "$DATA_DIR" \
      --cf-train-path "$DATA_DIR/cf/cf_kill_train.jsonl" \
      --cf-select-path "$DATA_DIR/cf/cf_kill_select.jsonl" \
      --variant top1_align \
      --max-id-anchors 8192 \
      --units-per-microbatch 16 --grad-accum 1 --epochs 10 --max-updates 320 --eval-every 64 \
      --amp bf16 --seed "$SEED" \
      --output-dir "$OUT_ROOT/kill_top1_s${SEED}"
    ;;

  stage_b_full)
    BASE_DIR="${1:-$OUT_ROOT/modernbert_a2_s${SEED}/best_hf_model}"
    VARIANT="${VARIANT:-top1_align}"
    # 6000 Units / 16 units_per_microbatch = 375 updates/epoch -> 5 epochs = 1875 updates.
    echo "[Phase 2] Full Stage-B ($VARIANT, 5 epochs = 1875 updates) on $BASE_DIR"
    "$PYTHON" train_correction.py \
      --base-model-dir "$BASE_DIR" \
      --prepared-data-dir "$DATA_DIR" \
      --cf-train-path "$DATA_DIR/cf/cf_full_train.jsonl" \
      --cf-select-path "$DATA_DIR/cf/cf_kill_select.jsonl" \
      --variant "$VARIANT" \
      --units-per-microbatch 16 --grad-accum 1 --epochs 5 --eval-every 125 \
      --fit-binary-temp \
      --amp bf16 --seed "$SEED" \
      --output-dir "$OUT_ROOT/stage_b_${VARIANT}_s${SEED}"
    ;;

  *)
    echo "Usage: CUDA_VISIBLE_DEVICES=<id> bash scripts/run_server_plan.sh <subcommand>"
    echo "Subcommands: phase1_modernbert | phase1_deberta | phase1_ettin | phase1_modernbert_sf | phase1_modernbert_lora | phase1_modernbert_dora | phase1_legacy_baselines | eval | cf_kill | kill_test | stage_b_full"
    ;;
esac
