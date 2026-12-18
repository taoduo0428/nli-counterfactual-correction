# BERT-NLI — Modern NLI Benchmark, Counterfactual Post-Training Correction & Evidence Verifier

Reproducible PyTorch benchmark and post-training robustness study for 3-way English Natural Language Inference (`entailment=0`, `neutral=1`, `contradiction=2`), paired with a lightweight **evidence-verification module (`verifier.py`)** for downstream RAG gating and LLM post-training reward scoring.

- **Phase 1 (10 Full-Scale Models; 6 Modern Runs on All 8 Benchmarks)**: Architecture & training progression under an identical **family-disjoint** MNLI split (`mnli_fit` 372,482 / `select` 10,001 / `cal_a` 5,001 / `cal_b` 5,000; `seed=17`) — covering 4 legacy baselines (BiLSTM+GatedAttn, BERT-base CLS/Mean/LoRA) and 6 modern runs (ModernBERT-base, Schedule-Free AdamW, LoRA vs DoRA, Ettin-150m, DeBERTa-v3-base).
- **Phase 2 (21 Stage-B Runs + 5,000-Rep Paired Bootstrap)**: Frozen-base **N/C-conditional-preserving scalar correction** ($z' = (z_E^0 + r_\phi(x), z_N^0, z_C^0)$, $r_\phi \in (-4, 4)$, ~360K trainable params = 0.24% of backbone) trained with offline blind-verified counterfactual & equivalence pairs (`Qwen2.5-7B-Instruct`), evaluated against parameter-matched strong controls (`C1–C4`) and transferred across ModernBERT, Ettin-150m, and DeBERTa-v3-base.

> Full experiment breakdown and honest limitations: see [`RESULTS_REPORT.md`](./RESULTS_REPORT.md).

---

## Verified Benchmark Results

All modern models use independent `cal_a` temperature scaling (`T0`) and unified zero-exposure evaluation on official MNLI-m/mm (`9,815 / 9,832`), HANS (`30,000`, fixed `argmax_then_collapse`), ANLI R1–R3 (`1,000 / 1,000 / 1,200`), and ChaosNLI (`snli` 1,514 / `mnli_m` 1,599).

### Phase 1: Backbones, Optimizer & PEFT Trade-Offs (`seed=17`)

| Run | Config / Params | `T0` | MNLI-m (ECE) | MNLI-mm (ECE) | HANS (`lex / sub / con`) | ANLI R1 / R2 / R3 | HANS Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| `O1 BiLSTM+GatedAttn` | 56.5M, 8ep (Peak Ep4) | 1.316 | 68.12% | 67.89% | — | — | — |
| `O4 BERT-base LoRA` | r=8, 3ep | 1.107 | 80.11% | 81.11% | — | — | — |
| `O2 BERT-base CLS` | 109M, 3ep | 1.646 | 84.54% | 84.59% | — | — | — |
| `O3 BERT-base Mean` | 109M, 3ep | 1.682 | 84.58% | 84.53% | — | — | — |
| `ModernBERT-base` (AdamW) | 149.6M, LLRD 0.95 | 1.255 | 88.29% (0.0068) | **88.84%** (0.0069) | 69.50% (`94.4 / 61.4 / 52.7`) | 31.5 / 28.4 / 28.3% | 3,436 inst/s |
| `ModernBERT-base` (Schedule-Free) | NeurIPS 2024 | 1.251 | **88.40%** (0.0078) | 88.73% (**0.0044**) | 70.01% (`95.6 / 62.2 / 52.3`) | 31.8 / 28.6 / 28.5% | **3,791** inst/s |
| `ModernBERT-base` (LoRA r=8) | 0.93% params | 1.079 | 88.32% (0.0083) | 88.42% (0.0079) | 63.15% (`78.8 / 56.5 / 54.2`) | 29.9 / 29.0 / 29.3% | 3,672 inst/s |
| `ModernBERT-base` (DoRA r=8) | ICML 2024, 0.97% | 1.092 | 88.39% (**0.0058**) | 88.42% (0.0055) | 64.28% (`80.5 / 58.0 / 54.4`) | 30.4 / 29.0 / 30.2% | **3,794** inst/s |
| `Ettin-150m` (ICLR 2026) | 149.6M, LLRD 0.95 | 1.233 | 88.20% (0.0069) | 88.56% (0.0049) | **74.29%** (`91.5 / 66.5 / 64.9`) | 35.6 / 30.5 / 28.2% | 3,790 inst/s |
| `DeBERTa-v3-base` (Anchor) | 184.4M, TF32, LLRD | 1.617 | **90.38%** (0.0087) | **90.69%** (0.0122) | **74.87%** (`98.5 / 65.6 / 60.5`) | **43.2 / 33.2 / 34.0%** | 2,320 inst/s |

**Key Phase 1 findings**:
- **Hidden OOD cost of PEFT**: LoRA/DoRA match full fine-tuning on MNLI-m (`88.32–88.39%` vs `88.29%`) but drop **-5.2 to -6.4 pp** on HANS; DoRA recovers `+1.13 pp` HANS over LoRA at `+58%` wall-clock training time.
- **Numerical stability fixes on H100**:
  - Resolved PyTorch 2.11+cu128 `SDPBackend.CUDNN_ATTENTION` backward `NaN` on 4D sliding-window padding masks (ModernBERT/Ettin) via disabling cuDNN SDPA (`enable_cudnn_sdp(False)`) plus non-finite step guards.
  - Resolved `transformers 5.x` default `float16` master-weight loading on `deberta-v3-base` by casting master weights to FP32 and running H100 TF32 (`+38%` throughput over `bf16`, zero NaN).

### Phase 2: Frozen-Base N/C-Preserving Correction & Cross-Backbone Transfer

Trained on `3,791` automated model-blind-verified counterfactual/equivalence pairs (`2,674` flip + `1,117` equiv) plus ID anchors (~4.5 min / ~1.5 GB peak VRAM, `1,540.5 MB` per Stage-B run). Non-inferiority tested via **5,000-rep family-grouped paired bootstrap** (margin `-0.30 pp`).

| Backbone & Head | Trainable Params | MNLI-m (`Δ`, 95% CI, Non-Inf) | MNLI-mm (`Δ`, Non-Inf) | HANS Total (`Δ`, `non-E`) | ANLI R1 / R2 / R3 |
|---|---:|---|---|---|---|
| ModernBERT Base (`A2`) | 0 | 88.29% (ECE 0.0068) | 88.84% | 69.50% (`40.71%`) | 31.5 / 28.4 / 28.3% |
| ModernBERT + `C1` / `C2` (bias / 2-param) | 1 / 2 | 88.31% / 88.31% | 88.85% / 88.84% | 69.43% / 69.52% (`±0.07 pp`) | 31.7 / 28.5 / 28.7% |
| ModernBERT + `C4` (3-logit residual) | 361,603 | 88.29% (ECE 0.0225) | 88.63% | 70.69% (`+1.19 pp`, `45.93%`) | 31.8 / **30.6** / 28.8% |
| ModernBERT + `B4` (`AlignScalarHead` + cal) | 361,089 | 88.26% (`-0.03`, **Pass**) | 88.59% (`-0.25`, Borderline) | 71.16% (`+1.66 pp`, `46.05%`) | 31.6 / 29.2 / 28.4% |
| ModernBERT + `C3_cal` (3 seeds `17/42/2026`) | 359,659 | **88.41±0.05%** (**Pass**) | 88.69±0.05% | **71.89±0.27%** (`+2.39 pp`) | 31.8 / 28.7 / 28.8% |
| ModernBERT + `C3_flip_cal` | 359,659 | **88.37%** (`+0.08`, `[-0.15,+0.31]`, **Pass**) | 88.66% (`-0.18`, Borderline) | **72.83%** (**+3.33 pp**, `49.32%`) | **32.5 / 28.5 / 29.5%** |
| Ettin-150m + `C3_cal` (`X1`) | 359,659 | **88.41%** (**`+0.20`, `[+0.01,+0.40]`**) | **88.72%** (`+0.16`, **Pass**) | **74.95%** (`+0.66 pp`, `50.58%`) | **35.8 / 31.1 / 29.2%** |
| DeBERTa-v3 + `C3_cal` (`X2`) | 359,659 | **90.47%** (`+0.09`, **Pass**) | **90.81%** (`+0.11`, **Pass**) | **75.37%** (`+0.50 pp`, `50.84%`) | **44.1** / 32.8 / 34.1% |
| DeBERTa-v3 + `B3_cal` (`X2`) | 361,089 | **90.40%** (`+0.02`, **Pass**) | **90.65%** (`-0.04`, **Pass**) | **75.66%** (**+0.79 pp**, `51.42%`) | 43.2 / 32.8 / 33.7% |

**Key Phase 2 takeaways**:
- **Ablation attribution**: Global 1–2 param recalibration (`C1/C2`) gives zero HANS gain; **Flip Hinge** (`B0 → B1`) is the primary driver (`+2.73 pp` HANS); removing negation span features (`D5`) drops `-0.91 pp` HANS; `cal-B` binary temperature restores ECE to `0.007–0.010`.
- **Architecture-dependent head choice**: On 22-layer RoPE encoders (`ModernBERT`, `Ettin-150m`), parameter-matched P/H mean-interaction (`C3`) outperforms extra Q/K token alignment (`B3`), independently corroborated by uniform alignment (`D4`). On disentangled relative-attention `DeBERTa-v3-base`, token alignment (`B3_cal`) achieves the project-best HANS (`75.66%`) while passing MNLI-m/mm non-inferiority.

---

## Directory Layout

- `nli/data.py`: Family-disjoint JSONL loader, fast-tokenizer content/negation mask alignment, truncation-safe pair filtering, and `PairUnitCollator`.
- `nli/models.py`: `BiLSTMGatedNLI`, `TransformerNLI`, and `NativeSequenceClassifierNLI` (preserves ModernBERT/Ettin/DeBERTa native heads & exact LoRA/DoRA targeting).
- `nli/conditional_correction.py`: `AlignScalarHead`, `FrozenModernBertCorrection`, strong control heads (`C1–C4`, `kill_control`), exact FP32 losses, and `KLConstraintDual`.
- `train.py`: Stage-A trainer (LLRD, AdamW / Schedule-Free AdamW, LoRA / DoRA, optional KD, AMP, `cal_a` temperature scaling `T0`, non-finite guards).
- `train_correction.py`: Stage-B trainer (effective-batch loss normalization, AMP overflow-safe dual update, frozen-base SHA-256 check, `cal_b` binary `T_E` calibration).
- `eval_suite.py` & `analyze_errors.py`: 8-benchmark evaluator, `oracle_mask` upper bounds, ECE/soft-ECE/human-KL/Brier, and 5,000-rep family-grouped paired bootstrap.
- `scripts/prepare_data.py`: Standardized dataset preparation & family-disjoint split with `manifest.json`.
- `scripts/generate_cf_vllm.py`: Offline `Qwen2.5-7B-Instruct` vLLM counterfactual/equivalence generator with blind verification and 300-pair audit export.
- `scripts/run_server_plan.sh`: End-to-end GPU runner for Phase 1 & Phase 2 subcommands.
- `verifier.py`: Lightweight claim-vs-evidence verification wrapper (`supported` / `contradicted` / `unsupported` + `faithfulness_score`).
- `tests/test_correction_suite.py` & `tests/test_pipeline.py`: Offline CPU verification suites.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1) Offline CPU verification (math invariants, losses, collator, end-to-end toy run)
python tests/test_correction_suite.py
python tests/test_pipeline.py

# 2) Prepare family-disjoint MNLI + zero-exposure OOD benchmarks
python scripts/prepare_data.py --out-dir ./workspace/data

# 3) Run Phase 1 & Phase 2 on a Linux CUDA GPU
CUDA_VISIBLE_DEVICES=0 BERT_ROOT=./workspace bash scripts/run_server_plan.sh phase1_modernbert
CUDA_VISIBLE_DEVICES=0 BERT_ROOT=./workspace bash scripts/run_server_plan.sh phase1_deberta
CUDA_VISIBLE_DEVICES=0 BERT_ROOT=./workspace bash scripts/run_server_plan.sh stage_b_full
```

## Using the Trained Model as an Evidence Verifier

```python
from verifier import NLIVerifier

verifier = NLIVerifier.from_run_dir("outputs/deberta_v3_base")
res = verifier.verify_claim_against_evidences(
    evidences=["Chunk 1 text...", "Chunk 2 text..."],
    claim="Generated claim sentence...",
)
# res["verdict"] -> "supported" | "contradicted" | "unsupported"
# res["faithfulness_score"] -> max_entailment - max_contradiction in [-1, 1]
```

---

## Pretrained Checkpoints, Training Logs & Verified Artifacts

- **In this repository (`runs/`)**:
  - Full sanitized training logs (`train*.log`, `epoch_progress.json`, `metrics.json`) for Phase 1 & Phase 2.
  - All 97 evaluation, calibration, and 5,000-rep paired bootstrap JSONs (`runs/stage_b/bootstrap_report.json`).
  - Automated model-blind-verified counterfactual datasets (`runs/stage_b/cf_data/cf_full_train.jsonl`, 3,791 pairs + 294-pair audit CSV) and LoRA/DoRA adapters (`adapter_model.safetensors`).
  - All 21 Stage-B correction head checkpoints (`best_correction_head.pt`, ~1.4 MB each).
- **All 8 Full Fine-Tuned & Baseline Checkpoints ([GitHub Release `v1.0-weights`](https://github.com/taoduo0428/nli-counterfactual-correction/releases/tag/v1.0-weights))**:
  - Modern backbones: `deberta_v3_base_s17_best_hf_model.zip` (712 MB), `ettin_150m_s17_best_hf_model.zip` (574 MB), `modernbert_a2_s17_best_hf_model.zip` (574 MB), `modernbert_sf_s17_best_hf_model.zip` (574 MB)
  - Historical baselines: `o1_bilstm_s17_best_model.zip` (215 MB), `o2_bert_cls_s17_best_model.zip` (418 MB), `o3_bert_mean_s17_best_model.zip` (418 MB), `o4_bert_lora_s17_best_model.zip` (419 MB)
  - `SHA256SUMS.txt`

> **Upstream Licenses**: Code in this repository is MIT-licensed. Derived counterfactual pairs in `runs/stage_b/cf_data/` originate from MNLI (mixed upstream licenses: CC-BY-3.0, CC-BY-SA-3.0, MIT) and `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0); fine-tuned base weights inherit their respective base-model licenses (`ModernBERT`: Apache-2.0, `Ettin-150m`: MIT, `DeBERTa-v3`: MIT).
