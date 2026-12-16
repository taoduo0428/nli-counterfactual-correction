"""Unified CLI trainer for NLI experiments (BiLSTM+GatedAttention, BERT CLS/MeanPool, BERT+LoRA)."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
import logging
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    plt = None
    HAS_MPL = False

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from analyze_errors import fit_global_temperature, nli_metrics, oracle_diagnostics, softmax
from nli.data import (
    LABEL_NAMES,
    BiLSTMNLIDataset,
    TransformerNLIDataset,
    collate_bilstm,
    collate_transformer,
    load_nli_splits,
    load_prepared_mnli,
)
from nli.models import BiLSTMGatedNLI, NativeSequenceClassifierNLI, TransformerNLI, extract_sbert_embeddings
from nli.optim import ScheduleFreeAdamW

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("nli.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_dtype(amp_arg: str, device: torch.device) -> Tuple[bool, Optional[torch.dtype]]:
    if device.type != "cuda" or amp_arg == "none":
        return False, None
    if amp_arg == "bf16":
        return True, torch.bfloat16
    if amp_arg == "fp16":
        return True, torch.float16
    # auto: prefer bf16 on Ampere+ GPUs (no GradScaler needed), else fp16
    return True, (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)


_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|layer|h|blocks)\.(\d+)(?:\.|$)")
_HEAD_TOKENS = ("classifier", ".head.", "model.head.", "pooler")
_EMB_TOKENS = ("embeddings", "tok_embeddings", "word_embeddings")


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2 or name.endswith(".bias"):
        return True
    low = name.lower()
    return any(tok in low for tok in ("layernorm", "layer_norm", "rmsnorm", "rms_norm", ".norm."))


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    head_lr: Optional[float] = None,
    llrd: float = 1.0,
    optimizer_type: str = "adamw",
    warmup_steps: int = 0,
) -> torch.optim.Optimizer:
    """Grouped AdamW or Schedule-Free AdamW with optional head LR and LLRD."""
    if head_lr is None and abs(llrd - 1.0) < 1e-9:
        decay = [p for n, p in model.named_parameters() if p.requires_grad and not _is_no_decay(n, p)]
        no_decay = [p for n, p in model.named_parameters() if p.requires_grad and _is_no_decay(n, p)]
        grouped = [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ]
    else:
        eff_head_lr = float(head_lr) if head_lr is not None else float(lr)
        layer_indices = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            m = _LAYER_RE.search(name)
            if m:
                layer_indices.append(int(m.group(1)))
        num_layers = (max(layer_indices) + 1) if layer_indices else 0

        buckets: Dict[Tuple[float, float], List[torch.Tensor]] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            wd = 0.0 if _is_no_decay(name, p) else weight_decay
            if any(tok in name for tok in _HEAD_TOKENS) or name.startswith("head.") or name.startswith("classifier."):
                p_lr = eff_head_lr
            elif num_layers > 0 and any(tok in name for tok in _EMB_TOKENS):
                p_lr = float(lr) * (llrd ** num_layers)
            else:
                m = _LAYER_RE.search(name)
                if m and num_layers > 0:
                    layer_idx = int(m.group(1))
                    p_lr = float(lr) * (llrd ** (num_layers - 1 - layer_idx))
                else:
                    p_lr = float(lr)
            buckets.setdefault((p_lr, wd), []).append(p)
        grouped = [{"params": ps, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), ps in buckets.items()]

    if optimizer_type == "schedule_free":
        return ScheduleFreeAdamW(grouped, lr=lr, betas=(0.9, 0.999), eps=1e-8, warmup_steps=warmup_steps)
    return torch.optim.AdamW(grouped, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[List[float]] = []
    all_logits: List[List[float]] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            labels_np = batch["labels"].numpy()
            batch_dev = {k: v.to(device) for k, v in batch.items() if k != "teacher_logits"}
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss, logits = model(**batch_dev)
            total_loss += loss.item()
            logits_f = logits.float().cpu().numpy()
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels_np.tolist())
            all_probs.extend(np.round(probs, 6).tolist())
            all_logits.extend(np.round(logits_f, 6).tolist())

    report = classification_report(
        all_labels, all_preds, labels=[0, 1, 2], target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )
    cal = nli_metrics(np.asarray(all_probs, dtype=np.float64), all_labels) if all_labels else {}
    return {
        "loss": round(total_loss / max(1, len(loader)), 5),
        "accuracy": round(float(accuracy_score(all_labels, all_preds)), 5),
        "macro_f1": round(float(f1_score(all_labels, all_preds, average="macro", zero_division=0)), 5),
        "ece15": round(float(cal.get("ece15", 0.0)), 5),
        "nll": round(float(cal.get("nll", 0.0)), 5),
        "brier": round(float(cal.get("brier", 0.0)), 5),
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in LABEL_NAMES
        },
        "confusion_matrix": confusion_matrix(all_labels, all_preds, labels=[0, 1, 2]).tolist(),
        "_preds": all_preds,
        "_labels": all_labels,
        "_probs": all_probs,
        "_logits": all_logits,
    }


def save_predictions(path: str, raw_split: Tuple[List[str], List[str], List[int]], eval_out: Dict[str, object]) -> None:
    premises, hypotheses, _ = raw_split
    preds = eval_out["_preds"]
    labels = eval_out["_labels"]
    probs = eval_out["_probs"]
    logits = eval_out.get("_logits") or [None] * len(preds)
    with open(path, "w", encoding="utf-8") as f:
        for p, h, y, pred, prob, lg in zip(premises, hypotheses, labels, preds, probs, logits):
            row = {
                "premise": p,
                "hypothesis": h,
                "label": int(y),
                "pred": int(pred),
                "probs": prob,
            }
            if lg is not None:
                row["logits"] = lg
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def plot_curves(train_losses: List[float], val_history: Dict[str, List[float]], out_path: str) -> None:
    if not train_losses or not HAS_MPL:
        return
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Batch Avg Loss")
    plt.title("Training Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.subplot(1, 2, 2)
    for name, accs in val_history.items():
        plt.plot(range(1, len(accs) + 1), accs, marker="o", label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _atomic_torch_save(obj: object, path: str) -> None:
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _atomic_json_save(obj: object, path: str) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def train_and_evaluate(
    model: torch.nn.Module,
    train_loader: DataLoader,
    eval_loaders: Dict[str, DataLoader],
    raw_eval_splits: Dict[str, Tuple[List[str], List[str], List[int]]],
    primary_val: str,
    device: torch.device,
    output_dir: str,
    epochs: int = 3,
    stop_after_epoch: Optional[int] = None,
    lr: float = 3e-5,
    head_lr: Optional[float] = None,
    llrd: float = 1.0,
    optimizer_type: str = "adamw",
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    grad_accum: int = 1,
    eval_steps: int = 0,
    amp_mode: str = "auto",
    resume: bool = False,
    save_only_best: bool = False,
    kd_alpha: float = 0.0,
    kd_temp: float = 2.0,
    tokenizer=None,
    run_config: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    os.makedirs(output_dir, exist_ok=True)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            # Avoid PyTorch 2.11+cu128 cuDNN SDPA backward NaN on H100 with 4D sliding-window padding masks (ModernBERT/Ettin).
            torch.backends.cuda.enable_cudnn_sdp(False)
    model = model.to(device)

    use_amp, amp_dtype = resolve_amp_dtype(amp_mode, device)
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    updates_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = updates_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    optimizer = build_optimizer(
        model,
        lr=lr,
        weight_decay=weight_decay,
        head_lr=head_lr,
        llrd=llrd,
        optimizer_type=optimizer_type,
        warmup_steps=warmup_steps,
    )
    scheduler = (
        None
        if optimizer_type == "schedule_free"
        else get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    )

    ckpt_path = os.path.join(output_dir, "checkpoint.pt")
    best_path = os.path.join(output_dir, "best_model.pt")

    start_epoch = 0
    best_primary_acc = -1.0
    train_losses: List[float] = []
    val_acc_history: Dict[str, List[float]] = {k: [] for k in eval_loaders}

    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict):
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "numpy" in rng_state:
                np.random.set_state(rng_state["numpy"])
            if "torch_cpu" in rng_state and rng_state["torch_cpu"] is not None:
                torch.set_rng_state(rng_state["torch_cpu"].detach().cpu().to(torch.uint8))
            if device.type == "cuda" and rng_state.get("torch_cuda") is not None:
                try:
                    torch.cuda.set_rng_state(rng_state["torch_cuda"].detach().cpu().to(torch.uint8), device=device)
                except Exception:
                    pass
        start_epoch = int(ckpt["epoch"]) + 1
        best_primary_acc = float(ckpt.get("best_primary_acc", -1.0))
        train_losses = list(ckpt.get("train_losses", []))
        val_acc_history = ckpt.get("val_acc_history", val_acc_history)
        logger.info("Resumed from %s at epoch %d (best %s acc=%.4f)", ckpt_path, start_epoch + 1, primary_val, best_primary_acc)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Device=%s | AMP=%s (%s) | Trainable params=%d / %d (%.2f%%)",
        device,
        use_amp,
        amp_dtype,
        trainable_params,
        total_params,
        100.0 * trainable_params / max(1, total_params),
    )

    t0 = time.time()
    num_batches = len(train_loader)
    global_updates = start_epoch * updates_per_epoch
    monitor_splits = [primary_val] if primary_val in eval_loaders else list(eval_loaders.keys())

    progress_path = os.path.join(output_dir, "epoch_progress.json")
    latest_eval_clean: Dict[str, object] = {}

    def _evaluate_and_checkpoint(tag: str, record_epoch_history: bool, current_epoch: int) -> None:
        nonlocal best_primary_acc, latest_eval_clean
        if hasattr(optimizer, "eval"):
            optimizer.eval()
        eval_map = {}
        for split_name in monitor_splits:
            res = evaluate_split(model, eval_loaders[split_name], device, use_amp, amp_dtype)
            eval_map[split_name] = res
            if record_epoch_history:
                val_acc_history[split_name].append(res["accuracy"])
            logger.info(
                "%s | %s acc=%.4f macro_f1=%.4f nll=%.4f",
                tag,
                split_name,
                res["accuracy"],
                res["macro_f1"],
                res["nll"],
            )
        latest_eval_clean = {
            k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")} for k, v in eval_map.items()
        }
        primary_acc = eval_map[primary_val]["accuracy"]
        if primary_acc > best_primary_acc:
            best_primary_acc = primary_acc
            _atomic_torch_save(model.state_dict(), best_path)
            if isinstance(model, NativeSequenceClassifierNLI) and hasattr(model.model, "save_pretrained"):
                hf_dir = os.path.join(output_dir, "best_hf_model")
                model.model.save_pretrained(hf_dir)
                if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
                    tokenizer.save_pretrained(hf_dir)

        _atomic_json_save(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "tag": tag,
                "completed_epochs": (current_epoch + 1) if record_epoch_history else current_epoch,
                "total_epochs": epochs,
                "global_updates": global_updates,
                "primary_val_split": primary_val,
                "best_primary_val_accuracy": best_primary_acc,
                "train_loss_history": train_losses,
                "val_accuracy_history": val_acc_history,
                "latest_eval": latest_eval_clean,
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
                if device.type == "cuda"
                else 0.0,
                "elapsed_sec_this_session": round(time.time() - t0, 2),
                "has_best_model": os.path.exists(best_path),
                "has_resume_checkpoint": os.path.exists(ckpt_path),
            },
            progress_path,
        )

    end_epoch_target = min(epochs, stop_after_epoch) if stop_after_epoch is not None else epochs

    for epoch in range(start_epoch, end_epoch_target):
        model.train()
        if hasattr(optimizer, "train"):
            optimizer.train()
        optimizer.zero_grad()
        epoch_loss = 0.0
        finite_batches = 0
        consecutive_nonfinite = 0
        window_nonfinite = False
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)

        for step, batch in enumerate(pbar):
            teacher_logits = batch.get("teacher_logits")
            batch_dev = {k: v.to(device) for k, v in batch.items() if k != "teacher_logits"}
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                ce_loss, logits = model(**batch_dev)
                if teacher_logits is not None and kd_alpha > 0.0:
                    t_lg = teacher_logits.to(device).float()
                    s_lg = logits.float()
                    q_t = F.softmax(t_lg / kd_temp, dim=-1)
                    log_p_s = F.log_softmax(s_lg / kd_temp, dim=-1)
                    log_q_t = F.log_softmax(t_lg / kd_temp, dim=-1)
                    kl = (q_t * (log_q_t - log_p_s)).sum(dim=-1).mean()
                    raw_loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * (kd_temp ** 2) * kl
                else:
                    raw_loss = ce_loss

            if not torch.isfinite(raw_loss):
                window_nonfinite = True
                consecutive_nonfinite += 1
                logger.warning("Non-finite loss at epoch=%d step=%d; skipping update window.", epoch + 1, step)
                if consecutive_nonfinite > 5:
                    raise RuntimeError(f"Aborting: >5 consecutive non-finite steps (epoch={epoch + 1}, step={step}).")
            else:
                loss = raw_loss / grad_accum if grad_accum > 1 else raw_loss
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                epoch_loss += raw_loss.item()
                finite_batches += 1

            if (step + 1) % grad_accum == 0 or (step + 1) == num_batches:
                applied = False
                if not window_nonfinite:
                    if scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        applied = scaler.get_scale() >= before
                    else:
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        if torch.isfinite(grad_norm):
                            optimizer.step()
                            applied = True
                        else:
                            consecutive_nonfinite += 1
                            logger.warning(
                                "Non-finite grad_norm=%s at epoch=%d step=%d; skipping optimizer.step().",
                                float(grad_norm),
                                epoch + 1,
                                step,
                            )
                            if consecutive_nonfinite > 5:
                                raise RuntimeError(
                                    f"Aborting: >5 consecutive non-finite gradient updates (epoch={epoch + 1}, step={step})."
                                )
                window_nonfinite = False
                if applied:
                    consecutive_nonfinite = 0
                    global_updates += 1
                    if scheduler is not None:
                        scheduler.step()
                optimizer.zero_grad()

                if (
                    applied
                    and eval_steps > 0
                    and global_updates % eval_steps == 0
                    and (step + 1) < num_batches
                ):
                    _evaluate_and_checkpoint(
                        f"Epoch {epoch + 1}/{epochs} step_update={global_updates}",
                        record_epoch_history=False,
                        current_epoch=epoch,
                    )
                    if hasattr(optimizer, "train"):
                        optimizer.train()
                    model.train()

            pbar.set_postfix(loss=f"{raw_loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        avg_loss = epoch_loss / max(1, finite_batches)
        train_losses.append(round(avg_loss, 5))
        _evaluate_and_checkpoint(
            f"Epoch {epoch + 1}/{epochs} train_loss={avg_loss:.4f}",
            record_epoch_history=True,
            current_epoch=epoch,
        )

        if not save_only_best:
            rng_bundle = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state_dict": scaler.state_dict() if scaler else None,
                    "rng_state": rng_bundle,
                    "best_primary_acc": best_primary_acc,
                    "train_losses": train_losses,
                    "val_acc_history": val_acc_history,
                },
                ckpt_path,
            )
            _atomic_json_save(
                {
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "tag": f"Epoch {epoch + 1}/{epochs} checkpoint_saved",
                    "completed_epochs": epoch + 1,
                    "total_epochs": epochs,
                    "global_updates": global_updates,
                    "primary_val_split": primary_val,
                    "best_primary_val_accuracy": best_primary_acc,
                    "train_loss_history": train_losses,
                    "val_accuracy_history": val_acc_history,
                    "latest_eval": latest_eval_clean,
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
                    if device.type == "cuda"
                    else 0.0,
                    "elapsed_sec_this_session": round(time.time() - t0, 2),
                    "has_best_model": os.path.exists(best_path),
                    "has_resume_checkpoint": os.path.exists(ckpt_path),
                },
                progress_path,
            )

    duration_sec = round(time.time() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    # If paused early via --stop-after-epoch (before final epoch), return partial summary without finalizing.
    if end_epoch_target < epochs:
        logger.info(
            "Paused cleanly after epoch %d/%d (checkpoint=%s). Resume with --resume to continue.",
            end_epoch_target,
            epochs,
            ckpt_path,
        )
        return {
            "status": "paused_for_sync",
            "completed_epochs": end_epoch_target,
            "total_epochs": epochs,
            "best_primary_val_accuracy": best_primary_acc,
            "train_loss_history": train_losses,
            "val_accuracy_history": val_acc_history,
            "peak_vram_mb": peak_vram_mb,
            "duration_sec": duration_sec,
        }

    # Reload best weights for final split metrics, calibration, & prediction export
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    if isinstance(model, NativeSequenceClassifierNLI) and hasattr(model.model, "save_pretrained"):
        hf_dir = os.path.join(output_dir, "best_hf_model")
        model.model.save_pretrained(hf_dir)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(hf_dir)

    final_eval = {}
    raw_final_outputs: Dict[str, Dict[str, object]] = {}
    for split_name, loader in eval_loaders.items():
        res = evaluate_split(model, loader, device, use_amp, amp_dtype)
        raw_final_outputs[split_name] = res
        save_predictions(os.path.join(output_dir, f"predictions_{split_name}.jsonl"), raw_eval_splits[split_name], res)
        final_eval[split_name] = {k: v for k, v in res.items() if not k.startswith("_")}

    calibration_info: Optional[Dict[str, object]] = None
    if "cal_a" in raw_final_outputs and raw_final_outputs["cal_a"].get("_logits"):
        cal_logits = np.asarray(raw_final_outputs["cal_a"]["_logits"], dtype=np.float64)
        cal_labels = np.asarray(raw_final_outputs["cal_a"]["_labels"], dtype=np.int64)
        t0_val = fit_global_temperature(cal_logits, cal_labels)
        calibration_info = {
            "T0": round(float(t0_val), 6),
            "cal_split": "cal_a",
            "before": nli_metrics(softmax(cal_logits), cal_labels),
            "after": nli_metrics(softmax(cal_logits / t0_val), cal_labels),
            "calibrated_splits": {},
        }
        for sp_name, sp_res in raw_final_outputs.items():
            if sp_res.get("_logits"):
                lg = np.asarray(sp_res["_logits"], dtype=np.float64)
                lb = np.asarray(sp_res["_labels"], dtype=np.int64)
                calibration_info["calibrated_splits"][sp_name] = {
                    "metrics_calibrated": nli_metrics(softmax(lg / t0_val), lb),
                    "oracle_upper_bound": oracle_diagnostics(lg / t0_val, lb, rmax=4.0),
                }
        with open(os.path.join(output_dir, "calibration.json"), "w", encoding="utf-8") as f:
            json.dump(calibration_info, f, indent=2, ensure_ascii=False)

    plot_curves(train_losses, val_acc_history, os.path.join(output_dir, "training_curves.png"))

    summary = {
        "config": run_config or {},
        "device": str(device),
        "amp_dtype": str(amp_dtype) if use_amp else "none",
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "training_duration_sec": duration_sec,
        "peak_vram_mb": peak_vram_mb,
        "primary_val_split": primary_val,
        "best_primary_val_accuracy": best_primary_acc,
        "train_loss_history": train_losses,
        "val_accuracy_history": val_acc_history,
        "final_eval": final_eval,
        "calibration": calibration_info,
    }
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Saved metrics to %s", os.path.join(output_dir, "metrics.json"))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate NLI models (BiLSTM+GatedAttn / BERT / LoRA).")
    p.add_argument("--arch", choices=["transformer", "bilstm"], default="transformer")
    p.add_argument("--model-name", type=str, default=None, help="HF model name or local path")
    p.add_argument(
        "--head-mode",
        choices=["custom", "native"],
        default="custom",
        help="'native' uses AutoModelForSequenceClassification (required for ModernBERT native head); 'custom' uses TransformerNLI",
    )
    p.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--use-dora", action="store_true", help="ICML 2024 Weight-Decomposed Low-Rank Adaptation (PEFT DoRA)")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--optimizer", choices=["adamw", "schedule_free"], default="adamw")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--hidden-size", type=int, default=512, help="BiLSTM hidden size per direction")
    p.add_argument("--num-layers", type=int, default=3, help="BiLSTM stacked layers")
    p.add_argument("--freeze-embeddings", action="store_true")

    p.add_argument("--dataset", choices=["multi_nli", "snli"], default="multi_nli")
    p.add_argument("--prepared-data-dir", type=str, default=None, help="Load fixed splits from scripts/prepare_data.py")
    p.add_argument("--local-data-dir", type=str, default=None, help="Load .jsonl/.txt files from local folder")
    p.add_argument("--val-from-train-ratio", type=float, default=0.0, help="Split internal val from train (e.g. 0.05)")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)

    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Optional 1-based epoch cap for this invocation while keeping full --epochs LR schedule (use with --resume)",
    )
    p.add_argument("--eval-steps", type=int, default=0, help="Optional mid-epoch validation interval in optimizer updates")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--head-lr", type=float, default=None, help="Separate LR for classification head (e.g. 1e-4)")
    p.add_argument("--llrd", type=float, default=1.0, help="Layer-wise learning rate decay factor (e.g. 0.95)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--teacher-logits", type=str, default=None, help="Optional .npy [N_train, 3] teacher logits for KD")
    p.add_argument("--kd-alpha", type=float, default=0.1)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--output-dir", type=str, default="outputs/run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-only-best", action="store_true", help="Skip saving full optimizer checkpoint.pt to save disk")
    return p.parse_args()


class _WithTeacherLogits(torch.utils.data.Dataset):
    def __init__(self, base_ds, teacher_logits: np.ndarray):
        if len(base_ds) != len(teacher_logits):
            raise ValueError(f"teacher_logits length {len(teacher_logits)} != train dataset length {len(base_ds)}")
        self.base_ds = base_ds
        self.teacher_logits = teacher_logits

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = dict(self.base_ds[idx])
        item["teacher_logits"] = self.teacher_logits[idx].tolist()
        return item


def _collate_with_teacher(batch: List[Dict[str, object]], base_collate) -> Dict[str, torch.Tensor]:
    has_teacher = "teacher_logits" in batch[0]
    t_logits = [x.pop("teacher_logits") for x in batch] if has_teacher else None
    out = base_collate(batch)
    if t_logits is not None:
        out["teacher_logits"] = torch.tensor(t_logits, dtype=torch.float32)
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = args.num_workers if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"

    if args.model_name is None:
        args.model_name = (
            "bert-base-uncased" if args.arch == "transformer" else "sentence-transformers/static-retrieval-mrl-en-v1"
        )
    if args.lr is None:
        if args.arch == "bilstm":
            args.lr = 1e-4
        else:
            args.lr = 2e-4 if (args.use_lora or args.use_dora) else 2e-5
    if args.dropout is None:
        args.dropout = 0.3 if args.arch == "bilstm" else 0.1

    if args.prepared_data_dir:
        splits = load_prepared_mnli(
            args.prepared_data_dir,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
        )
    else:
        splits = load_nli_splits(
            dataset=args.dataset,
            local_data_dir=args.local_data_dir,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            val_from_train_ratio=args.val_from_train_ratio,
            seed=args.seed,
        )
    if "train" not in splits or len(splits["train"][2]) == 0:
        raise RuntimeError(
            "No training split loaded. Pass --prepared-data-dir, --local-data-dir, or omit both to load from HF Hub."
        )

    eval_split_names = [k for k in splits if k != "train" and len(splits[k][2]) > 0]
    if not eval_split_names:
        raise RuntimeError("No validation split loaded. Check dataset or pass --val-from-train-ratio.")
    if "val_select" in eval_split_names:
        primary_val = "val_select"
    elif "val_internal" in eval_split_names:
        primary_val = "val_internal"
    else:
        primary_val = eval_split_names[0]

    tokenizer = None
    if args.arch == "transformer":
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        train_ds = TransformerNLIDataset(*splits["train"], tokenizer=tokenizer, max_length=args.max_length)
        pad_mult = 8 if device.type == "cuda" else None
        base_collate = partial(collate_transformer, pad_token_id=pad_id, pad_to_multiple_of=pad_mult)
        if args.teacher_logits:
            t_arr = np.load(args.teacher_logits)
            train_ds = _WithTeacherLogits(train_ds, t_arr)
            train_collate = partial(_collate_with_teacher, base_collate=base_collate)
        else:
            train_collate = base_collate

        eval_loaders = {
            k: DataLoader(
                TransformerNLIDataset(*splits[k], tokenizer=tokenizer, max_length=args.max_length),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=base_collate,
            )
            for k in eval_split_names
        }
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=train_collate,
        )
        if args.head_mode == "native":
            model = NativeSequenceClassifierNLI(
                model_name=args.model_name,
                dropout_rate=args.dropout,
                use_lora=args.use_lora,
                use_dora=args.use_dora,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                attn_implementation=args.attn_implementation,
                gradient_checkpointing=args.gradient_checkpointing,
            )
        else:
            model = TransformerNLI(
                model_name=args.model_name,
                dropout_rate=args.dropout,
                pooling=args.pooling,
                use_lora=args.use_lora,
                use_dora=args.use_dora,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
            )
    else:
        weights, tokenizer, pad_id = extract_sbert_embeddings(args.model_name)
        train_ds = BiLSTMNLIDataset(*splits["train"], tokenizer=tokenizer, pad_idx=pad_id, max_length=args.max_length)
        eval_loaders = {
            k: DataLoader(
                BiLSTMNLIDataset(*splits[k], tokenizer=tokenizer, pad_idx=pad_id, max_length=args.max_length),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=partial(collate_bilstm, pad_idx=pad_id),
            )
            for k in eval_split_names
        }
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=partial(collate_bilstm, pad_idx=pad_id),
        )
        model = BiLSTMGatedNLI(
            vocab_size=weights.shape[0],
            embedding_dim=weights.shape[1],
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            pad_idx=pad_id,
            dropout_rate=args.dropout,
            embedding_weights=weights,
            freeze_embeddings=args.freeze_embeddings,
        )

    train_and_evaluate(
        model=model,
        train_loader=train_loader,
        eval_loaders=eval_loaders,
        raw_eval_splits={k: splits[k] for k in eval_split_names},
        primary_val=primary_val,
        device=device,
        output_dir=args.output_dir,
        epochs=args.epochs,
        stop_after_epoch=args.stop_after_epoch,
        lr=args.lr,
        head_lr=args.head_lr,
        llrd=args.llrd,
        optimizer_type=args.optimizer,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_accum=args.grad_accum,
        eval_steps=args.eval_steps,
        amp_mode=args.amp,
        resume=args.resume,
        save_only_best=args.save_only_best,
        kd_alpha=args.kd_alpha if args.teacher_logits else 0.0,
        kd_temp=args.kd_temp,
        tokenizer=tokenizer if args.arch == "transformer" else None,
        run_config=vars(args),
    )


if __name__ == "__main__":
    main()
