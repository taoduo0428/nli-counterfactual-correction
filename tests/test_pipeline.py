"""End-to-end offline sanity tests for the unified NLI training & error-analysis pipeline."""

from functools import partial
import json
import os
import pickle
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertConfig, BertModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from analyze_errors import analyze_predictions_file
from nli.data import (
    BiLSTMNLIDataset,
    TransformerNLIDataset,
    collate_bilstm,
    collate_transformer,
    load_nli_splits,
)
from nli.models import BiLSTMGatedNLI, TransformerNLI
from train import set_seed, train_and_evaluate
from verifier import NLIVerifier


def test_local_data_loading():
    mnli_dir = os.path.join(ROOT, "legacy", "独立机器外的", "multinli_1.0")
    splits = load_nli_splits(dataset="multi_nli", local_data_dir=mnli_dir, max_val_samples=50)
    assert len(splits["val_matched"][2]) == 50
    assert len(splits["val_mismatched"][2]) == 50

    snli_dir = os.path.join(ROOT, "legacy", "深度学习", "snli_1.0")
    snli = load_nli_splits(dataset="snli", local_data_dir=snli_dir, max_val_samples=40)
    assert len(snli["val"][2]) == 40
    assert len(snli["test"][2]) == 40


def test_transformer_train_resume_and_error_analysis():
    set_seed(42)
    tok_dir = os.path.join(ROOT, "legacy", "独立机器外的", "bert-base-uncased")
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    pad_id = tokenizer.pad_token_id or 0

    mnli_dir = os.path.join(ROOT, "legacy", "独立机器外的", "multinli_1.0")
    splits = load_nli_splits(dataset="multi_nli", local_data_dir=mnli_dir, max_val_samples=24)
    train_raw = tuple(x[:14] for x in splits["val_matched"])
    val_m_raw = tuple(x[14:24] for x in splits["val_matched"])
    val_mm_raw = tuple(x[:10] for x in splits["val_mismatched"])

    train_ds = TransformerNLIDataset(*train_raw, tokenizer=tokenizer, max_length=48)
    val_m_ds = TransformerNLIDataset(*val_m_raw, tokenizer=tokenizer, max_length=48)
    val_mm_ds = TransformerNLIDataset(*val_mm_raw, tokenizer=tokenizer, max_length=48)

    # 14 samples / batch 4 = 4 batches; grad_accum=3 exercises trailing-batch flush
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=False, collate_fn=lambda b: collate_transformer(b, pad_id))
    eval_loaders = {
        "val_matched": DataLoader(val_m_ds, batch_size=4, shuffle=False, collate_fn=lambda b: collate_transformer(b, pad_id)),
        "val_mismatched": DataLoader(val_mm_ds, batch_size=4, shuffle=False, collate_fn=lambda b: collate_transformer(b, pad_id)),
    }
    raw_eval = {"val_matched": val_m_raw, "val_mismatched": val_mm_raw}

    for pooling in ("cls", "mean"):
        cfg = BertConfig(vocab_size=tokenizer.vocab_size, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
        model = TransformerNLI(backbone=BertModel(cfg), pooling=pooling, dropout_rate=0.1)

        with tempfile.TemporaryDirectory() as tmp:
            summary = train_and_evaluate(
                model=model,
                train_loader=train_loader,
                eval_loaders=eval_loaders,
                raw_eval_splits=raw_eval,
                primary_val="val_matched",
                device=torch.device("cpu"),
                output_dir=tmp,
                epochs=1,
                lr=1e-3,
                warmup_ratio=0.1,
                grad_accum=3,
                amp_mode="none",
                run_config={"pooling": pooling},
            )
            assert summary["train_loss_history"][0] > 0.3
            assert os.path.exists(os.path.join(tmp, "best_model.pt"))
            assert os.path.exists(os.path.join(tmp, "metrics.json"))
            assert os.path.exists(os.path.join(tmp, "training_curves.png"))

            # Verify resume works cleanly for epoch 2
            resumed = train_and_evaluate(
                model=model,
                train_loader=train_loader,
                eval_loaders=eval_loaders,
                raw_eval_splits=raw_eval,
                primary_val="val_matched",
                device=torch.device("cpu"),
                output_dir=tmp,
                epochs=2,
                lr=1e-3,
                warmup_ratio=0.1,
                grad_accum=3,
                amp_mode="none",
                resume=True,
            )
            assert len(resumed["train_loss_history"]) == 2

            # Verify diagnostic error analysis on real exported predictions
            pred_fp = os.path.join(tmp, "predictions_val_matched.jsonl")
            err = analyze_predictions_file(pred_fp)
            assert err["num_samples"] == 10
            assert "negation" in err["slices"] and "high_lexical_overlap" in err["slices"]
            assert os.path.exists(err["artifacts"]["confusion_matrix_png"])
            assert os.path.exists(err["artifacts"]["hard_errors_jsonl"])

            # Verify NLIVerifier loads directly from run_dir and scores claims against evidence chunks
            verifier = NLIVerifier.from_run_dir(
                tmp,
                device=torch.device("cpu"),
                backbone_override=BertModel(cfg),
                tokenizer_override=tokenizer,
            )
            pair_out = verifier.score_pairs(
                ["A dog is running in the yard.", "It is raining outside."],
                ["An animal is outdoors.", "The weather is completely dry."],
                batch_size=2,
            )
            assert len(pair_out) == 2
            assert all(-1.0 <= x["faithfulness_score"] <= 1.0 for x in pair_out)
            claim_out = verifier.verify_claim_against_evidences(
                evidences=["Chunk 1: The experiment ran on 111 questions.", "Chunk 2: Zero false positives occurred."],
                claim="No false positives were reported.",
            )
            assert claim_out["verdict"] in ("supported", "contradicted", "unsupported")
            assert len(claim_out["chunk_scores"]) == 2
            empty_out = verifier.verify_claim_against_evidences([], "Any claim")
            assert empty_out["verdict"] == "unsupported"


def test_collate_functions_are_picklable():
    assert pickle.dumps(partial(collate_transformer, pad_token_id=0))
    assert pickle.dumps(partial(collate_bilstm, pad_idx=0))


def test_bilstm_masked_attention_and_training():
    set_seed(42)

    class _SimpleTok:
        def encode(self, text):
            return [((hash(w) % 45) + 2) for w in text.lower().split()] or [0]

    tok = _SimpleTok()
    raw = (
        ["a dog runs in the park", "", "cats sleep on the sofa", "not a single bird flew"],
        ["an animal is outside", "empty premise test", "felines are resting", "many birds flew"],
        [0, 1, 0, 2],
    )
    ds = BiLSTMNLIDataset(*raw, tokenizer=tok, pad_idx=0, max_length=16)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=lambda b: collate_bilstm(b, pad_idx=0))

    emb = np.random.randn(50, 16).astype(np.float32)
    model = BiLSTMGatedNLI(vocab_size=50, embedding_dim=16, hidden_size=8, num_layers=2, pad_idx=0, embedding_weights=emb)

    with tempfile.TemporaryDirectory() as tmp:
        summary = train_and_evaluate(
            model=model,
            train_loader=loader,
            eval_loaders={"val_matched": loader},
            raw_eval_splits={"val_matched": raw},
            primary_val="val_matched",
            device=torch.device("cpu"),
            output_dir=tmp,
            epochs=1,
            lr=1e-3,
            amp_mode="none",
        )
        assert not np.isnan(summary["train_loss_history"][0])
        assert os.path.exists(os.path.join(tmp, "predictions_val_matched.jsonl"))


def test_server_script_lf_line_endings():
    sh_path = os.path.join(ROOT, "scripts", "run_all_server.sh")
    with open(sh_path, "rb") as f:
        raw = f.read()
    assert b"\r\n" not in raw, "run_all_server.sh contains CRLF; must be LF for Linux servers"


if __name__ == "__main__":
    test_local_data_loading()
    test_collate_functions_are_picklable()
    test_transformer_train_resume_and_error_analysis()
    test_bilstm_masked_attention_and_training()
    test_server_script_lf_line_endings()
    print("ALL PIPELINE TESTS PASSED")
