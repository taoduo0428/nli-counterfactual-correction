"""Lightweight NLI evidence-verification inference module for RAG gating and LLM post-training rewards."""

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nli.data import LABEL_NAMES
from nli.models import NativeSequenceClassifierNLI, TransformerNLI


class NLIVerifier:
    """Batched (premise, hypothesis) entailment verifier loaded from a trained run directory."""

    def __init__(
        self,
        model: TransformerNLI,
        tokenizer,
        device: Optional[torch.device] = None,
        max_length: int = 256,
        use_amp: bool = True,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_amp = bool(use_amp) and (self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        )
        self.use_token_type_ids = bool(
            getattr(tokenizer, "model_input_names", None) and "token_type_ids" in tokenizer.model_input_names
        )

    @classmethod
    def from_run_dir(
        cls,
        run_dir: str,
        device: Optional[torch.device] = None,
        max_length: Optional[int] = None,
        backbone_override: Optional[torch.nn.Module] = None,
        tokenizer_override=None,
    ) -> "NLIVerifier":
        """Reconstruct model + tokenizer automatically from `metrics.json` and `best_model.pt`."""
        metrics_path = os.path.join(run_dir, "metrics.json")
        weights_path = os.path.join(run_dir, "best_model.pt")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Missing trained weights: {weights_path}")

        cfg = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                cfg = json.load(f).get("config", {})

        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eff_max_len = max_length or int(cfg.get("max_length", 256))

        hf_dir = os.path.join(run_dir, "best_hf_model")
        if backbone_override is None and os.path.isdir(hf_dir):
            tokenizer = tokenizer_override or AutoTokenizer.from_pretrained(hf_dir)
            hf_model = AutoModelForSequenceClassification.from_pretrained(hf_dir)
            model = NativeSequenceClassifierNLI(hf_model=hf_model)
            return cls(model=model, tokenizer=tokenizer, device=dev, max_length=eff_max_len)

        model_name = cfg.get("model_name", "bert-base-uncased")
        tokenizer = tokenizer_override or AutoTokenizer.from_pretrained(model_name)
        model = TransformerNLI(
            model_name=None if backbone_override is not None else model_name,
            dropout_rate=float(cfg.get("dropout", 0.1)),
            pooling=cfg.get("pooling", "cls"),
            use_lora=bool(cfg.get("use_lora", False)),
            lora_r=int(cfg.get("lora_r", 8)),
            lora_alpha=int(cfg.get("lora_alpha", 16)),
            lora_dropout=float(cfg.get("lora_dropout", 0.1)),
            backbone=backbone_override,
        )
        model.load_state_dict(torch.load(weights_path, map_location=dev, weights_only=True))
        return cls(model=model, tokenizer=tokenizer, device=dev, max_length=eff_max_len)

    @torch.no_grad()
    def score_pairs(
        self, premises: Sequence[str], hypotheses: Sequence[str], batch_size: int = 64
    ) -> List[Dict[str, object]]:
        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must have equal length.")
        if not premises:
            return []

        results: List[Dict[str, object]] = []
        for start in range(0, len(premises), batch_size):
            batch_p = list(premises[start : start + batch_size])
            batch_h = list(hypotheses[start : start + batch_size])
            enc = self.tokenizer(
                batch_p,
                batch_h,
                add_special_tokens=True,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_attention_mask=True,
                return_token_type_ids=self.use_token_type_ids,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                (logits,) = self.model(**enc)
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            for p_ent, p_neu, p_con in probs:
                pred_idx = int(max(range(3), key=lambda i: (p_ent, p_neu, p_con)[i]))
                results.append(
                    {
                        "entailment": round(p_ent, 5),
                        "neutral": round(p_neu, 5),
                        "contradiction": round(p_con, 5),
                        "label": LABEL_NAMES[pred_idx],
                        # Signed faithfulness score in [-1, 1] usable as DPO/GRPO verifier signal
                        "faithfulness_score": round(p_ent - p_con, 5),
                    }
                )
        return results

    def verify_claim_against_evidences(
        self,
        evidences: Sequence[str],
        claim: str,
        support_threshold: float = 0.6,
        contradict_threshold: float = 0.6,
        batch_size: int = 64,
    ) -> Dict[str, object]:
        """Verify one generated claim against multiple retrieved evidence chunks."""
        if not evidences:
            return {
                "verdict": "unsupported",
                "max_entailment": 0.0,
                "max_contradiction": 0.0,
                "best_support_idx": None,
                "best_contradict_idx": None,
                "faithfulness_score": 0.0,
                "chunk_scores": [],
            }

        scores = self.score_pairs(list(evidences), [claim] * len(evidences), batch_size=batch_size)
        best_sup_idx = max(range(len(scores)), key=lambda i: scores[i]["entailment"])
        best_con_idx = max(range(len(scores)), key=lambda i: scores[i]["contradiction"])
        max_ent = float(scores[best_sup_idx]["entailment"])
        max_con = float(scores[best_con_idx]["contradiction"])

        if max_con >= contradict_threshold and max_con > max_ent:
            verdict = "contradicted"
        elif max_ent >= support_threshold:
            verdict = "supported"
        else:
            verdict = "unsupported"

        return {
            "verdict": verdict,
            "max_entailment": round(max_ent, 5),
            "max_contradiction": round(max_con, 5),
            "best_support_idx": best_sup_idx,
            "best_contradict_idx": best_con_idx,
            "faithfulness_score": round(max_ent - max_con, 5),
            "chunk_scores": scores,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score (premise, hypothesis) pairs using a trained NLI run.")
    parser.add_argument("--run-dir", required=True, help="Trained output dir containing best_model.pt and metrics.json")
    parser.add_argument("--premise", type=str, default=None)
    parser.add_argument("--hypothesis", type=str, default=None)
    parser.add_argument("--input-jsonl", type=str, default=None, help="JSONL with premise & hypothesis fields")
    parser.add_argument("--output-jsonl", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    verifier = NLIVerifier.from_run_dir(args.run_dir, max_length=args.max_length)

    if args.premise is not None and args.hypothesis is not None:
        out = verifier.score_pairs([args.premise], [args.hypothesis], batch_size=1)[0]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if not args.input_jsonl:
        raise ValueError("Provide either (--premise and --hypothesis) or --input-jsonl.")

    rows = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    scored = verifier.score_pairs(
        [str(r["premise"]) for r in rows],
        [str(r["hypothesis"]) for r in rows],
        batch_size=args.batch_size,
    )
    merged = [{**r, "nli": s} for r, s in zip(rows, scored)]
    if args.output_jsonl:
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            for item in merged:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        print(json.dumps(merged, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
