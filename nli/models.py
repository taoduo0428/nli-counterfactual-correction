"""NLI models: BiLSTM + masked GatedAttention baseline and Transformer (CLS / MeanPool / LoRA)."""

import inspect
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification

from nli.conditional_correction import (
    CANONICAL_ID2LABEL,
    AlignScalarHead,
    BinaryTempBiasHead,
    ConstantBiasHead,
    FrozenModernBertCorrection,
    MatchedMeanScalarHead,
    MeanThreeLogitResidual,
)


class GatedAttention(nn.Module):
    """Masked gated self-attention aggregation over BiLSTM hidden states (inspired by Chen et al., 2017)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.attn_proj = nn.Linear(input_dim, input_dim)
        self.attn_vec = nn.Linear(input_dim, 1, bias=False)
        self.gate_proj = nn.Linear(input_dim, input_dim)

    def forward(self, sequence: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # sequence: [B, L, D], mask: [B, L] bool (True = valid token)
        scores = self.attn_vec(torch.tanh(self.attn_proj(sequence))).squeeze(-1)  # [B, L]
        if mask is not None:
            # Ensure at least one valid token per row to avoid NaN softmax on all-pad edge cases
            safe_mask = mask.clone()
            empty_rows = ~safe_mask.any(dim=1)
            if empty_rows.any():
                safe_mask[empty_rows, 0] = True
            scores = scores.masked_fill(~safe_mask, -1e9)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # [B, L, 1]
        pooled = torch.sum(sequence * weights, dim=1)  # [B, D]
        gate = torch.sigmoid(self.gate_proj(pooled))
        return gate * pooled


class BiLSTMGatedNLI(nn.Module):
    """Sentence-encoder NLI baseline: static/pretrained embeddings + stacked BiLSTM + masked GatedAttention."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_size: int = 512,
        num_layers: int = 3,
        num_labels: int = 3,
        pad_idx: int = 0,
        dropout_rate: float = 0.3,
        embedding_weights: Optional[np.ndarray] = None,
        freeze_embeddings: bool = False,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        if embedding_weights is not None:
            self.embedding.weight.data.copy_(torch.as_tensor(embedding_weights, dtype=torch.float32))
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.bilstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        out_dim = hidden_size * 2
        self.premise_attn = GatedAttention(out_dim)
        self.hypothesis_attn = GatedAttention(out_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(out_dim * 4, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_labels),
        )
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(
        self,
        premise_ids: torch.Tensor,
        hypothesis_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        p_mask = premise_ids.ne(self.pad_idx)
        h_mask = hypothesis_ids.ne(self.pad_idx)
        p_enc, _ = self.bilstm(self.embedding(premise_ids))
        h_enc, _ = self.bilstm(self.embedding(hypothesis_ids))

        u = self.premise_attn(p_enc, p_mask)
        v = self.hypothesis_attn(h_enc, h_mask)
        feats = torch.cat([u, v, torch.abs(u - v), u * v], dim=1)
        logits = self.classifier(feats)
        if labels is not None:
            return (self.loss_fct(logits.float(), labels), logits)
        return (logits,)


def _infer_lora_targets(backbone: nn.Module) -> List[str]:
    names = [n for n, _ in backbone.named_modules()]
    # ModernBERT fuses QKV in attn.Wqkv and uses attn.Wo; avoid bare "Wo" which also hits MLP.Wo.
    if any(n.endswith("attn.Wqkv") for n in names):
        return ["attn.Wqkv", "attn.Wo"]
    if any(n.endswith("query_proj") for n in names):
        return ["query_proj", "key_proj", "value_proj"]
    if any(n.endswith("q_lin") for n in names):
        return ["q_lin", "v_lin"]
    return ["query", "value"]


class NativeSequenceClassifierNLI(nn.Module):
    """Wrapper around HF AutoModelForSequenceClassification preserving native heads (e.g., ModernBERT).

    Ensures canonical E=0/N=1/C=2 label metadata, optional LoRA with head saving, SDPA attention,
    and tuple output `(loss, logits)` / `(logits,)` matching `TransformerNLI`.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        num_labels: int = 3,
        dropout_rate: float = 0.1,
        use_lora: bool = False,
        use_dora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        attn_implementation: str = "sdpa",
        gradient_checkpointing: bool = False,
        hf_model: Optional[nn.Module] = None,
    ):
        super().__init__()
        if hf_model is None:
            if not model_name:
                raise ValueError("Either model_name or hf_model must be provided.")
            config = AutoConfig.from_pretrained(model_name)
            config.num_labels = num_labels
            config.id2label = dict(CANONICAL_ID2LABEL)
            config.label2id = {v: k for k, v in CANONICAL_ID2LABEL.items()}
            if hasattr(config, "classifier_dropout"):
                config.classifier_dropout = dropout_rate
            if hasattr(config, "reference_compile"):
                config.reference_compile = False
            load_kwargs: dict[str, Any] = {"config": config}
            if attn_implementation:
                load_kwargs["attn_implementation"] = attn_implementation
            try:
                hf_model = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
            except (TypeError, ValueError):
                load_kwargs.pop("attn_implementation", None)
                hf_model = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
            hf_model = hf_model.float()
        else:
            hf_model.config.num_labels = num_labels
            hf_model.config.id2label = dict(CANONICAL_ID2LABEL)
            hf_model.config.label2id = {v: k for k, v in CANONICAL_ID2LABEL.items()}
            hf_model = hf_model.float()

        if gradient_checkpointing and hasattr(hf_model, "gradient_checkpointing_enable"):
            hf_model.gradient_checkpointing_enable()

        if use_lora or use_dora:
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except ImportError as exc:
                raise ImportError("`peft` is required for --use-lora/--use-dora. Install via `pip install peft`.") from exc
            modules_to_save = [m for m in ("head", "classifier") if hasattr(hf_model, m)]
            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=_infer_lora_targets(hf_model),
                modules_to_save=modules_to_save or None,
                use_dora=bool(use_dora),
                bias="none",
            )
            hf_model = get_peft_model(hf_model, lora_cfg)

        self.model = hf_model
        self.config = hf_model.config
        self._accepts_token_type_ids = "token_type_ids" in inspect.signature(self.model.forward).parameters
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        model_type = str(getattr(self.config, "model_type", "")).lower()
        if token_type_ids is not None and self._accepts_token_type_ids and model_type not in (
            "roberta",
            "distilbert",
            "modernbert",
        ):
            kwargs["token_type_ids"] = token_type_ids
        out = self.model(**kwargs)
        logits = out.logits
        if labels is not None:
            return (self.loss_fct(logits.float(), labels), logits)
        return (logits,)


class TransformerNLI(nn.Module):
    """Cross-encoder NLI classifier with configurable pooling (cls/mean) and optional LoRA adapters."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        num_labels: int = 3,
        dropout_rate: float = 0.1,
        pooling: str = "cls",
        use_lora: bool = False,
        use_dora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        backbone: Optional[nn.Module] = None,
    ):
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError(f"pooling must be 'cls' or 'mean', got '{pooling}'")
        if backbone is None:
            if not model_name:
                raise ValueError("Either model_name or backbone must be provided.")
            backbone = AutoModel.from_pretrained(model_name).float()

        if use_lora or use_dora:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError as exc:
                raise ImportError("`peft` is required for --use-lora/--use-dora. Install via `pip install peft`.") from exc
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=_infer_lora_targets(backbone),
                use_dora=bool(use_dora),
                bias="none",
            )
            backbone = get_peft_model(backbone, lora_cfg)

        self.transformer = backbone
        self.pooling = pooling
        self._accepts_token_type_ids = "token_type_ids" in inspect.signature(self.transformer.forward).parameters
        hidden_size = self.transformer.config.hidden_size
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.loss_fct = nn.CrossEntropyLoss()

    def _pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden[:, 0, :]
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = torch.sum(last_hidden * mask, dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        model_type = str(getattr(self.transformer.config, "model_type", "")).lower()
        if token_type_ids is not None and self._accepts_token_type_ids and model_type not in ("roberta", "distilbert"):
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.transformer(**kwargs)
        pooled = self._pool(outputs.last_hidden_state, attention_mask)
        logits = self.classifier(self.dropout(pooled))
        if labels is not None:
            return (self.loss_fct(logits.float(), labels), logits)
        return (logits,)


def extract_sbert_embeddings(model_name: str) -> Tuple[np.ndarray, object, int]:
    """Extract pretrained embedding matrix, tokenizer, and pad_idx from a SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    st_model = SentenceTransformer(model_name)
    emb_layer = None
    for _, module in st_model.named_modules():
        if isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
            emb_layer = module
            break
    if emb_layer is None:
        raise RuntimeError(f"Could not find nn.Embedding/EmbeddingBag in '{model_name}'.")
    weights = emb_layer.weight.detach().cpu().numpy()
    tokenizer = st_model.tokenizer
    pad_idx = 0
    for tok in ("[PAD]", "<pad>", "pad"):
        if hasattr(tokenizer, "token_to_id"):
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                pad_idx = tid
                break
        elif hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
            pad_idx = int(tokenizer.pad_token_id)
            break
    return weights, tokenizer, pad_idx
