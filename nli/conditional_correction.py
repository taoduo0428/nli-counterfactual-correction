"""Top-1 N/C-conditional-preserving E/non-E correction head, controls, losses, and dual controller.

Implements the frozen-backbone scalar residual parameterization:
    z' = (z_E^0 + r_phi(x), z_N^0, z_C^0)
which strictly preserves p_N / p_C = exp(z_N^0 - z_C^0) while adjusting only E/non-E log-odds.
Also provides matched ablation/control heads (Kill Test control, C1-C4) and exact FP32 losses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CANONICAL_ID2LABEL = {0: "entailment", 1: "neutral", 2: "contradiction"}


class AlignScalarHead(nn.Module):
    """H->P token-alignment head producing a bounded E/non-E log-odds residual r in (-rmax, rmax).

    Parameter count for d=768, k=128:
        3*(768*128) + 128*(4*128 + 2) + 128 + 256 + 1 = 361,089.
    Only the final linear layer (`out`) is zero-initialized so r=0 at step 0 without dead gradients.
    """

    def __init__(
        self,
        d: int = 768,
        k: int = 128,
        rmax: float = 4.0,
        dropout: float = 0.1,
        *,
        out_dim: int = 1,
        uniform_align: bool = False,
        use_negation: bool = True,
    ) -> None:
        super().__init__()
        if d <= 0 or k <= 0:
            raise ValueError("d and k must be positive.")
        if not math.isfinite(rmax) or rmax <= 0:
            raise ValueError("rmax must be finite and positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if out_dim not in (1, 3):
            raise ValueError("out_dim must be 1 (scalar E residual) or 3 (C4 3-logit residual).")

        self.d = int(d)
        self.k = int(k)
        self.rmax = float(rmax)
        self.out_dim = int(out_dim)
        self.uniform_align = bool(uniform_align)
        self.use_negation = bool(use_negation)

        if not self.uniform_align:
            self.q_proj = nn.Linear(d, k, bias=False)
            self.k_proj = nn.Linear(d, k, bias=False)
        else:
            self.q_proj = None
            self.k_proj = None
        self.v_proj = nn.Linear(d, k, bias=False)
        feat_dim = 4 * k + (2 if self.use_negation else 0)
        self.token_proj = nn.Linear(feat_dim, 128)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(256, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        hidden: Tensor,
        premise_mask: Tensor,
        hypothesis_mask: Tensor,
        negation_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != self.d:
            raise ValueError(f"hidden must have shape [B, L, {self.d}].")
        if hidden.shape[0] == 0 or hidden.shape[1] == 0:
            raise ValueError("Empty examples/sequences are not supported.")
        expected = hidden.shape[:2]
        for name, mask in (("premise_mask", premise_mask), ("hypothesis_mask", hypothesis_mask)):
            if mask.shape != expected or mask.dtype != torch.bool:
                raise ValueError(f"{name} must be bool [B, L].")
            if mask.device != hidden.device:
                raise ValueError(f"{name} must be on the hidden-state device.")
            if bool((mask.sum(dim=1) == 0).any()):
                raise ValueError(f"Every example needs at least one {name} token.")
        if bool((premise_mask & hypothesis_mask).any()):
            raise ValueError("Premise and hypothesis content masks overlap.")

        if self.use_negation:
            if negation_mask is None:
                negation = hidden.new_zeros(expected, dtype=torch.float32)
            else:
                if negation_mask.shape != expected:
                    raise ValueError("negation_mask must have shape [B, L].")
                negation = negation_mask.to(device=hidden.device, dtype=torch.float32)
                if not bool(torch.isfinite(negation).all()):
                    raise ValueError("negation_mask must be finite.")
                if bool(((negation < 0) | (negation > 1)).any()):
                    raise ValueError("negation_mask entries must be in [0, 1].")
        else:
            negation = None

        h = hidden.to(dtype=self.v_proj.weight.dtype)
        value = self.v_proj(h)  # [B, L, k]

        with torch.autocast(device_type=hidden.device.type, enabled=False):
            v32 = value.float()
            if self.uniform_align:
                p_float = premise_mask.float()
                weights = p_float / p_float.sum(dim=1, keepdim=True)  # [B, L]
                attention = weights[:, None, :].expand(-1, hidden.shape[1], -1)  # [B, L, L]
            else:
                q32 = self.q_proj(h).float()
                k32 = self.k_proj(h).float()
                scores = torch.matmul(q32, k32.transpose(1, 2)) / math.sqrt(self.k)
                scores = scores.masked_fill(~premise_mask[:, None, :], -torch.inf)
                attention = torch.softmax(scores, dim=-1)  # [B, L, L]

            context = torch.matmul(attention, v32)  # [B, L, k]
            parts = [v32, context, (v32 - context).abs(), v32 * context]
            if self.use_negation and negation is not None:
                aligned_neg = torch.matmul(attention, negation[..., None])
                parts.extend([negation[..., None], aligned_neg])
            features = torch.cat(parts, dim=-1)

        token_features = self.activation(self.token_proj(features.to(dtype=self.token_proj.weight.dtype)))
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            token32 = token_features.float()
            hmask = hypothesis_mask[..., None]
            mean = (token32 * hmask).sum(dim=1) / hmask.sum(dim=1)
            maximum = token32.masked_fill(~hmask, -torch.inf).amax(dim=1)
            pooled = torch.cat([mean, maximum], dim=-1)  # [B, 256]

        raw = self.out(self.dropout(pooled.to(dtype=self.out.weight.dtype)))
        if self.out_dim == 1:
            return self.rmax * torch.tanh(raw.squeeze(-1).float())  # [B], FP32
        return self.rmax * torch.tanh(raw.float())  # [B, 3], FP32


class ConstantBiasHead(nn.Module):
    """C1 baseline: single learnable scalar E bias."""

    def __init__(self, d: int = 768, rmax: float = 4.0) -> None:
        super().__init__()
        self.d = int(d)
        self.rmax = float(rmax)
        self.out_dim = 1
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, hidden: Tensor, premise_mask: Tensor, hypothesis_mask: Tensor, negation_mask: Optional[Tensor] = None) -> Tensor:
        return (self.rmax * torch.tanh(self.bias.float())).expand(hidden.shape[0])


class BinaryTempBiasHead(nn.Module):
    """C2 baseline: 2-parameter binary affine recalibration r = (scale - 1) * a0 + bias."""

    def __init__(self, d: int = 768, rmax: float = 4.0) -> None:
        super().__init__()
        self.d = int(d)
        self.rmax = float(rmax)
        self.out_dim = 1
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward_from_a0(self, a0: Tensor) -> Tensor:
        scale = torch.exp(self.log_scale.float().clamp(-2.0, 2.0))
        return (scale - 1.0) * a0.float() + self.bias.float()


class MatchedMeanScalarHead(nn.Module):
    """C3 baseline: parameter-matched P/H mean-interaction MLP (3072 -> 117 -> 1, ~359,659 params for d=768)."""

    def __init__(self, d: int = 768, hidden_dim: int = 117, rmax: float = 4.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.d = int(d)
        self.rmax = float(rmax)
        self.out_dim = 1
        self.fc1 = nn.Linear(4 * d, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hidden: Tensor, premise_mask: Tensor, hypothesis_mask: Tensor, negation_mask: Optional[Tensor] = None) -> Tensor:
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            h32 = hidden.float()
            pm = premise_mask[..., None].float()
            hm = hypothesis_mask[..., None].float()
            u = (h32 * pm).sum(dim=1) / pm.sum(dim=1)
            v = (h32 * hm).sum(dim=1) / hm.sum(dim=1)
            feats = torch.cat([u, v, (u - v).abs(), u * v], dim=-1)
        x = self.act(self.fc1(feats.to(dtype=self.fc1.weight.dtype)))
        raw = self.out(self.dropout(x)).squeeze(-1)
        return self.rmax * torch.tanh(raw.float())


class MeanThreeLogitResidual(nn.Module):
    """Kill-Test control arm: frozen mean-pooled hidden -> zero-initialized 3-logit linear residual."""

    def __init__(self, d: int = 768) -> None:
        super().__init__()
        self.d = int(d)
        self.out_dim = 3
        self.out = nn.Linear(d, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward_pooled(self, pooled: Tensor) -> Tensor:
        return self.out(pooled.to(dtype=self.out.weight.dtype)).float()


def _verify_canonical_labels(config: Any) -> None:
    if int(getattr(config, "num_labels", -1)) != 3:
        raise ValueError("Base model must have exactly 3 labels in E=0/N=1/C=2 order.")
    id2label = getattr(config, "id2label", None) or {}
    known = {int(i): str(name).lower() for i, name in id2label.items()}
    if known != CANONICAL_ID2LABEL:
        raise ValueError(
            f"Require verified E=0/N=1/C=2 id2label mapping, got {known}. "
            "Remap classifier rows and config together; generic LABEL_0 names do not establish semantics."
        )


class FrozenModernBertCorrection(nn.Module):
    """Frozen calibrated base classifier plus a trainable residual correction head.

    Supports native ModernBERT / Ettin (`base.model`, `base.head`, `base.drop`, `base.classifier`)
    in a single forward pass, as well as generic HuggingFace sequence classifiers (e.g., DeBERTa-v3).
    """

    def __init__(
        self,
        base: nn.Module,
        T0: float = 1.0,
        *,
        head: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if not math.isfinite(T0) or T0 <= 0:
            raise ValueError("T0 must be finite and positive.")
        if not hasattr(base, "config"):
            raise TypeError("base must expose a HuggingFace `config`.")
        _verify_canonical_labels(base.config)

        self._is_native_modernbert = all(hasattr(base, a) for a in ("model", "head", "drop", "classifier"))
        if self._is_native_modernbert and getattr(base.config, "classifier_pooling", None) != "mean":
            raise ValueError("Native ModernBERT correction requires classifier_pooling='mean'.")

        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

        d = int(base.config.hidden_size)
        self.correction = head if head is not None else AlignScalarHead(d=d)
        if getattr(self.correction, "d", d) != d:
            raise ValueError("Correction-head hidden size does not match the base.")
        self.register_buffer("_temperature0", torch.tensor(float(T0), dtype=torch.float32))

    @property
    def out_dim(self) -> int:
        return int(getattr(self.correction, "out_dim", 1))

    def train(self, mode: bool = True) -> "FrozenModernBertCorrection":
        super().train(mode)
        # Keep frozen backbone strictly in eval mode so dropout never re-activates.
        self.base.eval()
        return self

    def _encode_base(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        position_ids: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self.base.eval()
        with torch.no_grad():
            if self._is_native_modernbert:
                encoded = self.base.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    return_dict=True,
                )
                hidden = encoded.last_hidden_state  # [B, L, d]
                pooled = (hidden * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
                raw_logits = self.base.classifier(self.base.drop(self.base.head(pooled)))
            else:
                kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "output_hidden_states": True,
                    "return_dict": True,
                }
                if token_type_ids is not None and str(getattr(self.base.config, "model_type", "")).lower() not in (
                    "roberta",
                    "distilbert",
                    "modernbert",
                ):
                    kwargs["token_type_ids"] = token_type_ids
                out = self.base(**kwargs)
                hidden = out.hidden_states[-1]
                pooled = (hidden * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
                raw_logits = out.logits
            logits0 = raw_logits.float() / self._temperature0.float()
        return hidden, pooled, logits0

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        premise_mask: Tensor,
        hypothesis_mask: Tensor,
        negation_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must be [B, L].")
        if bool((attention_mask.sum(dim=1) == 0).any()):
            raise ValueError("All-padding examples are invalid.")
        valid_tokens = attention_mask.bool()
        if premise_mask.shape != input_ids.shape or hypothesis_mask.shape != input_ids.shape:
            raise ValueError("Content masks must match input_ids.")
        if premise_mask.dtype != torch.bool or hypothesis_mask.dtype != torch.bool:
            raise ValueError("Content masks must be boolean.")
        if bool(((premise_mask | hypothesis_mask) & ~valid_tokens).any()):
            raise ValueError("Content masks select padding tokens.")

        hidden, pooled, logits0 = self._encode_base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
        )
        a0 = logits0[:, 0] - torch.logsumexp(logits0[:, 1:], dim=-1)

        if isinstance(self.correction, BinaryTempBiasHead):
            residual = self.correction.forward_from_a0(a0)
            logits = torch.cat([logits0[:, :1] + residual[:, None], logits0[:, 1:]], dim=-1)
            a = a0 + residual
        elif isinstance(self.correction, MeanThreeLogitResidual):
            residual = self.correction.forward_pooled(pooled)  # [B, 3]
            logits = logits0 + residual
            a = logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=-1)
        else:
            residual = self.correction(hidden, premise_mask, hypothesis_mask, negation_mask)
            if residual.ndim == 1:
                logits = torch.cat([logits0[:, :1] + residual[:, None], logits0[:, 1:]], dim=-1)
                a = a0 + residual
            else:
                logits = logits0 + residual
                a = logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=-1)

        return {
            "logits": logits,
            "logits0": logits0,
            "a0": a0,
            "a": a,
            "r": residual,
        }


def bernoulli_kl_from_logits(reference: Tensor, corrected: Tensor) -> Tensor:
    """Elementwise KL(Bernoulli(sigmoid(reference)) || Bernoulli(sigmoid(corrected))) in nats."""
    if reference.shape != corrected.shape:
        raise ValueError("Reference and corrected log-odds shapes must match.")
    with torch.autocast(device_type=corrected.device.type, enabled=False):
        a0, a = reference.detach().float(), corrected.float()
        lp0, ln0 = F.logsigmoid(a0), F.logsigmoid(-a0)
        lp, ln = F.logsigmoid(a), F.logsigmoid(-a)
        value = lp0.exp() * (lp0 - lp) + ln0.exp() * (ln0 - ln)
        return value.clamp_min(0.0)


def three_class_kl_from_logits(reference_logits: Tensor, corrected_logits: Tensor) -> Tensor:
    """Exact elementwise 3-class KL(p0 || p) in nats (required when N/C ratio can change, e.g. C4)."""
    if reference_logits.shape != corrected_logits.shape:
        raise ValueError("Reference and corrected logit shapes must match.")
    with torch.autocast(device_type=corrected_logits.device.type, enabled=False):
        log_p0 = F.log_softmax(reference_logits.detach().float(), dim=-1)
        log_p = F.log_softmax(corrected_logits.float(), dim=-1)
        kl = (log_p0.exp() * (log_p0 - log_p)).sum(dim=-1)
        return kl.clamp_min(0.0)


def binary_js_from_logits(first: Tensor, second: Tensor) -> Tensor:
    """Elementwise symmetric binary Jensen-Shannon divergence in [0, log(2)]."""
    if first.shape != second.shape:
        raise ValueError("The two log-odds tensors must have identical shapes.")
    with torch.autocast(device_type=first.device.type, enabled=False):
        u, v = first.float(), second.float()
        logp = torch.stack([F.logsigmoid(u), F.logsigmoid(-u)], dim=-1)
        logq = torch.stack([F.logsigmoid(v), F.logsigmoid(-v)], dim=-1)
        logm = torch.logaddexp(logp, logq) - math.log(2.0)
        value = 0.5 * (
            (logp.exp() * (logp - logm)).sum(dim=-1)
            + (logq.exp() * (logq - logm)).sum(dim=-1)
        )
        return value.clamp_min(0.0)


def apply_conditional_temperature(a: Tensor, rawzNC: Tensor, T_E: float | Tensor = 1.0) -> Tensor:
    """Return [B, 3] logits after scaling E/non-E odds while keeping N:C ratio exact."""
    if a.ndim != 1 or rawzNC.shape != (a.shape[0], 2):
        raise ValueError("Expected a [B] and rawzNC [B, 2].")
    if rawzNC.device != a.device:
        raise ValueError("a and rawzNC must be on the same device.")
    temperature = torch.as_tensor(T_E, device=a.device, dtype=torch.float32)
    if temperature.numel() != 1 or not bool(torch.isfinite(temperature).all()) or not bool((temperature > 0).all()):
        raise ValueError("T_E must be a finite positive scalar.")
    with torch.autocast(device_type=a.device.type, enabled=False):
        fixed_nc = rawzNC.float()
        new_e = a.float() / temperature + torch.logsumexp(fixed_nc, dim=-1)
        return torch.cat([new_e[:, None], fixed_nc], dim=-1)


@dataclass(frozen=True)
class LossNormalizers:
    """Full effective-batch counts (not microbatch counts) so loss is invariant to grad accumulation."""

    id: int
    cf: int
    flip: int
    inv: int

    def __post_init__(self) -> None:
        for name in ("id", "cf", "flip", "inv"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} normalizer must be a nonnegative integer.")

    @classmethod
    def from_meta(cls, meta: Mapping[str, Tensor]) -> "LossNormalizers":
        is_id = meta["is_id"]
        if is_id.ndim != 1 or is_id.dtype != torch.bool:
            raise ValueError("meta['is_id'] must be bool [B].")
        n_id = int(is_id.sum().item())
        flip = meta.get("flip_pairs")
        inv = meta.get("inv_pairs")
        return cls(
            id=n_id,
            cf=is_id.numel() - n_id,
            flip=0 if flip is None else int(flip.shape[0]),
            inv=0 if inv is None else int(inv.shape[0]),
        )


def _pair_indices(value: Optional[Tensor], name: str, batch_size: int, device: torch.device) -> Tensor:
    if value is None:
        return torch.empty((0, 2), device=device, dtype=torch.long)
    if value.ndim != 2 or value.shape[1] != 2 or value.dtype != torch.long:
        raise ValueError(f"{name} must be Long[K, 2] with local microbatch indices.")
    pairs = value.to(device=device)
    if pairs.numel():
        if bool(((pairs < 0) | (pairs >= batch_size)).any()):
            raise ValueError(f"{name} contains an out-of-range microbatch index.")
        if bool((pairs[:, 0] == pairs[:, 1]).any()):
            raise ValueError(f"{name} must refer to two distinct batch rows.")
    return pairs


def conditional_correction_loss(
    outputs: Mapping[str, Tensor],
    labels: Tensor,
    meta: Mapping[str, Tensor],
    *,
    dual_lambda: float = 1.0,
    kappa: float = 0.01,
    lambda_flip: float = 0.2,
    lambda_inv: float = 0.5,
    margin: float = 1.0,
    use_three_class_kl: bool = False,
    normalizers: Optional[LossNormalizers] = None,
) -> dict[str, Any]:
    """Compute Stage-B objective and detached group aggregation statistics in FP32."""
    for name, value in (
        ("dual_lambda", dual_lambda),
        ("lambda_flip", lambda_flip),
        ("lambda_inv", lambda_inv),
        ("margin", margin),
    ):
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive.")

    logits = outputs["logits"].float()
    logits0 = outputs["logits0"].float()
    a = outputs["a"].float()
    a0 = outputs["a0"].float()
    if logits.ndim != 2 or logits.shape[1] != 3:
        raise ValueError("outputs['logits'] must be [B, 3].")
    batch_size = logits.shape[0]
    if a.shape != (batch_size,) or a0.shape != (batch_size,):
        raise ValueError("outputs a and a0 must be [B].")
    if labels.shape != (batch_size,) or labels.dtype != torch.long:
        raise ValueError("labels must be Long[B] in E=0/N=1/C=2 order.")
    labels = labels.to(device=logits.device)
    if bool(((labels < 0) | (labels > 2)).any()):
        raise ValueError("labels must be in {0, 1, 2}; remove -1 before training.")

    is_id = meta["is_id"]
    if is_id.shape != (batch_size,) or is_id.dtype != torch.bool:
        raise ValueError("meta['is_id'] must be bool[B].")
    is_id = is_id.to(device=logits.device)
    flip_pairs = _pair_indices(meta.get("flip_pairs"), "flip_pairs", batch_size, logits.device)
    inv_pairs = _pair_indices(meta.get("inv_pairs"), "inv_pairs", batch_size, logits.device)

    is_e = labels == 0
    for name, pairs in (("flip_pairs", flip_pairs), ("inv_pairs", inv_pairs)):
        if pairs.numel() and bool(is_id[pairs].any()):
            raise ValueError(f"{name} endpoints must be CF rows (is_id=False).")
    if flip_pairs.numel() and bool((is_e[flip_pairs[:, 0]] == is_e[flip_pairs[:, 1]]).any()):
        raise ValueError("Every flip pair must change E/non-E status.")
    if inv_pairs.numel() and bool((labels[inv_pairs[:, 0]] != labels[inv_pairs[:, 1]]).any()):
        raise ValueError("Semantic-equivalence pairs must have the same NLI label.")

    counts = LossNormalizers(
        id=int(is_id.sum().item()),
        cf=int((~is_id).sum().item()),
        flip=int(flip_pairs.shape[0]),
        inv=int(inv_pairs.shape[0]),
    )
    denominators = counts if normalizers is None else normalizers
    for name in ("id", "cf", "flip", "inv"):
        if getattr(denominators, name) < getattr(counts, name):
            raise ValueError(f"Global {name} count is smaller than this microbatch.")

    zero = a.sum() * 0.0
    with torch.autocast(device_type=logits.device.type, enabled=False):
        ce_id_sum = F.cross_entropy(logits[is_id], labels[is_id], reduction="sum") if counts.id else zero
        ce_cf_sum = F.cross_entropy(logits[~is_id], labels[~is_id], reduction="sum") if counts.cf else zero
        if counts.id:
            if use_three_class_kl:
                kl_sum = three_class_kl_from_logits(logits0[is_id], logits[is_id]).sum()
            else:
                kl_sum = bernoulli_kl_from_logits(a0[is_id], a[is_id]).sum()
        else:
            kl_sum = zero

        if counts.flip and lambda_flip > 0:
            original, edited = flip_pairs[:, 0], flip_pairs[:, 1]
            direction = is_e[edited].float() - is_e[original].float()
            flip_sum = F.relu(margin - direction * (a[edited] - a[original])).sum()
        else:
            flip_sum = zero

        if counts.inv and lambda_inv > 0:
            original, edited = inv_pairs[:, 0], inv_pairs[:, 1]
            inv_sum = binary_js_from_logits(a[original], a[edited]).sum()
        else:
            inv_sum = zero

        def normalized(total: Tensor, size: int) -> Tensor:
            return total / size if size else zero

        ce_id_c = normalized(ce_id_sum, denominators.id)
        ce_cf_c = normalized(ce_cf_sum, denominators.cf)
        flip_c = normalized(flip_sum, denominators.flip)
        inv_c = normalized(inv_sum, denominators.inv)
        constraint = (kl_sum - kappa * counts.id) / denominators.id if denominators.id else zero

        loss = (
            0.5 * ce_id_c
            + 0.5 * ce_cf_c
            + float(lambda_flip) * flip_c
            + float(lambda_inv) * inv_c
            + float(dual_lambda) * constraint
        )

    return {
        "loss": loss,
        "ce_id": normalized(ce_id_sum, counts.id).detach(),
        "ce_cf": normalized(ce_cf_sum, counts.cf).detach(),
        "flip_margin": normalized(flip_sum, counts.flip).detach(),
        "invariance_js": normalized(inv_sum, counts.inv).detach(),
        "kl_id": normalized(kl_sum, counts.id).detach(),
        "ce_id_sum": ce_id_sum.detach(),
        "ce_cf_sum": ce_cf_sum.detach(),
        "flip_sum": flip_sum.detach(),
        "inv_sum": inv_sum.detach(),
        "kl_sum": kl_sum.detach(),
        "id_count": counts.id,
        "cf_count": counts.cf,
        "flip_count": counts.flip,
        "inv_count": counts.inv,
    }


class KLConstraintDual:
    """Projected dual ascent with EMA and warmup, updated once per successful optimizer step."""

    def __init__(
        self,
        value: float = 1.0,
        *,
        kappa: float = 0.01,
        dual_lr: float = 0.01,
        beta: float = 0.9,
        warmup_steps: int = 20,
        max_value: float = 20.0,
    ) -> None:
        self.value = float(value)
        self.kappa = float(kappa)
        self.dual_lr = float(dual_lr)
        self.beta = float(beta)
        self.warmup_steps = int(warmup_steps)
        self.max_value = float(max_value)
        self.successful_steps = 0
        self.ema_kl: Optional[float] = None
        self._validate()

    def _validate(self) -> None:
        scalars = (self.value, self.kappa, self.dual_lr, self.beta, self.max_value)
        if not all(math.isfinite(float(x)) for x in scalars):
            raise ValueError("Dual-controller parameters must be finite.")
        if self.kappa <= 0 or self.dual_lr <= 0 or self.max_value <= 0:
            raise ValueError("kappa, dual_lr and max_value must be positive.")
        if not 0 <= self.value <= self.max_value or not 0 <= self.beta < 1:
            raise ValueError("Invalid dual value or EMA beta.")
        if self.warmup_steps < 0 or self.successful_steps < 0:
            raise ValueError("Step counts must be nonnegative.")
        if self.ema_kl is not None and (not math.isfinite(self.ema_kl) or self.ema_kl < 0):
            raise ValueError("ema_kl must be finite and nonnegative.")

    def update(self, kl_sum: float | Tensor, id_count: int, *, successful_step: bool) -> float:
        if not successful_step:
            return self.value
        if not isinstance(id_count, int) or id_count < 0:
            raise ValueError("id_count must be a nonnegative integer.")
        total = float(kl_sum.detach().float().item()) if isinstance(kl_sum, Tensor) else float(kl_sum)
        if not math.isfinite(total) or total < -1e-7:
            raise ValueError("Aggregated KL must be finite and nonnegative.")
        self.successful_steps += 1
        if id_count == 0:
            return self.value
        current = max(0.0, total) / id_count
        self.ema_kl = current if self.ema_kl is None else (self.beta * self.ema_kl + (1.0 - self.beta) * current)
        if self.successful_steps > self.warmup_steps:
            delta = self.dual_lr * (self.ema_kl / self.kappa - 1.0)
            self.value = min(self.max_value, max(0.0, self.value + delta))
        return self.value

    def state_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "kappa": self.kappa,
            "dual_lr": self.dual_lr,
            "beta": self.beta,
            "warmup_steps": self.warmup_steps,
            "max_value": self.max_value,
            "successful_steps": self.successful_steps,
            "ema_kl": self.ema_kl,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        required = set(self.state_dict())
        missing = required.difference(state)
        if missing:
            raise ValueError(f"Dual checkpoint missing keys: {sorted(missing)}")
        for name in ("value", "kappa", "dual_lr", "beta", "max_value"):
            setattr(self, name, float(state[name]))
        self.warmup_steps = int(state["warmup_steps"])
        self.successful_steps = int(state["successful_steps"])
        self.ema_kl = None if state["ema_kl"] is None else float(state["ema_kl"])
        self._validate()
