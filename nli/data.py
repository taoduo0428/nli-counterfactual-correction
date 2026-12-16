"""Unified NLI data loading (Hugging Face Hub or local JSONL/TSV) and PyTorch datasets."""

import csv
from dataclasses import dataclass
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}
LABEL_NAMES = ["entailment", "neutral", "contradiction"]
NEGATION_RE = re.compile(r"\b(no|not|never|none|nothing|nobody|neither|nor|without|cannot|can't|n't)\b", re.I)


def _resolve_local_file(data_dir: str, stem: str) -> Optional[str]:
    for ext in (".jsonl", ".txt", ".tsv"):
        path = os.path.join(data_dir, stem + ext)
        if os.path.exists(path):
            return path
    return None


def load_local_nli(file_path: str, max_samples: Optional[int] = None) -> Tuple[List[str], List[str], List[int]]:
    """Load MNLI/SNLI split from local .jsonl or tab-separated .txt file."""
    premises, hypotheses, labels = [], [], []
    if file_path.endswith(".jsonl"):
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                lbl = item.get("gold_label")
                s1, s2 = item.get("sentence1"), item.get("sentence2")
                if lbl in LABEL_MAP and isinstance(s1, str) and isinstance(s2, str):
                    premises.append(s1)
                    hypotheses.append(s2)
                    labels.append(LABEL_MAP[lbl])
                    if max_samples and len(labels) >= max_samples:
                        break
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for item in reader:
                lbl = item.get("gold_label")
                s1, s2 = item.get("sentence1"), item.get("sentence2")
                if lbl in LABEL_MAP and isinstance(s1, str) and isinstance(s2, str):
                    premises.append(s1)
                    hypotheses.append(s2)
                    labels.append(LABEL_MAP[lbl])
                    if max_samples and len(labels) >= max_samples:
                        break
    return premises, hypotheses, labels


def _load_hf_split(hf_names: Tuple[str, ...], split: str, max_samples: Optional[int]) -> Tuple[List[str], List[str], List[int]]:
    if load_dataset is None:
        raise ImportError("`datasets` is not installed. Install it (`pip install datasets`) or pass `--local-data-dir`.")
    last_err = None
    ds = None
    for name in hf_names:
        try:
            ds = load_dataset(name, split=split)
            break
        except Exception as exc:
            last_err = exc
    if ds is None:
        raise RuntimeError(f"Failed to load HF dataset {hf_names} split '{split}': {last_err}")

    premises, hypotheses, labels = [], [], []
    for item in ds:
        lbl = item.get("label", -1)
        if lbl in (0, 1, 2):
            premises.append(str(item.get("premise") or ""))
            hypotheses.append(str(item.get("hypothesis") or ""))
            labels.append(int(lbl))
            if max_samples and len(labels) >= max_samples:
                break
    return premises, hypotheses, labels


def _slice_split(data: Tuple[List[str], List[str], List[int]], idx: List[int]) -> Tuple[List[str], List[str], List[int]]:
    p, h, y = data
    return [p[i] for i in idx], [h[i] for i in idx], [y[i] for i in idx]


def load_nli_splits(
    dataset: str = "multi_nli",
    local_data_dir: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    val_from_train_ratio: float = 0.0,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], List[str], List[int]]]:
    """Return dict containing 'train' and evaluation splits ('val_matched'/'val_mismatched' or 'val'/'test')."""
    splits: Dict[str, Tuple[List[str], List[str], List[int]]] = {}

    if dataset == "multi_nli":
        if local_data_dir:
            file_stems = {
                "train": ("multinli_1.0_train", max_train_samples),
                "val_matched": ("multinli_1.0_dev_matched", max_val_samples),
                "val_mismatched": ("multinli_1.0_dev_mismatched", max_val_samples),
            }
            for key, (stem, limit) in file_stems.items():
                fp = _resolve_local_file(local_data_dir, stem)
                if fp:
                    splits[key] = load_local_nli(fp, max_samples=limit)
        else:
            hf_names = ("nyu-mll/multi_nli", "multi_nli")
            splits["train"] = _load_hf_split(hf_names, "train", max_train_samples)
            splits["val_matched"] = _load_hf_split(hf_names, "validation_matched", max_val_samples)
            splits["val_mismatched"] = _load_hf_split(hf_names, "validation_mismatched", max_val_samples)
    elif dataset == "snli":
        if local_data_dir:
            file_stems = {
                "train": ("snli_1.0_train", max_train_samples),
                "val": ("snli_1.0_dev", max_val_samples),
                "test": ("snli_1.0_test", max_val_samples),
            }
            for key, (stem, limit) in file_stems.items():
                fp = _resolve_local_file(local_data_dir, stem)
                if fp:
                    splits[key] = load_local_nli(fp, max_samples=limit)
        else:
            hf_names = ("stanfordnlp/snli", "snli")
            splits["train"] = _load_hf_split(hf_names, "train", max_train_samples)
            splits["val"] = _load_hf_split(hf_names, "validation", max_val_samples)
            splits["test"] = _load_hf_split(hf_names, "test", max_val_samples)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}. Use 'multi_nli' or 'snli'.")

    if val_from_train_ratio > 0 and "train" in splits and len(splits["train"][2]) > 1:
        n = len(splits["train"][2])
        indices = list(range(n))
        random.Random(seed).shuffle(indices)
        val_n = max(1, int(n * val_from_train_ratio))
        splits["val_internal"] = _slice_split(splits["train"], indices[:val_n])
        splits["train"] = _slice_split(splits["train"], indices[val_n:])

    return splits


class TransformerNLIDataset(Dataset):
    """On-the-fly tokenized dataset compatible with transformers 4.x and 5.x."""

    def __init__(self, premises: List[str], hypotheses: List[str], labels: List[int], tokenizer, max_length: int = 128):
        if not (len(premises) == len(hypotheses) == len(labels)):
            raise ValueError("premises, hypotheses, and labels must have the same length.")
        self.premises = premises
        self.hypotheses = hypotheses
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_token_type_ids = bool(
            getattr(tokenizer, "model_input_names", None) and "token_type_ids" in tokenizer.model_input_names
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        enc = self.tokenizer(
            self.premises[idx],
            self.hypotheses[idx],
            add_special_tokens=True,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=self.use_token_type_ids,
        )
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": self.labels[idx],
        }
        if self.use_token_type_ids and "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"]
        return item


def collate_transformer(
    batch: List[Dict[str, object]],
    pad_token_id: int,
    pad_to_multiple_of: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    if pad_to_multiple_of and pad_to_multiple_of > 1 and max_len % pad_to_multiple_of != 0:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    input_ids = [x["input_ids"] + [pad_token_id] * (max_len - len(x["input_ids"])) for x in batch]
    attention_mask = [x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in batch]
    out = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor([x["labels"] for x in batch], dtype=torch.long),
    }
    if "token_type_ids" in batch[0]:
        tids = [x["token_type_ids"] + [0] * (max_len - len(x["token_type_ids"])) for x in batch]
        out["token_type_ids"] = torch.tensor(tids, dtype=torch.long)
    return out


class BiLSTMNLIDataset(Dataset):
    """Separate premise/hypothesis token-ID dataset for BiLSTM + GatedAttention."""

    def __init__(self, premises: List[str], hypotheses: List[str], labels: List[int], tokenizer, pad_idx: int, max_length: int = 128):
        if not (len(premises) == len(hypotheses) == len(labels)):
            raise ValueError("premises, hypotheses, and labels must have the same length.")
        self.premises = premises
        self.hypotheses = hypotheses
        self.labels = labels
        self.tokenizer = tokenizer
        self.pad_idx = pad_idx
        self.max_length = max_length

    def _encode(self, text: str) -> List[int]:
        enc = self.tokenizer.encode(text)
        ids = enc.ids if hasattr(enc, "ids") else list(enc)
        ids = ids[: self.max_length]
        return ids if ids else [self.pad_idx]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "premise_ids": self._encode(self.premises[idx]),
            "hypothesis_ids": self._encode(self.hypotheses[idx]),
            "labels": self.labels[idx],
        }


def collate_bilstm(batch: List[Dict[str, object]], pad_idx: int) -> Dict[str, torch.Tensor]:
    max_p = max(len(x["premise_ids"]) for x in batch)
    max_h = max(len(x["hypothesis_ids"]) for x in batch)
    p_ids = [x["premise_ids"] + [pad_idx] * (max_p - len(x["premise_ids"])) for x in batch]
    h_ids = [x["hypothesis_ids"] + [pad_idx] * (max_h - len(x["hypothesis_ids"])) for x in batch]
    return {
        "premise_ids": torch.tensor(p_ids, dtype=torch.long),
        "hypothesis_ids": torch.tensor(h_ids, dtype=torch.long),
        "labels": torch.tensor([x["labels"] for x in batch], dtype=torch.long),
    }


def load_prepared_records(file_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load standardized JSONL rows produced by scripts/prepare_data.py."""
    rows: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def records_to_tuple(records: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[str], List[int]]:
    premises = [str(r["premise"]) for r in records]
    hypotheses = [str(r["hypothesis"]) for r in records]
    labels = [int(r.get("label", r.get("label_binary", 0))) for r in records]
    return premises, hypotheses, labels


def load_prepared_mnli(
    prepared_dir: str,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
) -> Dict[str, Tuple[List[str], List[str], List[int]]]:
    """Load fixed family-disjoint MNLI splits from `<prepared_dir>/mnli/`."""
    mnli_dir = os.path.join(prepared_dir, "mnli")
    mapping = {
        "train": ("mnli_fit.jsonl", max_train_samples),
        "val_select": ("mnli_select.jsonl", max_val_samples),
        "cal_a": ("mnli_cal_a.jsonl", max_val_samples),
        "cal_b": ("mnli_cal_b.jsonl", max_val_samples),
        "val_matched": ("mnli_val_matched.jsonl", max_val_samples),
        "val_mismatched": ("mnli_val_mismatched.jsonl", max_val_samples),
    }
    splits: Dict[str, Tuple[List[str], List[str], List[int]]] = {}
    for key, (fname, limit) in mapping.items():
        fp = os.path.join(mnli_dir, fname)
        if os.path.exists(fp):
            splits[key] = records_to_tuple(load_prepared_records(fp, max_samples=limit))
    if "train" not in splits:
        raise FileNotFoundError(f"Expected prepared MNLI fit file at {os.path.join(mnli_dir, 'mnli_fit.jsonl')}")
    return splits


@dataclass(frozen=True)
class Example:
    id: str
    family_id: str
    premise: str
    hypothesis: str
    label: int
    is_id: bool = True


@dataclass(frozen=True)
class ValidatedPair:
    pair_id: str
    family_id: str
    pair_type: str  # "flip" or "equiv"
    original: Example
    edited: Example
    edit_side: str = "hypothesis"  # "premise" or "hypothesis"
    edit_span: Optional[Tuple[int, int]] = None  # [start, end) char span in edited text


@dataclass(frozen=True)
class Unit:
    id_examples: Tuple[Example, ...]
    flip_pair: Optional[ValidatedPair] = None
    equiv_pair: Optional[ValidatedPair] = None


def _char_spans_for_negation(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in NEGATION_RE.finditer(text)]


def _overlaps_any(start: int, end: int, spans: Sequence[Tuple[int, int]]) -> bool:
    if end <= start:
        return False
    for s, e in spans:
        if start < e and end > s:
            return True
    return False


def _fallback_sequence_and_masks(
    tokenizer,
    premises: Sequence[str],
    hypotheses: Sequence[str],
    max_length: int,
    pad_to_multiple_of: Optional[int],
) -> Dict[str, torch.Tensor]:
    """Tokenize without fast offset_mapping (used when a slow tokenizer is passed)."""
    enc = tokenizer(
        list(premises),
        list(hypotheses),
        padding=True,
        truncation="longest_first",
        max_length=max_length,
        pad_to_multiple_of=pad_to_multiple_of,
        return_tensors="pt",
        return_token_type_ids=False,
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    bsz, seq_len = input_ids.shape
    sep_id = tokenizer.sep_token_id
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    premise_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    hypothesis_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    negation_mask = torch.zeros((bsz, seq_len), dtype=torch.float32)

    for i in range(bsz):
        ids_i = input_ids[i].tolist()
        valid_len = int(attention_mask[i].sum().item())
        sep_positions = [pos for pos in range(valid_len) if ids_i[pos] == sep_id] if sep_id is not None else []
        split_pos = sep_positions[0] if sep_positions else max(1, valid_len // 2)
        for pos in range(valid_len):
            tid = ids_i[pos]
            if tid in special_ids:
                continue
            if pos < split_pos:
                premise_mask[i, pos] = True
            else:
                hypothesis_mask[i, pos] = True
            tok_txt = tokenizer.decode([tid]).strip()
            if tok_txt and NEGATION_RE.search(tok_txt):
                negation_mask[i, pos] = 1.0
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "premise_mask": premise_mask,
        "hypothesis_mask": hypothesis_mask,
        "negation_mask": negation_mask,
    }


def encode_with_content_masks(
    tokenizer,
    premises: Sequence[str],
    hypotheses: Sequence[str],
    max_length: int = 256,
    pad_to_multiple_of: Optional[int] = 8,
) -> Dict[str, torch.Tensor]:
    """Tokenize (P, H) pairs and align boolean premise/hypothesis content masks and negation cue mask."""
    is_fast = bool(getattr(tokenizer, "is_fast", False))
    if not is_fast:
        return _fallback_sequence_and_masks(tokenizer, premises, hypotheses, max_length, pad_to_multiple_of)

    enc = tokenizer(
        list(premises),
        list(hypotheses),
        padding=True,
        truncation="longest_first",
        max_length=max_length,
        pad_to_multiple_of=pad_to_multiple_of,
        return_tensors="pt",
        return_token_type_ids=False,
        return_offsets_mapping=True,
    )
    offsets = enc.pop("offset_mapping").tolist()
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    bsz, seq_len = input_ids.shape

    premise_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    hypothesis_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    negation_mask = torch.zeros((bsz, seq_len), dtype=torch.float32)

    for i in range(bsz):
        seq_ids = enc.sequence_ids(i)
        p_spans = _char_spans_for_negation(premises[i])
        h_spans = _char_spans_for_negation(hypotheses[i])
        for j, sid in enumerate(seq_ids):
            if sid == 0:
                premise_mask[i, j] = True
                if p_spans and _overlaps_any(offsets[i][j][0], offsets[i][j][1], p_spans):
                    negation_mask[i, j] = 1.0
            elif sid == 1:
                hypothesis_mask[i, j] = True
                if h_spans and _overlaps_any(offsets[i][j][0], offsets[i][j][1], h_spans):
                    negation_mask[i, j] = 1.0

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "premise_mask": premise_mask,
        "hypothesis_mask": hypothesis_mask,
        "negation_mask": negation_mask,
    }


def pair_passes_truncation_check(pair: ValidatedPair, tokenizer, max_length: int = 256) -> bool:
    """Reject a pair if either side is truncated empty or the edited character span is dropped."""
    is_fast = bool(getattr(tokenizer, "is_fast", False))
    for side_idx, ex in enumerate((pair.original, pair.edited)):
        enc = tokenizer(
            ex.premise,
            ex.hypothesis,
            truncation="longest_first",
            max_length=max_length,
            padding=False,
            return_token_type_ids=False,
            return_offsets_mapping=is_fast,
        )
        if not is_fast:
            if len(enc["input_ids"]) < 4:
                return False
            continue
        seq_ids = enc.sequence_ids(0)
        has_p = any(s == 0 for s in seq_ids)
        has_h = any(s == 1 for s in seq_ids)
        if not (has_p and has_h):
            return False
        if side_idx == 1 and pair.edit_span is not None:
            target_sid = 0 if pair.edit_side == "premise" else 1
            span_start, span_end = pair.edit_span
            if span_end > span_start:
                offsets = enc["offset_mapping"]
                kept = any(
                    sid == target_sid and offsets[k][0] < span_end and offsets[k][1] > span_start
                    for k, sid in enumerate(seq_ids)
                )
                if not kept:
                    return False
    return True


def filter_untruncated_pairs(
    pairs: Sequence[ValidatedPair],
    tokenizer,
    max_length: int = 256,
) -> Tuple[List[ValidatedPair], int]:
    kept: List[ValidatedPair] = []
    rejected = 0
    for pair in pairs:
        if pair_passes_truncation_check(pair, tokenizer, max_length=max_length):
            kept.append(pair)
        else:
            rejected += 1
    return kept, rejected


def load_validated_pairs(path: str) -> Tuple[List[ValidatedPair], List[ValidatedPair]]:
    """Load validated counterfactual/equivalence pairs JSONL into (flip_pairs, equiv_pairs)."""
    flips: List[ValidatedPair] = []
    equivs: List[ValidatedPair] = []
    for row in load_prepared_records(path):
        ptype = str(row["pair_type"]).lower()
        fam = str(row["family_id"])
        pid = str(row["pair_id"])
        orig = Example(
            id=f"{pid}_orig",
            family_id=fam,
            premise=str(row["orig_premise"]),
            hypothesis=str(row["orig_hypothesis"]),
            label=int(row["orig_label"]),
            is_id=False,
        )
        edited = Example(
            id=f"{pid}_edit",
            family_id=fam,
            premise=str(row["edit_premise"]),
            hypothesis=str(row["edit_hypothesis"]),
            label=int(row["edit_label"]),
            is_id=False,
        )
        span_raw = row.get("edit_span")
        span = (int(span_raw[0]), int(span_raw[1])) if span_raw and len(span_raw) == 2 else None
        vp = ValidatedPair(
            pair_id=pid,
            family_id=fam,
            pair_type=ptype,
            original=orig,
            edited=edited,
            edit_side=str(row.get("edit_side") or "hypothesis"),
            edit_span=span,
        )
        if ptype == "flip":
            if (orig.label == 0) == (edited.label == 0):
                continue
            flips.append(vp)
        elif ptype in ("equiv", "equivalent", "inv"):
            if orig.label != edited.label:
                continue
            equivs.append(vp)
    return flips, equivs


def build_epoch_units(
    id_examples: Sequence[Example],
    flip_pairs: Sequence[ValidatedPair],
    equiv_pairs: Sequence[ValidatedPair],
    *,
    seed: int = 17,
    epoch: int = 0,
    id_per_unit: int = 4,
) -> List[Unit]:
    """Assemble deterministic per-epoch Units (4 ID anchors + 1 flip pair + 1 equiv pair = 8 rows)."""
    n_units = max(len(flip_pairs), len(equiv_pairs))
    if n_units == 0:
        raise ValueError("Need at least one flip or equivalence pair to construct Stage-B Units.")
    rng = random.Random(seed * 1009 + epoch)

    flip_list = list(flip_pairs)
    equiv_list = list(equiv_pairs)
    rng.shuffle(flip_list)
    rng.shuffle(equiv_list)

    id_pool = list(id_examples)
    rng.shuffle(id_pool)
    needed_id = n_units * id_per_unit
    if len(id_pool) >= needed_id:
        chosen_id = id_pool[:needed_id]
    else:
        chosen_id = []
        while len(chosen_id) < needed_id:
            extra = list(id_examples)
            rng.shuffle(extra)
            chosen_id.extend(extra)
        chosen_id = chosen_id[:needed_id]

    units: List[Unit] = []
    for idx in range(n_units):
        id_slice = tuple(chosen_id[idx * id_per_unit : (idx + 1) * id_per_unit])
        fp = flip_list[idx % len(flip_list)] if flip_list else None
        ep = equiv_list[idx % len(equiv_list)] if equiv_list else None
        units.append(Unit(id_examples=id_slice, flip_pair=fp, equiv_pair=ep))
    return units


class UnitDataset(Dataset):
    def __init__(self, units: Sequence[Unit]):
        self.units = list(units)

    def __len__(self) -> int:
        return len(self.units)

    def __getitem__(self, idx: int) -> Unit:
        return self.units[idx]


class PairUnitCollator:
    """Collate a list of Units into a microbatch while keeping every flip/equiv pair intact."""

    def __init__(self, tokenizer, max_length: int = 256, pad_to_multiple_of: Optional[int] = 8):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, units: Sequence[Unit]) -> Dict[str, Any]:
        premises: List[str] = []
        hypotheses: List[str] = []
        labels: List[int] = []
        is_id: List[bool] = []
        flip_pairs: List[Tuple[int, int]] = []
        inv_pairs: List[Tuple[int, int]] = []

        for unit in units:
            for ex in unit.id_examples:
                premises.append(ex.premise)
                hypotheses.append(ex.hypothesis)
                labels.append(int(ex.label))
                is_id.append(True)
            if unit.flip_pair is not None:
                i0 = len(labels)
                premises.append(unit.flip_pair.original.premise)
                hypotheses.append(unit.flip_pair.original.hypothesis)
                labels.append(int(unit.flip_pair.original.label))
                is_id.append(False)
                i1 = len(labels)
                premises.append(unit.flip_pair.edited.premise)
                hypotheses.append(unit.flip_pair.edited.hypothesis)
                labels.append(int(unit.flip_pair.edited.label))
                is_id.append(False)
                flip_pairs.append((i0, i1))
            if unit.equiv_pair is not None:
                i0 = len(labels)
                premises.append(unit.equiv_pair.original.premise)
                hypotheses.append(unit.equiv_pair.original.hypothesis)
                labels.append(int(unit.equiv_pair.original.label))
                is_id.append(False)
                i1 = len(labels)
                premises.append(unit.equiv_pair.edited.premise)
                hypotheses.append(unit.equiv_pair.edited.hypothesis)
                labels.append(int(unit.equiv_pair.edited.label))
                is_id.append(False)
                inv_pairs.append((i0, i1))

        inputs = encode_with_content_masks(
            self.tokenizer,
            premises,
            hypotheses,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        return {
            "inputs": inputs,
            "labels": torch.tensor(labels, dtype=torch.long),
            "meta": {
                "is_id": torch.tensor(is_id, dtype=torch.bool),
                "flip_pairs": torch.tensor(flip_pairs, dtype=torch.long).reshape(-1, 2)
                if flip_pairs
                else torch.empty((0, 2), dtype=torch.long),
                "inv_pairs": torch.tensor(inv_pairs, dtype=torch.long).reshape(-1, 2)
                if inv_pairs
                else torch.empty((0, 2), dtype=torch.long),
            },
        }
