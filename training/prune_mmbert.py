#!/usr/bin/env python3
"""
Prunes `jhu-clsp/mmBERT-small` (256k multilingual Gemma2 vocab -> ~28k CJK + English + byte vocab)
while preserving 100% exact BPE merge closure and embedding weights for Chinese/English Bilibili subtitles.

Shrinking vocab 256k -> ~28k cuts:
  - Embedding matrix: 393 MB -> ~43 MB (FP32) / ~11 MB (INT8)
  - tokenizer.json:   17.5 MB -> ~1.5 MB
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "training" / "base_cache" / "mmbert-small"
DST_DIR = ROOT / "training" / "base_cache" / "mmbert-small-zh"
DATA_PATH = ROOT / "training" / "data" / "bsb_dataset.jsonl"

CJK_OR_ASCII_RE = re.compile(
    r"^[\u2581\u0020-\u007e\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef“”‘’—…·]+$"
)
BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def is_zh_en_token(tok: str) -> bool:
    if not tok:
        return False
    if BYTE_TOKEN_RE.match(tok):
        return True
    if len(tok) == 1 and ord(tok) < 128:
        return True
    # Keep all pure-CJK / CJK+prefix tokens and single-char CJK punctuation;
    # English/brand words (iPhone, AirPods, LOL, etc.) are already covered by our 333-video dataset!
    if CJK_OR_ASCII_RE.match(tok):
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in tok)
        if has_cjk:
            return True
        if len(tok) <= 2 and tok.lstrip("\u2581").isdigit():
            return True
    return False


def prune_mmbert() -> None:
    tj = json.loads((SRC_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    orig_vocab: dict[str, int] = tj["model"]["vocab"]
    orig_merges: list[str | list[str]] = tj["model"].get("merges", [])
    added_tokens: list[dict] = tj.get("added_tokens", [])

    id_to_tok = {idx: tok for tok, idx in orig_vocab.items()}

    # 1. Collect all special tokens + tokens observed in our 333 real Bilibili videos
    keep_tokens: set[str] = set()
    for at in added_tokens:
        if at["content"] in orig_vocab:
            keep_tokens.add(at["content"])
    for special_id in range(0, 260):
        # Gemma2 reserves IDs 0..259 for special + byte fallback tokens
        if special_id in id_to_tok:
            keep_tokens.add(id_to_tok[special_id])

    tok_orig = AutoTokenizer.from_pretrained(SRC_DIR)
    if DATA_PATH.exists():
        for line in DATA_PATH.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            txt = " ".join(c["content"] for c in r["cues"])
            for tid in tok_orig.encode(txt, add_special_tokens=False):
                if tid in id_to_tok:
                    keep_tokens.add(id_to_tok[tid])

    # Also keep all single CJK characters + common Chinese/English tokens from the vocab
    for token_str in orig_vocab.keys():
        if is_zh_en_token(token_str):
            keep_tokens.add(token_str)

    # 2. Compute BPE merge closure so every kept merged token has both its parents kept
    # Build reverse map: merged_token -> (a, b) from earliest merge rule
    parent_map: dict[str, tuple[str, str]] = {}
    parsed_merges: list[tuple[str, str]] = []
    for m in orig_merges:
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ", 1)
        parsed_merges.append((a, b))
        merged = a + b
        if merged not in parent_map:
            parent_map[merged] = (a, b)

    queue = list(keep_tokens)
    while queue:
        t = queue.pop()
        if t in parent_map:
            a, b = parent_map[t]
            if a in orig_vocab and a not in keep_tokens:
                keep_tokens.add(a)
                queue.append(a)
            if b in orig_vocab and b not in keep_tokens:
                keep_tokens.add(b)
                queue.append(b)

    # Sort kept tokens by original ID so special IDs 0, 1, 2, 3 (<pad>, <eos>, <bos>, <unk>) NEVER move!
    kept_old_ids = sorted(orig_vocab[t] for t in keep_tokens if t in orig_vocab)
    old_to_new: dict[int, int] = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}

    new_vocab: dict[str, int] = {}
    for new_id, old_id in enumerate(kept_old_ids):
        new_vocab[id_to_tok[old_id]] = new_id

    new_merges: list[list[str] | str] = []
    for raw_m, (a, b) in zip(orig_merges, parsed_merges):
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append(raw_m)

    new_added = []
    for at in added_tokens:
        old_id = at["id"]
        if old_id in old_to_new:
            item = dict(at)
            item["id"] = old_to_new[old_id]
            new_added.append(item)

    print(
        f"[Prune] Vocab: {len(orig_vocab):,} -> {len(new_vocab):,} "
        f"({len(new_vocab)/len(orig_vocab)*100:.1f}%) | Merges: {len(orig_merges):,} -> {len(new_merges):,}"
    )

    # 3. Slice embedding table in ModernBertForTokenClassification
    model = AutoModelForTokenClassification.from_pretrained(
        SRC_DIR, num_labels=2, attn_implementation="eager"
    )
    old_emb = model.get_input_embeddings().weight.data
    idx_tensor = torch.tensor(kept_old_ids, dtype=torch.long)
    new_emb_weight = old_emb[idx_tensor].clone()

    new_emb = torch.nn.Embedding(len(kept_old_ids), old_emb.shape[1], padding_idx=0)
    new_emb.weight.data.copy_(new_emb_weight)
    model.set_input_embeddings(new_emb)
    model.config.vocab_size = len(kept_old_ids)

    DST_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DST_DIR)

    # Save pruned tokenizer.json + tokenizer_config.json + special_tokens_map.json
    new_tj = dict(tj)
    new_tj["added_tokens"] = new_added
    new_tj["model"] = dict(tj["model"])
    new_tj["model"]["vocab"] = new_vocab
    new_tj["model"]["merges"] = new_merges
    (DST_DIR / "tokenizer.json").write_text(
        json.dumps(new_tj, ensure_ascii=False), encoding="utf-8"
    )
    for fname in ("tokenizer_config.json", "special_tokens_map.json"):
        src_f = SRC_DIR / fname
        if src_f.exists():
            (DST_DIR / fname).write_bytes(src_f.read_bytes())

    tok_mb = (DST_DIR / "tokenizer.json").stat().st_size / (1024 * 1024)
    tot_p = sum(p.numel() for p in model.parameters())
    print(f"[Prune] Saved {DST_DIR} | total_params={tot_p/1e6:.1f}M | tokenizer.json={tok_mb:.2f} MB")


if __name__ == "__main__":
    prune_mmbert()
