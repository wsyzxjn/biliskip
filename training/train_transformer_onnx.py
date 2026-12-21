#!/usr/bin/env python3
"""
Fine-tune a modern lightweight Chinese/multilingual Encoder base model on real Bilibili
labeled subtitles (`training/data/bsb_dataset.jsonl`) and export an INT8 quantized ONNX
model that drops directly into `models/` for zero-dependency browser inference.

Supported presets (`--preset`):
  - electra-small  : hfl/chinese-electra-180g-small-discriminator (pure Chinese, ~13MB INT8)
  - mmbert-small   : jhu-clsp/mmBERT-small (2025 ModernBERT, 8K full-video token labeling, ~40MB INT8)
  - minirbt        : hfl/minirbt-h256 (ultra-lightweight Chinese, ~11MB INT8)
  - bge-small      : BAAI/bge-small-zh-v1.5 (Chinese semantic encoder, ~24MB INT8)

Example (China mainland users add `--mirror` for fast hf-mirror.com downloads):
  .venv/bin/python training/train_transformer_onnx.py --preset electra-small --mirror --epochs 4
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "training" / "data" / "bsb_dataset.jsonl"
DANMAKU_PATH = ROOT_DIR / "training" / "data" / "bsb_danmaku.jsonl"
MODELS_DIR = ROOT_DIR / "models"

PRESETS: dict[str, dict[str, Any]] = {
    "electra-small": {
        "model_id": "hfl/chinese-electra-180g-small-discriminator",
        "display_name": "ElectraSmall-Sponsor-INT8",
        "architecture": "bert-sequence-v1",
        "onnx_file": "sponsor-electra-int8.onnx",
        "max_length": 128,
        "window_radius": 4,
        "lr": 6e-5,
        "batch_size": 32,
        "uses_tokenizer_json": False,
    },
    "mmbert-small": {
        "model_id": "jhu-clsp/mmBERT-small",
        "display_name": "mmBERT-Sponsor-Long-INT8",
        "architecture": "long-context-token-v1",
        "onnx_file": "sponsor-mmbert-int8.onnx",
        "max_length": 1024,
        "window_radius": 0,
        "lr": 1.2e-4,
        "batch_size": 2,
        "grad_accum": 2,
        "uses_tokenizer_json": True,
    },
    "minirbt": {
        "model_id": "hfl/minirbt-h256",
        "display_name": "MiniRBT-Sponsor-INT8",
        "architecture": "bert-sequence-v1",
        "onnx_file": "sponsor-minirbt-int8.onnx",
        "max_length": 128,
        "window_radius": 4,
        "lr": 6e-5,
        "batch_size": 32,
        "uses_tokenizer_json": False,
    },
    "bge-small": {
        "model_id": "BAAI/bge-small-zh-v1.5",
        "display_name": "BGESmall-Sponsor-INT8",
        "architecture": "bert-sequence-v1",
        "onnx_file": "sponsor-bge-int8.onnx",
        "max_length": 128,
        "window_radius": 4,
        "lr": 3e-5,
        "batch_size": 32,
        "uses_tokenizer_json": False,
    },
}


_NON_ALNUM_COLON_RE = re.compile(r"[^\w:：]|_", re.UNICODE)


def extract_text_bigrams(text: str) -> list[str]:
    """Matches `extractTextBigrams` in `src/ai/multimodal.ts`."""
    clean = _NON_ALNUM_COLON_RE.sub("", text.lower())
    if len(clean) < 2:
        return []
    seen: dict[str, None] = {}
    for i in range(len(clean) - 1):
        seen[clean[i : i + 2]] = None
    return list(seen.keys())


def enrich_cues_with_danmaku(
    cues: list[dict[str, Any]],
    danmaku: list[list[Any]] | None,
    duration: float,
) -> list[dict[str, Any]]:
    """
    Matches `enrichCuesWithDanmaku` in `src/ai/multimodal.ts` identically.
    Pure information-theoretic local-burstiness selector — zero hardcoded keywords.
    """
    if not danmaku or len(danmaku) < 15 or not cues:
        return cues

    win_sec = 60.0
    slot_sec = 6.0
    min_burst_score = 0.35
    max_dm_chars = 18

    max_time = max(float(duration or 1.0), 1.0)
    for item in danmaku:
        if item[0] > max_time:
            max_time = float(item[0])
    n_win = max(1, math.ceil((max_time + 1.0) / win_sec))

    global_df: dict[str, int] = defaultdict(int)
    win_df: list[dict[str, int]] = [defaultdict(int) for _ in range(n_win)]
    parsed: list[tuple[float, str, list[str], int]] = []

    for item in danmaku:
        t = float(item[0])
        trimmed = str(item[1]).strip()
        if not trimmed:
            continue
        bgs = extract_text_bigrams(trimmed)
        w = min(n_win - 1, max(0, int(t // win_sec)))
        for bg in bgs:
            global_df[bg] += 1
            win_df[w][bg] += 1
        if 3 <= len(trimmed) <= 28 and bgs:
            parsed.append((t, trimmed, bgs, w))

    if not parsed:
        return cues

    scored: list[tuple[float, str, float]] = []
    for t, text, bgs, w in parsed:
        s = 0.0
        for bg in bgs:
            local = (
                win_df[w].get(bg, 0)
                + (win_df[w - 1].get(bg, 0) if w > 0 else 0)
                + (win_df[w + 1].get(bg, 0) if w + 1 < n_win else 0)
            )
            if local >= 2:
                glob = global_df.get(bg, local)
                s += math.log2(1.0 + local) * (local / glob)
        score = s / math.sqrt(len(bgs))
        if score >= min_burst_score:
            scored.append((t, text, score))

    if not scored:
        return cues
    scored.sort(key=lambda x: x[0])

    enriched: list[dict[str, Any]] = []
    recent_texts: dict[str, float] = {}
    last_slot = -1
    dm_ptr = 0

    for cue in cues:
        cue_from = float(cue["from"])
        slot = int(cue_from // slot_sec)
        if slot == last_slot:
            enriched.append(cue)
            continue

        win_start = cue_from - 1.0
        win_end = cue_from + 5.0
        while dm_ptr < len(scored) and scored[dm_ptr][0] < win_start:
            dm_ptr += 1

        best: tuple[float, str, float] | None = None
        j = dm_ptr
        while j < len(scored) and scored[j][0] <= win_end:
            ct, ctext, cscore = scored[j]
            norm_key = re.sub(r"\s+", "", ctext.lower())
            prev_t = recent_texts.get(norm_key)
            if prev_t is None or ct - prev_t >= 18.0:
                if best is None or cscore > best[2]:
                    best = (ct, ctext, cscore)
            j += 1

        if best is not None:
            last_slot = slot
            norm_key = re.sub(r"\s+", "", best[1].lower())
            recent_texts[norm_key] = best[0]
            snippet = best[1][:max_dm_chars]
            enriched.append({**cue, "content": f"{cue['content']} [弹幕:{snippet}]"})
        else:
            enriched.append(cue)

    return enriched


def load_danmaku_cache(path: Path) -> dict[str, list[list[Any]]]:
    cache: dict[str, list[list[Any]]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cache[obj["id"]] = obj.get("danmaku") or []
    return cache


def format_cue_window(cues: list[dict[str, Any]], idx: int, radius: int) -> str:
    """Matches `scoreBertSequence` in `src/ai/onnx-adapter.ts` character-for-character."""
    left_parts: list[str] = []
    for j in range(max(0, idx - radius), idx):
        if cues[idx]["from"] - cues[j]["to"] <= 20:
            left_parts.append(cues[j]["content"])
    right_parts: list[str] = []
    for j in range(idx + 1, min(len(cues), idx + radius + 1)):
        if cues[j]["from"] - cues[idx]["to"] <= 20:
            right_parts.append(cues[j]["content"])
    return f"{' '.join(left_parts)} 【{cues[idx]['content']}】 {' '.join(right_parts)}".strip()


def load_videos(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"未找到真实数据集 {path}")
    videos: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("cues") and item.get("labels") and len(item["cues"]) == len(item["labels"]):
                videos.append(item)
    if len(videos) < 6:
        raise SystemExit(f"视频样本太少 ({len(videos)} 条)，建议至少采集 50~200 条再微调。")
    return videos


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Chinese/mmBERT sponsor detector -> INT8 ONNX")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="electra-small")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=0, help="Override preset batch size")
    parser.add_argument("--lr", type=float, default=0.0, help="Override preset learning rate")
    parser.add_argument("--max-length", type=int, default=0, help="Override max sequence length")
    parser.add_argument("--neg-ratio", type=float, default=4.0, help="Train easy-neg:pos ratio for sequence models")
    parser.add_argument("--local-model", default="", help="Optional local path to pre-downloaded base model")
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com for China mainland downloads")
    parser.add_argument("--multimodal", action="store_true", help="Fuse bursty viewer danmaku inline with subtitles (with 30% modality dropout)")
    parser.add_argument("--sharp-boundaries", action="store_true", help="Enable Boundary-Aware Loss (2.5x penalty within +-15s of ad edges) + Short-Crop augmentation")
    parser.add_argument("--val-ids", default="", help="Optional JSON file of locked validation video IDs for apples-to-apples benchmarking")
    parser.add_argument(
        "--quant",
        choices=["auto", "q4", "int8"],
        default="auto",
        help="Quantization format: q4 (WebGPU-ready 4-bit MatMulNBits block_size=32) or int8 (dynamic QUInt8). Default auto uses q4 for mmbert-small and int8 otherwise.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[Mirror] Using HF_ENDPOINT=https://hf-mirror.com")

    try:
        import numpy as np
        import torch
        import torch.nn as nn
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from transformers import (
            AutoModelForSequenceClassification,
            AutoModelForTokenClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "缺少 PyTorch / Transformers / ONNX 依赖，请先安装：\n"
            "  pip install -r training/requirements.txt"
        ) from exc

    preset = PRESETS[args.preset]
    model_id = args.local_model.strip() or preset["model_id"]
    arch = preset["architecture"]
    max_len = args.max_length or preset["max_length"]
    radius = preset["window_radius"]
    batch_size = args.batch_size or preset["batch_size"]
    lr = args.lr or preset["lr"]

    device_desc = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Device] {device_desc}")

    videos = load_videos(DATA_PATH)
    # Stratified split by video (or locked val_ids for strict apples-to-apples comparison)
    rng = random.Random(args.seed)
    if args.val_ids and Path(args.val_ids).exists():
        locked_val = set(json.loads(Path(args.val_ids).read_text(encoding="utf-8")))
        val_vids = [v for v in videos if v["id"] in locked_val]
        train_vids = [v for v in videos if v["id"] not in locked_val]
        rng.shuffle(train_vids)
        train_pos = sum(1 for v in train_vids if sum(v["labels"]) > 0)
        train_neg = len(train_vids) - train_pos
        val_pos = sum(1 for v in val_vids if sum(v["labels"]) > 0)
        val_neg = len(val_vids) - val_pos
        print(
            f"[Config] preset={args.preset} ({model_id}) arch={arch} max_len={max_len} radius={radius} "
            f"LOCKED_VAL train_vids={len(train_vids)} (pos={train_pos}, neg={train_neg}) "
            f"val_vids={len(val_vids)} (pos={val_pos}, neg={val_neg})"
        )
    else:
        pos_vids = [v for v in videos if sum(v["labels"]) > 0]
        neg_vids = [v for v in videos if sum(v["labels"]) == 0]
        rng.shuffle(pos_vids)
        rng.shuffle(neg_vids)

        pos_split = max(1, int(len(pos_vids) * 0.85))
        neg_split = max(1, int(len(neg_vids) * 0.85))
        train_vids = pos_vids[:pos_split] + neg_vids[:neg_split]
        val_vids = pos_vids[pos_split:] + neg_vids[neg_split:]
        rng.shuffle(train_vids)

        print(
            f"[Config] preset={args.preset} ({model_id}) arch={arch} max_len={max_len} radius={radius} "
            f"train_vids={len(train_vids)} (pos={pos_split}, neg={neg_split}) "
            f"val_vids={len(val_vids)} (pos={len(pos_vids)-pos_split}, neg={len(neg_vids)-neg_split})"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else (tokenizer.bos_token_id or 2)
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else (tokenizer.eos_token_id or 1)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    if arch == "long-context-token-v1":
        danmaku_cache = load_danmaku_cache(DANMAKU_PATH) if args.multimodal else {}
        if args.multimodal:
            print(f"[Multimodal] Loaded danmaku cache for {len(danmaku_cache)} videos (modality dropout=30%)")

        def compute_cue_boundary_weights(
            cues: list[dict[str, Any]],
            ys: list[int],
            boundary_sec: float = 15.0,
            boundary_weight: float = 2.5,
        ) -> list[float]:
            if not args.sharp_boundaries:
                return [1.0] * len(cues)
            pos_spans = [(float(c["from"]), float(c["to"])) for c, y in zip(cues, ys) if y == 1]
            if not pos_spans:
                return [1.0] * len(cues)
            weights: list[float] = []
            for c, y in zip(cues, ys):
                if y == 1:
                    weights.append(1.0)
                    continue
                cf, ct = float(c["from"]), float(c["to"])
                near_edge = any((cf <= pe + boundary_sec and ct >= ps - boundary_sec) for ps, pe in pos_spans)
                weights.append(boundary_weight if near_edge else 1.0)
            return weights

        def chunk_cues(
            cues: list[dict[str, Any]],
            ys: list[int],
            overlap_cues: int,
            raw_cues: list[dict[str, Any]] | None = None,
        ) -> list[dict[str, Any]]:
            n = len(cues)
            cue_w = compute_cue_boundary_weights(cues, ys)
            encoded_cues = [
                (tokenizer.encode(c["content"], add_special_tokens=False), int(y), float(w))
                for c, y, w in zip(cues, ys, cue_w)
            ]
            encoded_raw = (
                [
                    (tokenizer.encode(c["content"], add_special_tokens=False), int(y), float(w))
                    for c, y, w in zip(raw_cues, ys, cue_w)
                ]
                if raw_cues is not None
                else None
            )
            out: list[dict[str, Any]] = []
            cursor = 0
            while cursor < n:
                cur_ids = [cls_id]
                cur_labels = [-100]
                cur_weights = [0.0]
                consumed = 0
                for idx in range(cursor, n):
                    piece_ids, y, w = encoded_cues[idx]
                    if not piece_ids:
                        consumed += 1
                        continue
                    if len(cur_ids) + len(piece_ids) + 2 > max_len:
                        if consumed == 0:
                            piece_ids = piece_ids[: max_len - 3]
                            cur_ids.extend(piece_ids)
                            cur_labels.extend([y] * len(piece_ids))
                            cur_weights.extend([w] * len(piece_ids))
                            cur_ids.append(sep_id)
                            cur_labels.append(-100)
                            cur_weights.append(0.0)
                            consumed += 1
                        break
                    cur_ids.extend(piece_ids)
                    cur_labels.extend([y] * len(piece_ids))
                    cur_weights.extend([w] * len(piece_ids))
                    cur_ids.append(sep_id)
                    cur_labels.append(-100)
                    cur_weights.append(0.0)
                    consumed += 1

                if len(cur_ids) > 2:
                    sample: dict[str, Any] = {
                        "input_ids": cur_ids,
                        "labels": cur_labels,
                        "token_weights": cur_weights,
                    }
                    if encoded_raw is not None:
                        sub_ids = [cls_id]
                        sub_labels = [-100]
                        sub_weights = [0.0]
                        for idx in range(cursor, cursor + consumed):
                            r_ids, ry, rw = encoded_raw[idx]
                            if not r_ids:
                                continue
                            if len(sub_ids) + len(r_ids) + 2 > max_len:
                                break
                            sub_ids.extend(r_ids)
                            sub_labels.extend([ry] * len(r_ids))
                            sub_weights.extend([rw] * len(r_ids))
                            sub_ids.append(sep_id)
                            sub_labels.append(-100)
                            sub_weights.append(0.0)
                        if len(sub_ids) > 2:
                            sample["sub_alt"] = {
                                "input_ids": sub_ids,
                                "labels": sub_labels,
                                "token_weights": sub_weights,
                            }
                    out.append(sample)
                if cursor + consumed >= n:
                    break
                cursor += max(1, consumed - overlap_cues)
            return out

        def build_short_crop_samples(vids: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            """
            Synthesize balanced short-video (90-210s) context crops from medium/long training videos
            so short-context videos get strong representation without leaking into val_vids.
            """
            short_pos: list[dict[str, Any]] = []
            short_neg: list[dict[str, Any]] = []
            for v in vids:
                dur = float(v.get("duration") or 0.0)
                cues = v["cues"]
                ys = v["labels"]
                if dur < 220 or len(cues) < 25:
                    continue
                pos_indices = [i for i, y in enumerate(ys) if y == 1]
                if pos_indices:
                    sp_start = float(cues[pos_indices[0]]["from"])
                    sp_end = float(cues[pos_indices[-1]]["to"])
                    pre_m = rng.uniform(22.0, 70.0)
                    post_m = rng.uniform(22.0, 70.0)
                    c_start = max(0.0, sp_start - pre_m)
                    c_end = min(dur, sp_end + post_m)
                    sub_c = [c for c in cues if float(c["to"]) >= c_start and float(c["from"]) <= c_end]
                    sub_y = [y for c, y in zip(cues, ys) if float(c["to"]) >= c_start and float(c["from"]) <= c_end]
                    if len(sub_c) >= 12 and sum(sub_y) >= 3:
                        short_pos.extend(chunk_cues(sub_c, sub_y, overlap_cues=12))
                else:
                    crop_len = rng.uniform(95.0, 210.0)
                    c_start = rng.uniform(0.0, max(1.0, dur - crop_len))
                    c_end = c_start + crop_len
                    sub_c = [c for c in cues if float(c["to"]) >= c_start and float(c["from"]) <= c_end]
                    sub_y = [0] * len(sub_c)
                    if len(sub_c) >= 12:
                        short_neg.extend(chunk_cues(sub_c, sub_y, overlap_cues=12))
            return short_pos, short_neg

        def build_long_samples(
            vids: list[dict[str, Any]],
            overlap_cues: int = 12,
            include_subtitle_dropout_pair: bool = False,
        ) -> list[dict[str, Any]]:
            samples: list[dict[str, Any]] = []
            for v in vids:
                cues = v["cues"]
                ys = v["labels"]
                dm = danmaku_cache.get(v["id"]) if args.multimodal else None
                mm_cues = (
                    enrich_cues_with_danmaku(cues, dm, float(v.get("duration") or 0.0))
                    if dm
                    else cues
                )
                samples.extend(
                    chunk_cues(
                        mm_cues,
                        ys,
                        overlap_cues,
                        raw_cues=cues if (include_subtitle_dropout_pair and dm) else None,
                    )
                )
            return samples

        raw_train_rows = build_long_samples(
            train_vids,
            overlap_cues=12,
            include_subtitle_dropout_pair=args.multimodal,
        )
        # Keep 100% of chunks containing sponsor tokens + balanced 1.2x clean chunks for fast, sharp training
        pos_chunks = [r for r in raw_train_rows if any(l == 1 for l in r["labels"])]
        neg_chunks = [r for r in raw_train_rows if not any(l == 1 for l in r["labels"])]
        keep_neg = min(len(neg_chunks), max(len(pos_chunks), int(len(pos_chunks) * 1.2)))
        train_rows = pos_chunks + rng.sample(neg_chunks, keep_neg)

        if args.sharp_boundaries:
            short_pos, short_neg = build_short_crop_samples(train_vids)
            keep_short_pos = rng.sample(short_pos, min(len(short_pos), 140))
            keep_short_neg = rng.sample(short_neg, min(len(short_neg), len(keep_short_pos)))
            train_rows.extend(keep_short_pos)
            train_rows.extend(keep_short_neg)
            print(
                f"[SharpBoundaries] Added short-crop augmentation: +{len(keep_short_pos)} pos, +{len(keep_short_neg)} neg crops (boundary_weight=2.5x within +-15s)"
            )

        rng.shuffle(train_rows)

        val_rows = build_long_samples(val_vids, overlap_cues=12, include_subtitle_dropout_pair=False)
        pos_total = sum(sum(1 for l in r["labels"] if l == 1) for r in train_rows)
        neg_total = sum(sum(1 for l in r["labels"] if l == 0) for r in train_rows)
        print(
            f"[LongContext] train_chunks={len(train_rows)} (pos={len(pos_chunks)}, neg={keep_neg}/{len(neg_chunks)}) "
            f"val_chunks={len(val_rows)} pos_toks={pos_total} neg_toks={neg_total}"
        )

        class TokenDataset(torch.utils.data.Dataset):
            def __init__(self, rows: list[dict[str, Any]], modality_dropout: float = 0.0) -> None:
                self.rows = rows
                self.modality_dropout = modality_dropout

            def __len__(self) -> int:
                return len(self.rows)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                r = self.rows[idx]
                if self.modality_dropout > 0 and "sub_alt" in r and random.random() < self.modality_dropout:
                    r = r["sub_alt"]
                item: dict[str, Any] = {
                    "input_ids": r["input_ids"],
                    "attention_mask": [1] * len(r["input_ids"]),
                    "labels": r["labels"],
                }
                if args.sharp_boundaries:
                    item["token_weights"] = r["token_weights"]
                return item

        def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
            max_b = max(len(x["input_ids"]) for x in batch)
            input_ids, attn_mask, labels, tok_weights = [], [], [], []
            for x in batch:
                pad_n = max_b - len(x["input_ids"])
                input_ids.append(x["input_ids"] + [pad_id] * pad_n)
                attn_mask.append(x["attention_mask"] + [0] * pad_n)
                labels.append(x["labels"] + [-100] * pad_n)
                if args.sharp_boundaries:
                    tok_weights.append(x["token_weights"] + [0.0] * pad_n)
            out_batch: dict[str, torch.Tensor] = {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
            if args.sharp_boundaries:
                out_batch["token_weights"] = torch.tensor(tok_weights, dtype=torch.float32)
            return out_batch

        train_ds = TokenDataset(train_rows, modality_dropout=0.30 if args.multimodal else 0.0)
        val_ds = TokenDataset(val_rows, modality_dropout=0.0)
        # Train with fast native SDPA (fused Metal/CUDA attention), then switch to eager on CPU for ONNX export.
        model = AutoModelForTokenClassification.from_pretrained(
            model_id,
            num_labels=2,
            attn_implementation="sdpa",
        )
        # Freeze embeddings + bottom 10 layers (preserve pretrained Chinese semantics, prevent small-data
        # overfitting, and speed up Apple M4 MPS backward pass by ~2.5x!).
        for name, param in model.named_parameters():
            if "embeddings" in name or any(f"layers.{i}." in name for i in range(10)):
                param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in model.parameters())
        print(f"[Freeze] Trainable params: {trainable/1e6:.1f}M / {total_p/1e6:.1f}M (top 12 layers + head)")
    else:
        # Build sequence classification dataset with smart hard-boundary negative subsampling on train,
        # and FULL un-subsampled cues on held-out validation videos!
        def build_seq_samples(
            vids: list[dict[str, Any]],
            subsample: bool,
        ) -> tuple[list[str], list[int]]:
            pos_texts: list[str] = []
            hard_neg_texts: list[str] = []
            easy_neg_texts: list[str] = []

            for v in vids:
                cues = v["cues"]
                labels = v["labels"]
                n = len(cues)
                # Mark cues within +/- 10 indices of any sponsor cue as hard boundary negatives
                near_sponsor = [False] * n
                for i, y in enumerate(labels):
                    if y == 1:
                        for j in range(max(0, i - 10), min(n, i + 11)):
                            near_sponsor[j] = True

                for i in range(n):
                    txt = format_cue_window(cues, i, radius)
                    if labels[i] == 1:
                        pos_texts.append(txt)
                    elif near_sponsor[i]:
                        hard_neg_texts.append(txt)
                    else:
                        easy_neg_texts.append(txt)

            if subsample:
                # Keep 100% of sponsor cues + 100% of hard boundary cues + sampled easy negatives
                target_total_neg = int(len(pos_texts) * args.neg_ratio)
                keep_easy = max(len(pos_texts) * 2, target_total_neg - len(hard_neg_texts))
                if len(easy_neg_texts) > keep_easy:
                    easy_neg_texts = rng.sample(easy_neg_texts, keep_easy)
                print(
                    f"[Subsample] train pos={len(pos_texts)}, hard_boundary_neg={len(hard_neg_texts)}, "
                    f"sampled_easy_neg={len(easy_neg_texts)}"
                )

            all_texts = pos_texts + hard_neg_texts + easy_neg_texts
            all_y = [1] * len(pos_texts) + [0] * (len(hard_neg_texts) + len(easy_neg_texts))
            pairs = list(zip(all_texts, all_y))
            if subsample:
                rng.shuffle(pairs)
            return [p[0] for p in pairs], [p[1] for p in pairs]

        train_texts, train_y = build_seq_samples(train_vids, subsample=True)
        val_texts, val_y = build_seq_samples(val_vids, subsample=False)
        pos_total = sum(train_y)
        neg_total = len(train_y) - pos_total

        print(f"[Tokenize] Encoding train={len(train_texts)} val={len(val_texts)} (full un-subsampled)...")
        train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=max_len)
        val_enc = tokenizer(val_texts, truncation=True, padding=True, max_length=max_len)

        class SeqDataset(torch.utils.data.Dataset):
            def __init__(self, enc: Any, ys: list[int]) -> None:
                self.enc = enc
                self.ys = ys

            def __len__(self) -> int:
                return len(self.ys)

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.enc.items()}
                item["labels"] = torch.tensor(self.ys[idx], dtype=torch.long)
                return item

        train_ds = SeqDataset(train_enc, train_y)
        val_ds = SeqDataset(val_enc, val_y)
        collate_fn = None
        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)

    max_pw = (1.85 if args.sharp_boundaries else 4.5) if arch == "long-context-token-v1" else 3.0
    pos_weight = min(max_pw, max(1.0, neg_total / max(pos_total, 1) * 0.4))
    print(f"[Stats] train pos={pos_total} neg={neg_total} class_weight=[1.0, {pos_weight:.2f}] sharp_boundaries={args.sharp_boundaries}")

    class WeightedTrainer(Trainer):
        def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
            labels = inputs.pop("labels")
            tok_w = inputs.pop("token_weights", None)
            outputs = model(**inputs)
            logits = outputs.logits
            if tok_w is not None:
                flat_logits = logits.view(-1, 2)
                flat_labels = labels.view(-1)
                flat_tw = tok_w.view(-1).to(device=logits.device, dtype=logits.dtype)
                per_tok_ce = nn.functional.cross_entropy(
                    flat_logits,
                    flat_labels,
                    ignore_index=-100,
                    reduction="none",
                )
                eff_w = torch.where(
                    flat_labels == 1,
                    torch.full_like(flat_tw, pos_weight),
                    torch.where(flat_labels == 0, flat_tw, torch.zeros_like(flat_tw)),
                )
                loss = (per_tok_ce * eff_w).sum() / eff_w.sum().clamp_min(1.0)
            else:
                weight = torch.tensor([1.0, pos_weight], device=logits.device, dtype=logits.dtype)
                loss_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-100)
                loss = loss_fn(logits.view(-1, 2), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1).reshape(-1)
        flat_labels = labels.reshape(-1)
        mask = flat_labels != -100
        preds = preds[mask]
        flat_labels = flat_labels[mask]
        tp = float(np.sum((preds == 1) & (flat_labels == 1)))
        fp = float(np.sum((preds == 1) & (flat_labels == 0)))
        fn = float(np.sum((preds == 0) & (flat_labels == 1)))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)
        return {"precision": prec, "recall": rec, "f1": f1}

    use_bf16 = arch == "long-context-token-v1" and (torch.backends.mps.is_available() or torch.cuda.is_available())
    suffix = "-sharp" if args.sharp_boundaries else ("-mm" if args.multimodal else "")
    ckpt_name = f"{args.preset}{suffix}"
    ckpt_dir = ROOT_DIR / "training" / "checkpoints" / ckpt_name
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": max(batch_size, 4 if arch == "long-context-token-v1" else 64),
        "gradient_accumulation_steps": int(preset.get("grad_accum", 1)),
        "learning_rate": lr,
        "weight_decay": 0.01,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "logging_steps": 40,
        "report_to": "none",
        "fp16": torch.cuda.is_available() and not use_bf16,
        "bf16": use_bf16,
        "dataloader_pin_memory": torch.cuda.is_available(),
        "remove_unused_columns": False if args.sharp_boundaries else True,
    }
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = 0.1
    training_args = TrainingArguments(**ta_kwargs)

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    eval_res = trainer.evaluate()
    print(f"[Eval] Final best cue-level metrics on {len(val_vids)} held-out videos: {eval_res}")

    # Save held-out video IDs so we can run end-to-end JS ONNX Runtime Web evaluation on them!
    val_ids_path = ROOT_DIR / "training" / "data" / "val_video_ids.json"
    val_ids_path.write_text(json.dumps([v["id"] for v in val_vids], indent=2), encoding="utf-8")

    # Export to ONNX + Quantization (Q4 MatMulNBits for WebGPU/native/WASM, or INT8 dynamic)
    quant_mode = ("q4" if args.preset == "mmbert-small" else "int8") if args.quant == "auto" else args.quant
    onnx_file = (
        preset["onnx_file"].replace("-int8.onnx", "-q4.onnx")
        if quant_mode == "q4"
        else preset["onnx_file"]
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = MODELS_DIR / f"{args.preset}-fp32.onnx"
    out_path = MODELS_DIR / onnx_file

    model.eval().cpu()
    if arch == "long-context-token-v1":
        # Reload weights into an FP32 eager-attention copy for 100% clean Opset-17 ONNX tracing
        export_model = AutoModelForTokenClassification.from_pretrained(
            model_id,
            num_labels=2,
            attn_implementation="eager",
        )
        export_model.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
        export_model.eval().cpu()
        model = export_model

    export_extra: dict[str, Any] = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_extra["dynamo"] = False

    if arch == "long-context-token-v1":
        dummy_len = min(128, max_len)
        dummy_ids = torch.ones((1, dummy_len), dtype=torch.long)
        dummy_mask = torch.ones((1, dummy_len), dtype=torch.long)
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "logits": {0: "batch", 1: "seq_len"},
            },
            opset_version=17,
            **export_extra,
        )
    else:
        dummy = tokenizer(
            "感谢金主爸爸赞助本期视频",
            return_tensors="pt",
            padding="max_length",
            max_length=max_len,
        )
        has_tti = "token_type_ids" in dummy
        inputs_tuple = (
            (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
            if has_tti
            else (dummy["input_ids"], dummy["attention_mask"])
        )
        in_names = (
            ["input_ids", "attention_mask", "token_type_ids"]
            if has_tti
            else ["input_ids", "attention_mask"]
        )
        dyn_axes = {name: {0: "batch", 1: "seq_len"} for name in in_names}
        dyn_axes["logits"] = {0: "batch"}
        torch.onnx.export(
            model,
            inputs_tuple,
            str(fp32_path),
            input_names=in_names,
            output_names=["logits"],
            dynamic_axes=dyn_axes,
            opset_version=17,
            **export_extra,
        )

    if quant_mode == "q4":
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        quantizer = MatMulNBitsQuantizer(
            model=str(fp32_path),
            block_size=32,
            is_symmetric=False,
            accuracy_level=4,
            nodes_to_exclude=["/classifier/MatMul", "/classifier/Gemm"],
            bits=4,
            op_types_to_quantize=("MatMul", "Gather"),
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(out_path), use_external_data_format=False)
    else:
        quantize_dynamic(
            str(fp32_path),
            str(out_path),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            nodes_to_exclude=["/classifier/MatMul", "/classifier/Gemm"],
        )
    fp32_path.unlink(missing_ok=True)

    quant_tag = "Q4" if quant_mode == "q4" else "INT8"
    base_display = preset["display_name"].replace("-INT8", f"-{quant_tag}")
    if arch == "long-context-token-v1":
        if args.multimodal:
            model_name = f"mmBERT-Sponsor-Multimodal-{quant_tag}"
        elif args.sharp_boundaries:
            model_name = f"mmBERT-Sponsor-Sharp-{quant_tag}"
        else:
            model_name = base_display
    else:
        model_name = base_display

    manifest: dict[str, Any] = {
        "name": model_name,
        "version": "2.4.0" if quant_mode == "q4" else ("2.1.0" if args.multimodal else "2.0.0"),
        "architecture": arch,
        "onnxFile": onnx_file,
        "maxLength": max_len,
        "windowRadius": radius,
        "enterThreshold": 0.70 if arch == "long-context-token-v1" else 0.65,
        "stayThreshold": (0.68 if quant_mode == "q4" else 0.58) if arch == "long-context-token-v1" else 0.45,
        "multimodalDanmaku": bool(args.multimodal and arch == "long-context-token-v1"),
    }

    if preset["uses_tokenizer_json"]:
        tokenizer.save_pretrained(str(MODELS_DIR / "_tok_tmp"))
        tok_src = MODELS_DIR / "_tok_tmp" / "tokenizer.json"
        tok_dst = MODELS_DIR / "tokenizer.json"
        if tok_src.exists():
            tok_dst.write_bytes(tok_src.read_bytes())
            manifest["tokenizerFile"] = "tokenizer.json"
        for p in (MODELS_DIR / "_tok_tmp").glob("*"):
            p.unlink(missing_ok=True)
        (MODELS_DIR / "_tok_tmp").rmdir()
    else:
        vocab_dst = MODELS_DIR / "vocab.txt"
        vocab_dict = tokenizer.get_vocab()
        ordered_tokens = [tok for tok, _ in sorted(vocab_dict.items(), key=lambda kv: kv[1])]
        vocab_dst.write_text("\n".join(ordered_tokens) + "\n", encoding="utf-8")
        manifest["vocabFile"] = "vocab.txt"

    manifest_path = MODELS_DIR / "model-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n[Ready!] 导出完成: {out_path} ({size_mb:.1f} MB)")
    print("现在运行 `npm run build` 并在 chrome://extensions/ 刷新插件，即可启用最新端侧模型！")


if __name__ == "__main__":
    main()
