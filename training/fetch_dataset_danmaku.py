#!/usr/bin/env python3
"""
Fetch public Bilibili danmaku XML for every video in training/data/bsb_dataset.jsonl
(no login cookies required) and save a compact per-video danmaku cache to
training/data/bsb_danmaku.jsonl so multimodal mmBERT training can align subtitles
with real viewer reactions.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import html
import json
import re
import ssl
import time
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "training" / "data" / "bsb_dataset.jsonl"
OUT_PATH = ROOT / "training" / "data" / "bsb_danmaku.jsonl"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
}

SSL_CTX = ssl.create_default_context(
    cafile="/etc/ssl/cert.pem" if Path("/etc/ssl/cert.pem").exists() else None
)

DM_RE = re.compile(r'<d\s+p="([^"]+)">([\s\S]*?)</d>')


def http_get(url: str, timeout: float = 12.0) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
        raw = resp.read()
        enc = (resp.headers.get("Content-Encoding") or "").lower()
        if enc == "gzip" or raw[:2] == b"\x1f\x8b":
            return gzip.decompress(raw)
        if enc == "deflate":
            try:
                return zlib.decompress(raw, -zlib.MAX_WBITS)
            except zlib.error:
                return zlib.decompress(raw)
        # Bilibili comment XML is often raw deflate without header
        if url.endswith(".xml") and not raw.lstrip().startswith(b"<"):
            try:
                return zlib.decompress(raw, -zlib.MAX_WBITS)
            except zlib.error:
                try:
                    return zlib.decompress(raw)
                except zlib.error:
                    pass
        return raw


def parse_danmaku(xml_text: str) -> list[list]:
    items: list[list] = []
    for m in DM_RE.finditer(xml_text):
        p_parts = m.group(1).split(",")
        try:
            t = round(float(p_parts[0]), 2)
        except (ValueError, IndexError):
            continue
        text = html.unescape(m.group(2)).strip()
        if not text:
            continue
        items.append([t, text])
    items.sort(key=lambda x: x[0])
    return items


def fetch_one(bvid: str) -> tuple[str, list[list], str | None]:
    for attempt in range(2):
        try:
            view_raw = http_get(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
            view = json.loads(view_raw.decode("utf-8", errors="ignore"))
            cid = (view.get("data") or {}).get("cid")
            if not cid:
                return bvid, [], f"no cid (code={view.get('code')})"
            dm_raw = http_get(f"https://comment.bilibili.com/{cid}.xml")
            xml_text = dm_raw.decode("utf-8", errors="ignore")
            items = parse_danmaku(xml_text)
            return bvid, items, None
        except Exception as e:
            if attempt == 0:
                time.sleep(0.5)
            else:
                return bvid, [], str(e)
    return bvid, [], "unknown"


def main() -> None:
    existing: dict[str, list[list]] = {}
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            existing[obj["id"]] = obj["danmaku"]

    rows = [json.loads(l) for l in DATASET_PATH.read_text("utf-8").splitlines() if l.strip()]
    todo = [r["id"] for r in rows if r["id"] not in existing]
    print(f"Total videos: {len(rows)}, cached: {len(existing)}, to fetch: {len(todo)}")

    ok = 0
    failed = 0
    if todo:
        with OUT_PATH.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futs = {pool.submit(fetch_one, bvid): bvid for bvid in todo}
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    bvid, items, err = fut.result()
                    if err:
                        failed += 1
                    else:
                        ok += 1
                        fout.write(json.dumps({"id": bvid, "danmaku": items}, ensure_ascii=False) + "\n")
                        fout.flush()
                    if idx % 30 == 0 or idx == len(todo):
                        print(f"  progress: {idx}/{len(todo)} (ok={ok}, failed={failed})", flush=True)

    print(f"Done. Newly fetched ok={ok}, failed={failed}. Cache -> {OUT_PATH}")


if __name__ == "__main__":
    main()
