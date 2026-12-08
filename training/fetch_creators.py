#!/usr/bin/env python3
"""Fetch public Bilibili creator (owner.mid / owner.name / tname) for the 333 dataset videos
so our held-out benchmark can report Seen-Creator vs Unseen-Creator generalization explicitly."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import ssl
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "training" / "data" / "bsb_dataset.jsonl"
OUT_PATH = ROOT / "training" / "data" / "bsb_creators.json"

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


def fetch_creator(bvid: str) -> tuple[str, dict | None]:
    try:
        req = urllib.request.Request(
            f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}",
            headers=HEADERS,
        )
        with urllib.request.urlopen(req, timeout=10.0, context=SSL_CTX) as resp:
            raw = resp.read()
            if (resp.headers.get("Content-Encoding") or "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
        data = (json.loads(raw.decode("utf-8", errors="ignore")).get("data")) or {}
        owner = data.get("owner") or {}
        if not owner.get("mid"):
            return bvid, None
        return bvid, {
            "mid": int(owner["mid"]),
            "name": str(owner.get("name") or ""),
            "tname": str(data.get("tname") or ""),
        }
    except Exception:
        return bvid, None


def main() -> None:
    existing = json.loads(OUT_PATH.read_text("utf-8")) if OUT_PATH.exists() else {}
    rows = [json.loads(l) for l in DATA_PATH.read_text("utf-8").splitlines() if l.strip()]
    todo = [r["id"] for r in rows if r["id"] not in existing]
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for bvid, info in pool.map(fetch_creator, todo):
                if info:
                    existing[bvid] = info
        OUT_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Creators cached: {len(existing)}/{len(rows)} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
