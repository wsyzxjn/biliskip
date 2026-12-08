#!/usr/bin/env python3
"""
Auto-discover & harvest real Bilibili sponsor-labeled subtitle datasets from
BilibiliSponsorBlock (BSB) + Bilibili AI subtitles into `training/data/bsb_dataset.jsonl`.

Examples:
  # 1. Dry-run to test auto-discovery & BSB hit rate (no Cookie needed):
  python3 training/collect_bsb_data.py --auto --target 20 --dry-run

  # 2. Harvest 200 real labeled videos (70% with sponsors, 30% clean negatives):
  export BILI_SESSDATA="<your_SESSDATA_cookie_from_bilibili>"
  python3 training/collect_bsb_data.py --auto --target 200

  # 3. Also crawl specific UP主 MIDs or explicit BV IDs:
  python3 training/collect_bsb_data.py --mids 23947287 946974 --bvids BV1sc411g7gK

Note: Cookie stays strictly on your local machine to fetch Bilibili's subtitle API.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

OUT_PATH = Path(__file__).resolve().parent / "data" / "bsb_dataset.jsonl"

MIXIN_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
    33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40,
    61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11,
    36, 20, 34, 44, 52,
]

# Bilibili ranking partition IDs rich in narrated videos & sponsor reads:
# 0=全站, 36=知识, 188=科技, 4=游戏, 160=生活, 181=影视, 211=美食, 223=汽车
AUTO_RANKING_RIDS = [0, 36, 188, 181, 4, 160, 211, 223]


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for ca_path in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if os.path.exists(ca_path):
            return ssl.create_default_context(cafile=ca_path)
    return ssl.create_default_context()


SSL_CTX = _build_ssl_context()


def http_get_json(url: str, cookie: str = "") -> Any:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.bilibili.com/",
    }
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15, context=SSL_CTX) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_wbi_mixin(cookie: str) -> str:
    nav = http_get_json("https://api.bilibili.com/x/web-interface/nav", cookie)
    img = nav["data"]["wbi_img"]["img_url"].rsplit("/", 1)[-1].split(".")[0]
    sub = nav["data"]["wbi_img"]["sub_url"].rsplit("/", 1)[-1].split(".")[0]
    raw = img + sub
    return "".join(raw[i] for i in MIXIN_TAB)[:32]


def sign_wbi(params: dict[str, Any], mixin: str) -> str:
    merged = {**params, "wts": int(time.time())}
    query = "&".join(
        f"{urllib.parse.quote(str(k), safe='')}={urllib.parse.quote(str(merged[k]), safe='')}"
        for k in sorted(merged.keys())
    )
    w_rid = hashlib.md5((query + mixin).encode("utf-8")).hexdigest()
    return f"{query}&w_rid={w_rid}"


DANMAKU_AD_RE = re.compile(
    r"(恰饭|商业|商单|广子|跳过|右滑|指挥部|蓝链|金主|广告|软广|丝滑|防不胜防|这都能转|米饭|干饭|猝不及防|图穷匕见|熟悉的味道|虽迟但到)"
)
DANMAKU_AIRDROP_KW_RE = re.compile(r"(空降|空投|跳伞|跳楼|跳转|指路|跳过|右滑|坐标|正片|结束|直达)")
DANMAKU_LANDING_RE = re.compile(r"(感谢指挥|感谢空降|感谢指路|空降成功|谢谢.*指挥|右按|感谢.*爷|感谢.*哥|感谢.*姐)")
DANMAKU_TS_RE = re.compile(r"(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?|\d{1,2}分\d{1,2}秒?)")
DANMAKU_BARE_TS_RE = re.compile(r"^\s*(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?)\s*$")
DM_TAG_RE = re.compile(r'<d\s+p="([^"]+)">([\s\S]*?)</d>')


def parse_ts_sec(raw: str) -> float | None:
    s = raw.strip().replace("：", ":")
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$", s)
    if m:
        if m.group(3) is not None:
            h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if mi < 60 and se < 60:
                return float(h * 3600 + mi * 60 + se)
        else:
            mi, se = int(m.group(1)), int(m.group(2))
            if se < 60:
                return float(mi * 60 + se)
        return None
    m2 = re.match(r"^(\d{1,2})分(\d{1,2})秒?$", s)
    if m2:
        mi, se = int(m2.group(1)), int(m2.group(2))
        if se < 60:
            return float(mi * 60 + se)
    return None


def extract_high_precision_danmaku_sponsors(
    cid: int, duration: float, min_votes: int = 4
) -> list[tuple[float, float]]:
    """
    Zero-external-server Teacher: harvests high-confidence [start, end] sponsor intervals
    directly from Bilibili's own '空降指挥部' danmaku consensus!
    Used to self-distill a subtitle-only neural model that works on brand-new 0-danmaku videos.
    """
    try:
        req = urllib.request.Request(
            f"https://comment.bilibili.com/{cid}.xml",
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.bilibili.com/",
                "Accept-Encoding": "gzip, deflate",
            },
        )
        with urllib.request.urlopen(req, timeout=12, context=SSL_CTX) as resp:
            raw = resp.read()
            enc = (resp.headers.get("Content-Encoding") or "").lower()
            if enc == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            elif enc == "deflate":
                try:
                    raw = zlib.decompress(raw, -zlib.MAX_WBITS)
                except zlib.error:
                    raw = zlib.decompress(raw)
            xml = raw.decode("utf-8", errors="ignore")
    except Exception:
        return []

    danmaku: list[tuple[float, str]] = []
    for m in DM_TAG_RE.finditer(xml):
        parts = m.group(1).split(",")
        try:
            t = float(parts[0])
        except ValueError:
            continue
        text = m.group(2).strip()
        if text:
            danmaku.append((t, text))
    danmaku.sort(key=lambda x: x[0])

    votes: list[tuple[float, float, bool]] = []
    for t, text in danmaku:
        has_kw = bool(DANMAKU_AIRDROP_KW_RE.search(text))
        bare = None if has_kw else DANMAKU_BARE_TS_RE.match(text)
        if not has_kw and not bare:
            continue
        ts_m = bare or DANMAKU_TS_RE.search(text)
        if not ts_m:
            continue
        target = parse_ts_sec(ts_m.group(1))
        if target is None or (duration > 0 and target > duration + 2):
            continue
        delta = target - t
        if delta < 15 or delta > 240:
            continue
        if t < 15 and delta > 120:
            continue
        votes.append((t, target, has_kw))

    if len(votes) < min_votes:
        return []

    votes.sort(key=lambda x: x[1])
    clusters: list[list[tuple[float, float, bool]]] = []
    for v in votes:
        if clusters and v[1] - clusters[-1][-1][1] <= 5.0:
            clusters[-1].append(v)
        else:
            clusters.append([v])

    results: list[tuple[float, float]] = []
    for cl in clusters:
        kw_cnt = sum(1 for v in cl if v[2])
        if len(cl) < min_votes or kw_cnt < 2:
            continue
        targets = sorted(v[1] for v in cl)
        end = targets[len(targets) // 2]

        froms = sorted(v[0] for v in cl)
        min_burst = max(2, min(6, int(len(froms) * 0.2 + 0.99)))
        start = froms[0]
        for k in range(len(froms)):
            cnt = 1
            for j in range(k + 1, len(froms)):
                if froms[j] - froms[k] <= 5.0:
                    cnt += 1
                else:
                    break
            if cnt >= min_burst:
                start = froms[k]
                break

        # Refine start with explicit ad-start danmaku right before burst
        for t, text in danmaku:
            if start - 2.5 <= t <= start + 1.0 and DANMAKU_AD_RE.search(text):
                start = min(start, t)
                break

        if end - start >= 15:
            results.append((round(start, 1), round(end, 1)))
    return results


def fetch_bsb_segments(bvid: str, bsb_base_url: str = "", cid: int = 0) -> list[tuple[float, float]]:
    if not bsb_base_url:
        return []
    url = f"{bsb_base_url.rstrip('/')}/skipSegments?videoID={urllib.parse.quote(bvid)}&category=sponsor"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "BiliSkipAI-Dataset/1.0",
                "origin": "https://www.bilibili.com",
                "x-ext-version": "0.5.0",
            },
        )
        with urllib.request.urlopen(req, timeout=8, context=SSL_CTX) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, list):
            return []
        raw: list[tuple[float, float]] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            if entry.get("actionType") and entry.get("actionType") != "skip":
                continue
            if isinstance(entry.get("votes"), (int, float)) and entry["votes"] < 0:
                continue
            if cid and entry.get("cid") and str(entry["cid"]).isdigit() and int(entry["cid"]) != cid:
                continue
            seg = entry.get("segment")
            if isinstance(seg, list) and len(seg) == 2 and float(seg[1]) > float(seg[0]) + 6:
                raw.append((round(float(seg[0]), 1), round(float(seg[1]), 1)))
        raw.sort(key=lambda x: x[0])
        merged: list[tuple[float, float]] = []
        for s, e in raw:
            if merged and s <= merged[-1][1] + 4.0:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        return merged
    except Exception:
        return []


def discover_popular_bvids(max_pages: int = 8, cookie: str = "") -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    # 1. Popular feed pages
    for pn in range(1, max_pages + 1):
        try:
            res = http_get_json(
                f"https://api.bilibili.com/x/web-interface/popular?ps=40&pn={pn}", cookie
            )
            items = res.get("data", {}).get("list", [])
            if not items:
                break
            for item in items:
                bvid = item.get("bvid")
                dur = int(item.get("duration") or 0)
                if bvid and bvid not in seen and 120 <= dur <= 3600:
                    seen.add(bvid)
                    found.append(bvid)
        except Exception:
            break
        time.sleep(0.25)

    # 2. Partition rankings
    for rid in AUTO_RANKING_RIDS:
        try:
            res = http_get_json(
                f"https://api.bilibili.com/x/web-interface/ranking/v2?rid={rid}&type=all",
                cookie,
            )
            items = res.get("data", {}).get("list", [])
            for item in items:
                bvid = item.get("bvid")
                dur = int(item.get("duration") or 0)
                if bvid and bvid not in seen and 120 <= dur <= 3600:
                    seen.add(bvid)
                    found.append(bvid)
        except Exception:
            continue
        time.sleep(0.25)

    return found


def discover_up_bvids(mid: int, mixin: str, cookie: str, max_pages: int = 3) -> list[str]:
    found: list[str] = []
    for pn in range(1, max_pages + 1):
        try:
            signed = sign_wbi({"mid": mid, "ps": 30, "pn": pn}, mixin)
            res = http_get_json(
                f"https://api.bilibili.com/x/space/wbi/arc/search?{signed}", cookie
            )
            vlist = res.get("data", {}).get("list", {}).get("vlist", [])
            if not vlist:
                break
            for v in vlist:
                if v.get("bvid"):
                    found.append(v["bvid"])
        except Exception:
            break
        time.sleep(0.5)
    return found


def load_existing_ids() -> set[str]:
    if not OUT_PATH.exists():
        return set()
    ids: set[str] = set()
    with OUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                continue
    return ids


def fetch_subtitles_and_build_row(
    bvid: str,
    sponsor_ranges: list[tuple[float, float]],
    mixin: str,
    cookie: str,
) -> dict[str, Any] | None:
    view = http_get_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}", cookie)
    if view.get("code") != 0 or not view.get("data"):
        return None
    data = view["data"]
    cid = data["cid"]
    duration = float(data["duration"])
    title = str(data.get("title", ""))

    signed = sign_wbi({"bvid": bvid, "cid": cid}, mixin)
    player = http_get_json(f"https://api.bilibili.com/x/player/wbi/v2?{signed}", cookie)
    subs = player.get("data", {}).get("subtitle", {}).get("subtitles", [])
    chosen = (
        next((s for s in subs if s.get("lan") == "zh-CN" and s.get("subtitle_url")), None)
        or next((s for s in subs if s.get("lan") == "ai-zh" and s.get("subtitle_url")), None)
        or next((s for s in subs if str(s.get("lan", "")).startswith("zh") and s.get("subtitle_url")), None)
    )
    if not chosen:
        return None

    sub_url = chosen["subtitle_url"]
    if sub_url.startswith("//"):
        sub_url = "https:" + sub_url
    body = http_get_json(sub_url).get("body", [])
    cues = [
        {"from": float(x["from"]), "to": float(x["to"]), "content": str(x["content"]).strip()}
        for x in body
        if str(x.get("content", "")).strip()
    ]
    if len(cues) < 8:
        return None

    labels = []
    for c in cues:
        mid = (c["from"] + c["to"]) / 2.0
        is_ad = any(s <= mid <= e for s, e in sponsor_ranges)
        labels.append(1 if is_ad else 0)

    return {
        "id": bvid,
        "title": title,
        "duration": duration,
        "sponsor_ranges": sponsor_ranges,
        "cues": cues,
        "labels": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest BSB-labeled Bilibili subtitle dataset")
    parser.add_argument("--auto", action="store_true", help="Auto-discover from Bilibili popular & rankings")
    parser.add_argument("--target", type=int, default=150, help="Target number of new videos to collect")
    parser.add_argument("--neg-ratio", type=float, default=0.3, help="Fraction of clean non-sponsor videos (0..0.5)")
    parser.add_argument("--mids", nargs="*", type=int, default=[], help="UP主 MIDs to crawl")
    parser.add_argument("--bvids", nargs="*", default=[], help="Explicit BV IDs to collect")
    parser.add_argument("--delay", type=float, default=0.9, help="Delay between requests in seconds")
    parser.add_argument(
        "--bsb-url",
        default="https://bsb.prts.cc/api",
        help="Community SponsorBlock API base URL (pass '' to use danmaku-only mode)",
    )
    parser.add_argument("--min-votes", type=int, default=4, help="Min danmaku airdrop votes to trust as label")
    parser.add_argument("--dry-run", action="store_true", help="Only inspect candidate BV IDs & teacher labels")
    args = parser.parse_args()

    if not args.auto and not args.mids and not args.bvids:
        parser.print_help()
        sys.exit(1)

    sessdata = os.environ.get("BILI_SESSDATA", "").strip()
    cookie = f"SESSDATA={sessdata}" if sessdata else ""
    if not sessdata and not args.dry_run:
        print(
            "[Warn] BILI_SESSDATA 未设置！B站 AI 字幕接口通常需要登录态 Cookie，否则字幕会返回空。\n"
            "       用法: export BILI_SESSDATA='你的SESSDATA' && python3 training/collect_bsb_data.py --auto\n"
        )

    mixin = get_wbi_mixin(cookie)
    existing = load_existing_ids()
    print(f"[Init] Existing dataset videos: {len(existing)}")

    candidates: list[str] = []
    seen = set(existing)

    for bv in args.bvids:
        if bv not in seen:
            seen.add(bv)
            candidates.append(bv)

    for mid in args.mids:
        print(f"[Discover] Crawling UP mid={mid}...")
        for bv in discover_up_bvids(mid, mixin, cookie):
            if bv not in seen:
                seen.add(bv)
                candidates.append(bv)

    if args.auto:
        print("[Discover] Scanning Bilibili popular & partition rankings...")
        for bv in discover_popular_bvids(max_pages=8, cookie=cookie):
            if bv not in seen:
                seen.add(bv)
                candidates.append(bv)

    print(f"[Discover] Total candidate new videos: {len(candidates)}")

    target_pos = max(1, int(args.target * (1.0 - args.neg_ratio)))
    target_neg = max(0, args.target - target_pos)
    got_pos = 0
    got_neg = 0

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_file = None if args.dry_run else OUT_PATH.open("a", encoding="utf-8")

    try:
        for idx, bvid in enumerate(candidates, 1):
            if got_pos >= target_pos and got_neg >= target_neg:
                break

            try:
                view = http_get_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}", cookie)
                if view.get("code") != 0 or not view.get("data"):
                    continue
                vdata = view["data"]
                cid = int(vdata["cid"])
                duration = float(vdata["duration"])
                title = str(vdata.get("title", ""))
            except Exception:
                continue

            sponsor_ranges = fetch_bsb_segments(bvid, args.bsb_url, cid)
            label_source = "BSB-COMMUNITY"
            if not sponsor_ranges:
                sponsor_ranges = extract_high_precision_danmaku_sponsors(cid, duration, args.min_votes)
                label_source = "DANMAKU-TEACHER"

            is_pos = len(sponsor_ranges) > 0

            if is_pos and got_pos >= target_pos:
                continue
            if not is_pos and got_neg >= target_neg:
                continue

            if args.dry_run:
                tag = f"SPONSOR[{label_source}] {sponsor_ranges}" if is_pos else "CLEAN"
                print(f"  [{idx}/{len(candidates)}] {bvid} ({title[:24]}) -> {tag}", flush=True)
                if is_pos:
                    got_pos += 1
                else:
                    got_neg += 1
                time.sleep(min(0.25, args.delay))
                continue

            try:
                row = fetch_subtitles_and_build_row(bvid, sponsor_ranges, mixin, cookie)
            except Exception as exc:
                print(f"  [err] {bvid}: {exc}", flush=True)
                time.sleep(args.delay)
                continue

            if not row:
                print(f"  [skip] {bvid}: no Chinese subtitles available", flush=True)
                time.sleep(args.delay)
                continue

            assert out_file is not None
            out_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_file.flush()
            if is_pos:
                got_pos += 1
            else:
                got_neg += 1

            print(
                f"  [saved pos={got_pos}/{target_pos} neg={got_neg}/{target_neg}] "
                f"{bvid} [{label_source}] cues={len(row['cues'])} ad_cues={sum(row['labels'])} | {row['title'][:32]}",
                flush=True,
            )
            time.sleep(args.delay)
    finally:
        if out_file:
            out_file.close()

    print(f"[Done] Collected pos={got_pos}, neg={got_neg} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
