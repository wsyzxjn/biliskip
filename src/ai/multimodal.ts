import type { DanmakuItem, SubtitleCue } from '../types/index.ts';

const WIN_SEC = 60;
const SLOT_SEC = 6;
const MIN_DANMAKU_COUNT = 15;
const MIN_BURST_SCORE = 0.35;
const MAX_DM_CHARS = 18;

/**
 * Extracts unique character bigrams from a danmaku string (lowercased, letters/digits/colons only).
 * Purely statistical — zero hardcoded keywords.
 */
export function extractTextBigrams(text: string): string[] {
  const clean = text.toLowerCase().replace(/[^\p{L}\p{N}:：]/gu, '');
  if (clean.length < 2) return [];
  const seen = new Set<string>();
  for (let i = 0; i < clean.length - 1; i++) {
    seen.add(clean.slice(i, i + 2));
  }
  return Array.from(seen);
}

/**
 * Pure information-theoretic local-burstiness danmaku selector.
 *
 * For each 6-second subtitle slot, selects at most one high-burstiness viewer danmaku
 * whose character bigrams concentrate locally around that segment (3-bin 180s neighborhood)
 * relative to the rest of the video. This surfaces sudden topic shifts, brand mentions,
 * viewer callouts, and numeric airdrop coordinates without a single hardcoded keyword list,
 * while filtering out video-wide generic spam ("666", "哈哈", "？").
 */
export function enrichCuesWithDanmaku(
  cues: SubtitleCue[],
  danmaku: DanmakuItem[] | undefined,
  duration: number,
): SubtitleCue[] {
  if (!danmaku || danmaku.length < MIN_DANMAKU_COUNT || cues.length === 0) {
    return cues;
  }

  let maxTime = Math.max(duration, 1);
  for (const d of danmaku) {
    if (d.time > maxTime) maxTime = d.time;
  }
  const nWin = Math.max(1, Math.ceil((maxTime + 1) / WIN_SEC));

  const globalDf = new Map<string, number>();
  const winDf: Array<Map<string, number>> = Array.from({ length: nWin }, () => new Map());

  const parsed: Array<{ time: number; text: string; bgs: string[]; win: number }> = [];
  for (const d of danmaku) {
    const trimmed = d.text.trim();
    if (!trimmed) continue;
    const bgs = extractTextBigrams(trimmed);
    const win = Math.min(nWin - 1, Math.max(0, Math.floor(d.time / WIN_SEC)));
    for (const bg of bgs) {
      globalDf.set(bg, (globalDf.get(bg) ?? 0) + 1);
      winDf[win].set(bg, (winDf[win].get(bg) ?? 0) + 1);
    }
    if (trimmed.length >= 3 && trimmed.length <= 28 && bgs.length > 0) {
      parsed.push({ time: d.time, text: trimmed, bgs, win });
    }
  }

  if (parsed.length === 0) return cues;

  // Score each candidate danmaku by localized bigram concentration in [w-1, w, w+1].
  const scored: Array<{ time: number; text: string; score: number }> = [];
  for (const item of parsed) {
    let sum = 0;
    const w = item.win;
    for (const bg of item.bgs) {
      const local =
        (winDf[w].get(bg) ?? 0) +
        (w > 0 ? (winDf[w - 1].get(bg) ?? 0) : 0) +
        (w + 1 < nWin ? (winDf[w + 1].get(bg) ?? 0) : 0);
      if (local >= 2) {
        const glob = globalDf.get(bg) ?? local;
        sum += Math.log2(1 + local) * (local / glob);
      }
    }
    const score = sum / Math.sqrt(item.bgs.length);
    if (score >= MIN_BURST_SCORE) {
      scored.push({ time: item.time, text: item.text, score });
    }
  }

  if (scored.length === 0) return cues;
  scored.sort((a, b) => a.time - b.time);

  // Two-pointer assignment: at most 1 compact danmaku per 6-second slot to preserve token budget.
  const enriched: SubtitleCue[] = new Array(cues.length);
  const recentTexts = new Map<string, number>();
  let lastSlot = -1;
  let dmPtr = 0;

  for (let i = 0; i < cues.length; i++) {
    const cue = cues[i];
    const slot = Math.floor(cue.from / SLOT_SEC);
    if (slot === lastSlot) {
      enriched[i] = cue;
      continue;
    }

    const winStart = cue.from - 1;
    const winEnd = cue.from + 5;
    while (dmPtr < scored.length && scored[dmPtr].time < winStart) {
      dmPtr++;
    }

    let best: { time: number; text: string; score: number } | null = null;
    for (let j = dmPtr; j < scored.length && scored[j].time <= winEnd; j++) {
      const cand = scored[j];
      const normKey = cand.text.toLowerCase().replace(/\s+/g, '');
      const prevTime = recentTexts.get(normKey);
      if (prevTime !== undefined && cand.time - prevTime < 18) continue;
      if (!best || cand.score > best.score) {
        best = cand;
      }
    }

    if (best) {
      lastSlot = slot;
      const normKey = best.text.toLowerCase().replace(/\s+/g, '');
      recentTexts.set(normKey, best.time);
      const snippet =
        best.text.length > MAX_DM_CHARS ? best.text.slice(0, MAX_DM_CHARS) : best.text;
      enriched[i] = {
        ...cue,
        content: `${cue.content} [弹幕:${snippet}]`,
      };
    } else {
      enriched[i] = cue;
    }
  }

  return enriched;
}
