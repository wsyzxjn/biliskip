import {
  detectDanmakuSpikes,
  detectSubtitleSegments,
  extractCommentAnchors,
  extractDanmakuAirdrops,
} from '../ai/heuristics.ts';
import type { CommentItem, DanmakuItem, SubtitleCue } from '../types/index.ts';

export interface CollectedDatasetRow {
  id: string;
  title: string;
  duration: number;
  sponsor_ranges: Array<[number, number]>;
  label_source:
    | 'bsb-community'
    | 'danmaku-teacher'
    | 'comment-teacher'
    | 'csv-import'
    | 'clean-verified';
  cues: SubtitleCue[];
  labels: number[];
  collected_at: number;
}

export interface LabelEvaluation {
  kind: 'sponsor' | 'clean' | 'ambiguous';
  ranges: Array<[number, number]>;
  source: CollectedDatasetRow['label_source'];
  reason: string;
}

interface RawBsbSegmentItem {
  cid?: string | number;
  category?: string;
  actionType?: string;
  segment?: [number, number];
  votes?: number;
}

/**
 * Normalizes and merges valid sponsor segments returned by a SponsorBlock-compatible API.
 */
export function parseBsbApiSegments(
  payload: unknown,
  expectedCid?: number,
): Array<[number, number]> {
  if (!Array.isArray(payload)) return [];
  const raw: Array<[number, number]> = [];

  for (const item of payload as RawBsbSegmentItem[]) {
    if (!item || !Array.isArray(item.segment) || item.segment.length !== 2) continue;
    if (item.category && item.category !== 'sponsor') continue;
    if (item.actionType && item.actionType !== 'skip') continue;
    if (typeof item.votes === 'number' && item.votes < 0) continue;
    if (expectedCid && item.cid !== undefined && String(item.cid) !== '' && Number(item.cid) !== expectedCid) {
      continue;
    }
    const start = Number(item.segment[0]);
    const end = Number(item.segment[1]);
    if (Number.isFinite(start) && Number.isFinite(end) && end - start >= 6) {
      raw.push([Number(start.toFixed(1)), Number(end.toFixed(1))]);
    }
  }

  raw.sort((a, b) => a[0] - b[0]);
  const merged: Array<[number, number]> = [];
  for (const seg of raw) {
    const prev = merged[merged.length - 1];
    if (prev && seg[0] <= prev[1] + 4) {
      prev[1] = Math.max(prev[1], seg[1]);
    } else {
      merged.push([...seg]);
    }
  }
  return merged;
}

/**
 * Politely queries a SponsorBlock-compatible community API (e.g. https://bsb.prts.cc/api)
 * for human-verified sponsor timestamps used purely as offline training labels.
 */
export async function fetchCommunityBsbSegments(
  bvid: string,
  cid: number,
  apiBaseUrl: string,
): Promise<Array<[number, number]>> {
  const base = apiBaseUrl.trim().replace(/\/+$/, '');
  if (!base) return [];
  try {
    const url = `${base}/skipSegments?videoID=${encodeURIComponent(bvid)}&category=sponsor`;
    const res = await fetch(url);
    if (!res.ok) return [];
    const json = (await res.json()) as unknown;
    return parseBsbApiSegments(json, cid);
  } catch {
    return [];
  }
}

/**
 * Evaluates a real video's signals to decide whether it is a high-precision
 * positive (sponsor) sample, a verified clean negative sample, or ambiguous (skip!).
 *
 * Key ML safeguard: never label a video as "clean negative" if subtitle heuristics or
 * danmaku spikes suggest an un-annotated sponsor may exist!
 */
export function evaluateTrainingLabel(params: {
  subtitles: SubtitleCue[];
  danmaku: DanmakuItem[];
  comments: CommentItem[];
  duration: number;
  importedRanges?: Array<[number, number]>;
  bsbRanges?: Array<[number, number]>;
}): LabelEvaluation {
  const { subtitles, danmaku, comments, duration, importedRanges, bsbRanges } = params;

  if (importedRanges && importedRanges.length > 0) {
    return {
      kind: 'sponsor',
      ranges: importedRanges,
      source: 'csv-import',
      reason: `导入标注 ${importedRanges.length} 段`,
    };
  }

  if (bsbRanges && bsbRanges.length > 0) {
    return {
      kind: 'sponsor',
      ranges: bsbRanges,
      source: 'bsb-community',
      reason: `社区人工精准标注 ${bsbRanges.length} 段`,
    };
  }

  // 1. High-confidence Danmaku Airdrop Consensus (Teacher)
  const airdrops = extractDanmakuAirdrops(danmaku, duration).filter((s) => s.confidence >= 0.78);
  if (airdrops.length > 0) {
    const ranges: Array<[number, number]> = airdrops.map((s) => [s.start, s.end]);
    return {
      kind: 'sponsor',
      ranges,
      source: 'danmaku-teacher',
      reason: airdrops[0].reason,
    };
  }

  // 2. High-like explicit range in top comments (e.g., "02:15-03:40 恰饭")
  const explicitComments = extractCommentAnchors(comments, duration).filter(
    (a) => a.start !== undefined && a.likes >= 15,
  );
  if (explicitComments.length > 0) {
    const best = explicitComments[0];
    return {
      kind: 'sponsor',
      ranges: [[best.start!, best.end]],
      source: 'comment-teacher',
      reason: `热评明确区间 (${best.likes}赞)`,
    };
  }

  // 3. Clean negative verification: ensure NO weak sponsor signals exist either!
  const subSuspects = detectSubtitleSegments(subtitles, duration);
  const dmSpikes = detectDanmakuSpikes(danmaku, duration);
  const anyCommentAirdrop = extractCommentAnchors(comments, duration);

  if (subSuspects.length > 0 || dmSpikes.length > 0 || anyCommentAirdrop.length > 0) {
    return {
      kind: 'ambiguous',
      ranges: [],
      source: 'clean-verified',
      reason: '存在疑似恰饭信号但缺少高置信落点，跳过避免污染训练集',
    };
  }

  return {
    kind: 'clean',
    ranges: [],
    source: 'clean-verified',
    reason: '字幕/弹幕/评论均无恰饭特征',
  };
}

/**
 * Projects [start, end] sponsor intervals onto subtitle cues as binary [0/1] labels.
 */
export function buildLabeledRow(params: {
  bvid: string;
  title: string;
  duration: number;
  cues: SubtitleCue[];
  ranges: Array<[number, number]>;
  source: CollectedDatasetRow['label_source'];
}): CollectedDatasetRow | null {
  const { bvid, title, duration, cues, ranges, source } = params;
  if (cues.length < 8) return null;

  const labels = cues.map((cue) => {
    const mid = (cue.from + cue.to) / 2;
    return ranges.some(([s, e]) => mid >= s && mid <= e) ? 1 : 0;
  });

  // For positive samples, ensure at least 2 subtitle cues actually landed inside the sponsor range
  if (ranges.length > 0) {
    const posCount = labels.reduce<number>((acc, v) => acc + v, 0);
    if (posCount < 2) return null;
  }

  return {
    id: bvid,
    title,
    duration,
    sponsor_ranges: ranges,
    label_source: source,
    cues,
    labels,
    collected_at: Date.now(),
  };
}

export function serializeDatasetJsonl(rows: CollectedDatasetRow[]): string {
  return rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length > 0 ? '\n' : '');
}

/**
 * Parses user-pasted BV IDs / video URLs and UP主 MIDs / space URLs.
 */
export function parseCollectorInputs(raw: string): { bvids: string[]; mids: number[] } {
  const bvids: string[] = [];
  const mids: number[] = [];
  const seenBv = new Set<string>();
  const seenMid = new Set<number>();

  for (const token of raw.split(/[\s,，;；\n]+/).map((s) => s.trim()).filter(Boolean)) {
    const bvMatch = token.match(/(BV[0-9A-Za-z]{10})/i);
    if (bvMatch) {
      const bv = bvMatch[1];
      if (!seenBv.has(bv)) {
        seenBv.add(bv);
        bvids.push(bv);
      }
      continue;
    }

    const spaceMatch = token.match(/space\.bilibili\.com\/(\d+)/i);
    const numStr = spaceMatch ? spaceMatch[1] : /^\d{4,14}$/.test(token) ? token : null;
    if (numStr) {
      const mid = Number.parseInt(numStr, 10);
      if (Number.isFinite(mid) && !seenMid.has(mid)) {
        seenMid.add(mid);
        mids.push(mid);
      }
    }
  }

  return { bvids, mids };
}

/**
 * Parses an optional BSB-format `sponsorTimes.csv` backup file into Map<bvid, [start, end][]>.
 */
export function parseSponsorTimesCsv(csvText: string): Map<string, Array<[number, number]>> {
  const map = new Map<string, Array<[number, number]>>();
  const lines = csvText.split(/\r?\n/);
  if (lines.length < 2) return map;

  const header = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  const vidIdx = header.indexOf('videoID');
  const startIdx = header.indexOf('startTime');
  const endIdx = header.indexOf('endTime');
  const catIdx = header.indexOf('category');
  const votesIdx = header.indexOf('votes');

  if (vidIdx < 0 || startIdx < 0 || endIdx < 0) return map;

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const cols = line.split(',');
    const bvid = (cols[vidIdx] ?? '').replace(/^"|"$/g, '').trim();
    if (!/^BV[0-9A-Za-z]+$/i.test(bvid)) continue;
    if (catIdx >= 0) {
      const cat = (cols[catIdx] ?? '').replace(/^"|"$/g, '').trim();
      if (cat && cat !== 'sponsor') continue;
    }
    if (votesIdx >= 0) {
      const votes = Number.parseInt((cols[votesIdx] ?? '0').replace(/^"|"$/g, ''), 10);
      if (Number.isFinite(votes) && votes < 0) continue;
    }
    const start = Number.parseFloat((cols[startIdx] ?? '').replace(/^"|"$/g, ''));
    const end = Number.parseFloat((cols[endIdx] ?? '').replace(/^"|"$/g, ''));
    if (!Number.isFinite(start) || !Number.isFinite(end) || end - start < 6) continue;

    const list = map.get(bvid) ?? [];
    list.push([Number(start.toFixed(1)), Number(end.toFixed(1))]);
    map.set(bvid, list);
  }

  return map;
}
