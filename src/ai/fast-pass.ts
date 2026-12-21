import type { AdSegment, AnalyzePayload } from '../types/index.ts';
import { fuseLocalSignals } from './heuristics.ts';
import { detectTagIslandSegments } from './tag-island.ts';

export function mergeSegments(primary: AdSegment[], secondary: AdSegment[]): AdSegment[] {
  const all = [...primary, ...secondary].sort((a, b) => a.start - b.start);
  const merged: AdSegment[] = [];

  for (const seg of all) {
    const prev = merged[merged.length - 1];
    if (prev && seg.start <= prev.end + 6) {
      const prevIsMark = prev.action === 'mark';
      const currIsMark = seg.action === 'mark';
      const prevIsAi = prev.source === 'chrome-ai' || prev.source === 'onnx-local';
      const currIsAi = seg.source === 'chrome-ai' || seg.source === 'onnx-local';
      const prevIsVerifiedAirdrop = prev.source === 'danmaku-spike' && prev.confidence >= 0.8;
      if (prevIsMark && !currIsMark) {
        prev.action = seg.action;
        prev.start = Math.min(prev.start, seg.start);
        prev.end = Math.max(prev.end, seg.end);
        prev.source = seg.source;
      } else if (!prevIsMark && currIsMark) {
        prev.start = Math.min(prev.start, seg.start);
        prev.end = Math.max(prev.end, seg.end);
      } else if (currIsAi && !prevIsAi) {
        prev.start = Math.min(prev.start, seg.start);
        prev.end = prevIsVerifiedAirdrop ? Math.max(prev.end, seg.end) : seg.end;
        prev.source = seg.source;
      } else {
        prev.start = Math.min(prev.start, seg.start);
        prev.end = Math.max(prev.end, seg.end);
      }
      const bothMark = prev.action === 'mark';
      prev.confidence = Math.min(
        bothMark ? 0.74 : 0.99,
        Number((Math.max(prev.confidence, seg.confidence) + (bothMark ? 0.04 : 0.08)).toFixed(2)),
      );
      if (!prev.reason.includes(seg.reason)) {
        prev.reason = `${prev.reason} + ${seg.reason}`;
      }
    } else {
      merged.push({ ...seg });
    }
  }

  return merged;
}

export function finalizeSegments(
  segments: AdSegment[],
  minConfidence: number,
  duration: number,
): AdSegment[] {
  return segments
    .filter((s) => {
      const minRequired = s.action === 'mark' ? 0.55 : minConfidence;
      return s.confidence >= minRequired && s.end - s.start >= 6;
    })
    .map((s) => ({
      ...s,
      start: Math.max(0, Number(s.start.toFixed(1))),
      end: Math.min(duration > 0 ? duration : s.end, Number(s.end.toFixed(1))),
    }));
}

/**
 * Phase 1 (<10ms): Instant local signal pass shared by Chrome content script and BiliLoader renderer
 * without pulling `onnxruntime-web` into browser/renderer bundles.
 */
export function runFastLocalPass(payload: AnalyzePayload): AdSegment[] {
  const { video, subtitles, danmaku, comments, config } = payload;
  let segments = fuseLocalSignals({
    subtitles,
    danmaku,
    comments,
    duration: video.duration,
    enableDanmaku: config.enableDanmakuFusion,
    enableComments: config.enableCommentAirdrop,
  });

  if (config.enableTagIsland && video.tags && video.tags.length > 0 && subtitles.length > 0) {
    const tagSegs = detectTagIslandSegments({
      video,
      subtitles,
      danmaku,
      comments,
      enableDanmaku: config.enableDanmakuFusion,
      enableComments: config.enableCommentAirdrop,
    });
    if (tagSegs.length > 0) {
      segments = mergeSegments(segments, tagSegs);
    }
  }

  return finalizeSegments(segments, config.minConfidence, video.duration);
}
