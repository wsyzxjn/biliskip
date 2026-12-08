import type {
  AdSegment,
  AnalyzePayload,
  DetectionResult,
} from '../types/index.ts';
import { detectWithChromeAi, isChromeAiAvailable } from './chrome-ai.ts';
import { fuseLocalSignals } from './heuristics.ts';
import { createLocalOnnxAdapter, type LocalOnnxEngine } from './onnx-adapter.ts';

const sharedOnnxEngine: LocalOnnxEngine = createLocalOnnxAdapter();

function mergeSegments(primary: AdSegment[], secondary: AdSegment[]): AdSegment[] {
  const all = [...primary, ...secondary].sort((a, b) => a.start - b.start);
  const merged: AdSegment[] = [];

  for (const seg of all) {
    const prev = merged[merged.length - 1];
    if (prev && seg.start <= prev.end + 6) {
      // Overlapping segments from two engines: boost confidence & refine boundaries.
      const prevIsAi = prev.source === 'chrome-ai' || prev.source === 'onnx-local';
      const currIsAi = seg.source === 'chrome-ai' || seg.source === 'onnx-local';
      const prevIsVerifiedAirdrop = prev.source === 'danmaku-spike' && prev.confidence >= 0.8;
      if (currIsAi && !prevIsAi) {
        prev.start = Math.min(prev.start, seg.start);
        prev.end = prevIsVerifiedAirdrop ? Math.max(prev.end, seg.end) : seg.end;
        prev.source = seg.source;
      } else {
        prev.start = Math.min(prev.start, seg.start);
        prev.end = Math.max(prev.end, seg.end);
      }
      prev.confidence = Math.min(0.99, Number((Math.max(prev.confidence, seg.confidence) + 0.08).toFixed(2)));
      if (!prev.reason.includes(seg.reason)) {
        prev.reason = `${prev.reason} + ${seg.reason}`;
      }
    } else {
      merged.push({ ...seg });
    }
  }

  return merged;
}

export async function analyzeVideoOnDevice(
  payload: AnalyzePayload,
  onnxEngine: LocalOnnxEngine = sharedOnnxEngine,
): Promise<DetectionResult> {
  const startedAt = performance.now();
  const { video, subtitles, danmaku, comments, config } = payload;

  // Layer 1: Zero-latency local multi-signal fusion (subtitles + danmaku + comments).
  let segments = fuseLocalSignals({
    subtitles,
    danmaku,
    comments,
    duration: video.duration,
    enableDanmaku: config.enableDanmakuFusion,
    enableComments: config.enableCommentAirdrop,
  });

  const enginesUsed: string[] = ['多信号融合'];

  // Layer 2: Bundled local ONNX neural model (runs locally via onnxruntime-web WASM).
  let onnxModelLoaded = false;
  let onnxModelName: string | undefined;
  let onnxElapsedMs: number | undefined;
  let onnxError: string | undefined;

  if (config.enableOnnxModel) {
    onnxModelLoaded = await onnxEngine.init();
    const st = onnxEngine.getStatus();
    if (onnxModelLoaded) {
      onnxModelName = st.modelName ?? 'ONNX';
      if (subtitles.length > 0) {
        const onnxStart = performance.now();
        const onnxSegs = await onnxEngine.detect(
          subtitles,
          video.duration,
          config.enableDanmakuFusion ? danmaku : undefined,
        );
        onnxElapsedMs = Math.max(1, Math.round(performance.now() - onnxStart));
        if (onnxSegs.length > 0) {
          segments = mergeSegments(segments, onnxSegs);
        }
        enginesUsed.push(`ONNX:${onnxModelName}`);
      }
    } else if (st.error) {
      onnxError = st.error;
    }
  }

  // Layer 3: Chrome Built-in On-Device LLM (Gemini Nano) when available.
  const chromeAiAvailable = config.enableChromeAI ? await isChromeAiAvailable() : false;
  if (chromeAiAvailable && subtitles.length > 0) {
    const aiSegs = await detectWithChromeAi(subtitles, video.title, video.duration);
    if (aiSegs.length > 0) {
      segments = mergeSegments(segments, aiSegs);
    }
    enginesUsed.push('Chrome内置AI');
  }

  const filtered = segments
    .filter((s) => s.confidence >= config.minConfidence && s.end - s.start >= 6)
    .map((s) => ({
      ...s,
      start: Math.max(0, Number(s.start.toFixed(1))),
      end: Math.min(video.duration > 0 ? video.duration : s.end, Number(s.end.toFixed(1))),
    }));

  const elapsedMs = Math.max(1, Math.round(performance.now() - startedAt));

  return {
    bvid: video.bvid,
    cid: video.cid,
    segments: filtered,
    stats: {
      engineUsed: enginesUsed.join(' + '),
      subtitleCount: subtitles.length,
      danmakuCount: danmaku.length,
      commentCount: comments.length,
      elapsedMs,
      chromeAiAvailable,
      onnxModelLoaded,
      onnxModelName,
      onnxElapsedMs,
      onnxError,
    },
    analyzedAt: Date.now(),
  };
}
