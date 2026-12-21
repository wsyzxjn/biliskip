import type {
  AdSegment,
  AnalyzePayload,
  DetectionResult,
  OnnxBackend,
} from '../types/index.ts';
import { detectWithChromeAi, isChromeAiAvailable } from './chrome-ai.ts';
import { finalizeSegments, mergeSegments } from './fast-pass.ts';
import { fuseLocalSignals } from './heuristics.ts';
import {
  createLocalOnnxAdapter,
  type LocalOnnxEngine,
  type OnnxRunOptions,
} from './onnx-adapter.ts';
import { detectTagIslandSegments } from './tag-island.ts';

export { finalizeSegments, mergeSegments, runFastLocalPass } from './fast-pass.ts';

const sharedOnnxEngine: LocalOnnxEngine = createLocalOnnxAdapter();

export async function analyzeVideoOnDevice(
  payload: AnalyzePayload,
  onnxEngine: LocalOnnxEngine = sharedOnnxEngine,
  runOptions?: OnnxRunOptions,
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

  // Layer 2: Bundled local ONNX neural model (WebGPU / native CPU / WASM).
  let onnxModelLoaded = false;
  let onnxBackend: OnnxBackend = 'none';
  let onnxModelName: string | undefined;
  let onnxElapsedMs: number | undefined;
  let onnxError: string | undefined;
  let onnxCueProbs: Float32Array | undefined;

  if (config.enableOnnxModel) {
    onnxModelLoaded = await onnxEngine.init();
    const st = onnxEngine.getStatus();
    onnxBackend = st.backend;
    if (onnxModelLoaded) {
      onnxModelName = st.modelName ?? 'ONNX';
      if (subtitles.length > 0) {
        const onnxStart = performance.now();
        const onnxSegs = await onnxEngine.detect(
          subtitles,
          video.duration,
          config.enableDanmakuFusion ? danmaku : undefined,
          runOptions,
        );
        onnxCueProbs = onnxEngine.getLastCueProbs?.() ?? undefined;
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

  // Layer 2.5: Off-title tag island cross-validation (catches CTA-free soft integrations).
  if (config.enableTagIsland && video.tags && video.tags.length > 0 && subtitles.length > 0) {
    const tagSegs = detectTagIslandSegments({
      video,
      subtitles,
      danmaku,
      comments,
      onnxProbs: onnxCueProbs,
      enableDanmaku: config.enableDanmakuFusion,
      enableComments: config.enableCommentAirdrop,
    });
    if (tagSegs.length > 0) {
      segments = mergeSegments(segments, tagSegs);
      enginesUsed.push('标签孤岛校验');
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

  const filtered = finalizeSegments(segments, config.minConfidence, video.duration);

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
      onnxBackend,
      onnxModelName,
      onnxElapsedMs,
      onnxError,
    },
    analyzedAt: Date.now(),
  };
}
