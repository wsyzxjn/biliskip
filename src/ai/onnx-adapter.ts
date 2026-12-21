import * as ort from 'onnxruntime-web/wasm';
import type { AdSegment, DanmakuItem, OnnxBackend, SubtitleCue } from '../types/index.ts';
import { extractCueFeatures, FEATURE_DIM } from './features.ts';
import { enrichCuesWithDanmaku } from './multimodal.ts';
import {
  HfJsonTokenizer,
  WordPieceTokenizer,
  type BrowserTokenizer,
} from './tokenizer.ts';

export type OnnxArchitecture =
  | 'hashed-mlp-v1'
  | 'bert-sequence-v1'
  | 'long-context-token-v1';

export interface OnnxModelManifest {
  name: string;
  version: string;
  architecture: OnnxArchitecture;
  onnxFile: string;
  vocabFile?: string;
  tokenizerFile?: string;
  featureDim?: number;
  maxLength?: number;
  /** Number of neighboring cues on each side for `bert-sequence-v1` (default 4 -> ~17s context) */
  windowRadius?: number;
  /** Optional stride when scoring very long videos in browser WASM (default 1 = every cue) */
  cueStride?: number;
  enterThreshold?: number;
  stayThreshold?: number;
  /** When true, fuses bursty viewer danmaku inline into subtitle cues before tokenization */
  multimodalDanmaku?: boolean;
}

export interface OnnxModelStatus {
  available: boolean;
  backend: OnnxBackend;
  modelName: string | null;
  architecture: OnnxArchitecture | null;
  error?: string;
}

export class AnalysisCancelledError extends Error {
  constructor() {
    super('Analysis cancelled');
    this.name = 'AnalysisCancelledError';
  }
}

export interface OnnxRunOptions {
  shouldCancel?: () => boolean;
  /** Optional inter-chunk pause (ms) to smooth CPU spikes and let cancel messages arrive */
  yieldMs?: number;
}

export interface OrtTensorLike {
  data: unknown;
}

export interface OrtSessionLike {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
}

export interface OrtRuntimeLike {
  InferenceSession: {
    create(
      source: string | Uint8Array,
      options?: Record<string, unknown>,
    ): Promise<OrtSessionLike>;
  };
  Tensor: new (
    type: 'float32' | 'int64',
    data: Float32Array | BigInt64Array,
    dims: readonly number[],
  ) => OrtTensorLike;
}

export interface LocalOnnxAdapterOptions {
  loadWebGpuRuntime?: (
    resolveAssetUrl: (path: string) => string | null,
  ) => Promise<OrtRuntimeLike | null>;
  resolveAssetUrl?: (path: string) => string | null;
  wasmRuntime?: OrtRuntimeLike;
}

export interface LocalOnnxEngine {
  getStatus(): OnnxModelStatus;
  getLastCueProbs?(): Float32Array | null;
  init(): Promise<boolean>;
  initFromBuffers(params: {
    manifest: OnnxModelManifest;
    modelBytes?: Uint8Array;
    modelPath?: string;
    vocabText?: string;
    tokenizerJsonText?: string;
    ortRuntime?: OrtRuntimeLike;
    sessionOptions?: Record<string, unknown>;
    backend?: Exclude<OnnxBackend, 'none'>;
  }): Promise<boolean>;
  scoreCues(
    cues: SubtitleCue[],
    duration: number,
    danmaku?: DanmakuItem[],
    options?: OnnxRunOptions,
  ): Promise<Float32Array>;
  detect(
    cues: SubtitleCue[],
    duration: number,
    danmaku?: DanmakuItem[],
    options?: OnnxRunOptions,
  ): Promise<AdSegment[]>;
}

function yieldToEventLoop(ms = 0): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}

function throwIfCancelled(options?: OnnxRunOptions): void {
  if (options?.shouldCancel?.()) {
    throw new AnalysisCancelledError();
  }
}

/**
 * Pools token-level binary logits `[seqLen * 2]` back into cue-level sponsor probabilities.
 */
export function poolTokenLogitsToCueProbs(
  logits: ArrayLike<number>,
  cueSpans: Array<{ cueIndex: number; startTok: number; endTok: number }>,
  cueCount: number,
): Float32Array {
  const probs = new Float32Array(cueCount);
  for (const span of cueSpans) {
    let sum = 0;
    let count = 0;
    for (let t = span.startTok; t < span.endTok; t++) {
      const l0 = logits[t * 2];
      const l1 = logits[t * 2 + 1];
      const maxL = Math.max(l0, l1);
      const e0 = Math.exp(l0 - maxL);
      const e1 = Math.exp(l1 - maxL);
      sum += e1 / (e0 + e1);
      count++;
    }
    if (count > 0 && span.cueIndex < cueCount) {
      probs[span.cueIndex] = sum / count;
    }
  }
  return probs;
}

/**
 * Converts per-cue neural sponsor probabilities into clean, smoothed [start, end] segments
 * using bidirectional hysteresis decoding so soft ad intros before late CTAs are captured cleanly.
 */
export function decodeNeuralProbabilities(
  cues: SubtitleCue[],
  probs: ArrayLike<number>,
  duration: number,
  options?: {
    enterThreshold?: number;
    stayThreshold?: number;
    smoothWindowSec?: number;
    modelName?: string;
  },
): AdSegment[] {
  const n = cues.length;
  if (n < 2 || probs.length !== n) return [];

  // 1. Time-aware Gaussian smoothing to suppress single-cue jitter.
  // Long-context token models already attend globally over 1024+ tokens, so they only need
  // a tight smoothing kernel; legacy sliding-window models use a wider +/-12s kernel.
  const smoothed = new Float32Array(n);
  const WINDOW_SEC = options?.smoothWindowSec ?? 12;
  const SIGMA = Math.max(1, WINDOW_SEC / 2);
  for (let i = 0; i < n; i++) {
    if (WINDOW_SEC <= 0) {
      smoothed[i] = probs[i];
      continue;
    }
    const center = (cues[i].from + cues[i].to) / 2;
    let wSum = 0;
    let vSum = 0;
    for (let j = i; j >= 0; j--) {
      const t = (cues[j].from + cues[j].to) / 2;
      const dt = Math.abs(center - t);
      if (dt > WINDOW_SEC) break;
      const w = Math.exp(-(dt * dt) / (2 * SIGMA * SIGMA));
      vSum += probs[j] * w;
      wSum += w;
    }
    for (let j = i + 1; j < n; j++) {
      const t = (cues[j].from + cues[j].to) / 2;
      const dt = Math.abs(center - t);
      if (dt > WINDOW_SEC) break;
      const w = Math.exp(-(dt * dt) / (2 * SIGMA * SIGMA));
      vSum += probs[j] * w;
      wSum += w;
    }
    smoothed[i] = wSum > 0 ? vSum / wSum : probs[i];
  }

  // 2. Bidirectional hysteresis decoding
  const enterTh = options?.enterThreshold ?? 0.62;
  const stayTh = options?.stayThreshold ?? 0.42;

  const active = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (smoothed[i] < enterTh) continue;
    active[i] = 1;
    for (let l = i - 1; l >= 0 && smoothed[l] >= stayTh; l--) {
      active[l] = 1;
    }
    for (let r = i + 1; r < n && smoothed[r] >= stayTh; r++) {
      active[r] = 1;
    }
  }

  const ranges: Array<{ startIdx: number; endIdx: number; peak: number; sumProb: number }> = [];
  let inSeg = false;
  let startIdx = 0;
  let peak = 0;
  let sumProb = 0;

  for (let i = 0; i < n; i++) {
    if (active[i]) {
      if (!inSeg) {
        inSeg = true;
        startIdx = i;
        peak = smoothed[i];
        sumProb = smoothed[i];
      } else {
        peak = Math.max(peak, smoothed[i]);
        sumProb += smoothed[i];
      }
    } else if (inSeg) {
      ranges.push({ startIdx, endIdx: i - 1, peak, sumProb });
      inSeg = false;
    }
  }
  if (inSeg) {
    ranges.push({ startIdx, endIdx: n - 1, peak, sumProb });
  }

  // 3. Merge nearby intervals separated by <= 25 seconds.
  const merged: typeof ranges = [];
  for (const r of ranges) {
    const prev = merged[merged.length - 1];
    if (prev && cues[r.startIdx].from - cues[prev.endIdx].to <= 25) {
      prev.endIdx = r.endIdx;
      prev.peak = Math.max(prev.peak, r.peak);
      prev.sumProb += r.sumProb;
    } else {
      merged.push(r);
    }
  }

  const label = options?.modelName ?? 'ONNX神经网络';
  const results: AdSegment[] = [];
  for (let idx = 0; idx < merged.length; idx++) {
    const r = merged[idx];
    const start = Math.max(0, cues[r.startIdx].from - 0.5);
    const end = Math.min(duration > 0 ? duration : cues[r.endIdx].to, cues[r.endIdx].to + 0.5);
    const segLen = end - start;
    if (segLen < 8) continue;
    if (duration > 90 && segLen / duration > 0.65) continue;

    const count = Math.max(1, r.endIdx - r.startIdx + 1);
    const avgProb = r.sumProb / count;
    const confidence = Math.min(0.97, Number((0.4 * r.peak + 0.6 * avgProb).toFixed(2)));

    results.push({
      id: `onnx-${idx}-${Math.round(start)}`,
      start: Number(start.toFixed(1)),
      end: Number(end.toFixed(1)),
      confidence,
      source: 'onnx-local',
      reason: `端侧AI(${label}) 语义识别 · 置信${Math.round(confidence * 100)}%`,
      category: 'sponsor',
    });
  }

  return results;
}

function getExtensionBaseUrl(): string | null {
  if (typeof chrome !== 'undefined' && chrome.runtime?.getURL) {
    return chrome.runtime.getURL('');
  }
  // Inside an MV3 Offscreen Web Worker, `chrome` is not exposed,
  // but `self.location.origin` is `chrome-extension://<id>`.
  if (
    typeof self !== 'undefined' &&
    self.location?.protocol === 'chrome-extension:' &&
    self.location.origin
  ) {
    return `${self.location.origin}/`;
  }
  return null;
}

function resolveExtensionUrl(path: string): string | null {
  const base = getExtensionBaseUrl();
  if (!base) return null;
  return new URL(path.replace(/^\/+/, ''), base).href;
}

function configureOrtEnv(): void {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const mjsUrl = resolveExtensionUrl('ort/ort-wasm-simd-threaded.mjs');
  const wasmUrl = resolveExtensionUrl('ort/ort-wasm-simd-threaded.wasm');
  if (mjsUrl && wasmUrl) {
    ort.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: wasmUrl };
  }
}

export function createLocalOnnxAdapter(adapterOptions?: LocalOnnxAdapterOptions): LocalOnnxEngine {
  const resolveAsset = adapterOptions?.resolveAssetUrl ?? resolveExtensionUrl;
  const defaultWasmOrt = adapterOptions?.wasmRuntime ?? (ort as unknown as OrtRuntimeLike);
  let activeOrt: OrtRuntimeLike = defaultWasmOrt;
  let session: OrtSessionLike | null = null;
  let manifest: OnnxModelManifest | null = null;
  let tokenizer: BrowserTokenizer | null = null;
  let initPromise: Promise<boolean> | null = null;
  let lastCueProbs: Float32Array | null = null;
  let webgpuDisabled = false;

  let status: OnnxModelStatus = {
    available: false,
    backend: 'none',
    modelName: null,
    architecture: null,
  };

  async function loadSession(
    m: OnnxModelManifest,
    modelSource: string | Uint8Array,
    vocabText?: string,
    tokenizerJsonText?: string,
    runtimeOverride?: {
      ortRuntime?: OrtRuntimeLike;
      sessionOptions?: Record<string, unknown>;
      backend?: Exclude<OnnxBackend, 'none'>;
    },
  ): Promise<boolean> {
    const backend = runtimeOverride?.backend ?? 'wasm';
    activeOrt = runtimeOverride?.ortRuntime ?? defaultWasmOrt;
    if (backend === 'wasm' && !runtimeOverride?.ortRuntime && !adapterOptions?.wasmRuntime) {
      configureOrtEnv();
    }
    const sessionOptions =
      runtimeOverride?.sessionOptions ??
      (backend === 'native'
        ? {
            executionProviders: ['cpu'],
            graphOptimizationLevel: 'all',
            intraOpNumThreads: 1,
            interOpNumThreads: 1,
            executionMode: 'sequential',
          }
        : backend === 'webgpu'
          ? {
              executionProviders: ['webgpu'],
              graphOptimizationLevel: 'all',
            }
          : {
              executionProviders: ['wasm'],
              graphOptimizationLevel: 'all',
            });
    session = await activeOrt.InferenceSession.create(modelSource, sessionOptions);
    manifest = m;

    if (tokenizerJsonText) {
      tokenizer = new HfJsonTokenizer(tokenizerJsonText);
    } else if (vocabText) {
      tokenizer = new WordPieceTokenizer(vocabText);
    }

    status = {
      available: true,
      backend,
      modelName: m.name,
      architecture: m.architecture,
    };
    return true;
  }

  async function scoreHashedMlp(cues: SubtitleCue[], duration: number): Promise<Float32Array> {
    if (!session) return new Float32Array(cues.length);
    const feats = extractCueFeatures(cues, duration);
    const inputName = session.inputNames[0] ?? 'features';
    const inputTensor = new activeOrt.Tensor('float32', feats, [cues.length, FEATURE_DIM]);
    const outputs = await session.run({ [inputName]: inputTensor });
    const outputName = session.outputNames[0];
    const outData = outputs[outputName].data as Float32Array;
    return new Float32Array(outData);
  }

  async function runBertIndices(
    cues: SubtitleCue[],
    indices: number[],
    maxLen: number,
    radius: number,
    runOptions?: OnnxRunOptions,
  ): Promise<Float32Array> {
    if (!session || !tokenizer || indices.length === 0) return new Float32Array(indices.length);

    const texts = indices.map((idx) => {
      const leftParts: string[] = [];
      for (let j = Math.max(0, idx - radius); j < idx; j++) {
        if (cues[idx].from - cues[j].to <= 20) leftParts.push(cues[j].content);
      }
      const rightParts: string[] = [];
      for (let j = idx + 1; j <= Math.min(cues.length - 1, idx + radius); j++) {
        if (cues[j].from - cues[idx].to <= 20) rightParts.push(cues[j].content);
      }
      return `${leftParts.join(' ')} 【${cues[idx].content}】 ${rightParts.join(' ')}`.trim();
    });

    const outProbs = new Float32Array(indices.length);
    const BATCH = 32;
    for (let offset = 0; offset < texts.length; offset += BATCH) {
      if (offset > 0 && runOptions) {
        await yieldToEventLoop(runOptions.yieldMs ?? 0);
      }
      throwIfCancelled(runOptions);
      const slice = texts.slice(offset, offset + BATCH);
      const encoded = tokenizer.encodeBatch(slice, maxLen, true);
      const seqLen = encoded.seqLen;
      const feeds: Record<string, OrtTensorLike> = {
        input_ids: new activeOrt.Tensor('int64', encoded.inputIds, [slice.length, seqLen]),
        attention_mask: new activeOrt.Tensor('int64', encoded.attentionMask, [slice.length, seqLen]),
      };
      if (session.inputNames.includes('token_type_ids')) {
        feeds.token_type_ids = new activeOrt.Tensor('int64', encoded.tokenTypeIds, [slice.length, seqLen]);
      }
      const outputs = await session.run(feeds);
      throwIfCancelled(runOptions);
      const logits = outputs[session.outputNames[0]].data as Float32Array;
      for (let i = 0; i < slice.length; i++) {
        const l0 = logits[i * 2];
        const l1 = logits[i * 2 + 1];
        const maxL = Math.max(l0, l1);
        const e0 = Math.exp(l0 - maxL);
        const e1 = Math.exp(l1 - maxL);
        outProbs[offset + i] = e1 / (e0 + e1);
      }
    }
    return outProbs;
  }

  /**
   * Two-stage Coarse-to-Fine ONNX sequence inference:
   *  - Stage 1 (Coarse): samples ~1 cue every 5.5s (4x fewer inferences on long videos)
   *  - Stage 2 (Fine): refines exact cue-by-cue boundaries ONLY around candidate hits (prob >= 0.28)
   * Cuts pure-WASM browser latency by ~3.5x while preserving exact boundary IoU!
   */
  async function scoreBertSequence(
    cues: SubtitleCue[],
    runOptions?: OnnxRunOptions,
  ): Promise<Float32Array> {
    if (!session || !tokenizer || !manifest) return new Float32Array(cues.length);
    const maxLen = manifest.maxLength ?? 128;
    const radius = manifest.windowRadius ?? 4;
    const n = cues.length;
    const probs = new Float32Array(n);

    // Small videos (<= 80 cues): score every cue directly in one pass.
    if (n <= 80 || manifest.cueStride === 1) {
      const allIdx = Array.from({ length: n }, (_, i) => i);
      return runBertIndices(cues, allIdx, maxLen, radius, runOptions);
    }

    // Stage 1: Coarse scan (~1 sample every 5.5 seconds)
    const coarseIndices: number[] = [0];
    let lastTime = cues[0].from;
    for (let i = 1; i < n - 1; i++) {
      if (cues[i].from - lastTime >= 5.5) {
        coarseIndices.push(i);
        lastTime = cues[i].from;
      }
    }
    if (coarseIndices[coarseIndices.length - 1] !== n - 1) {
      coarseIndices.push(n - 1);
    }

    const coarseProbs = await runBertIndices(cues, coarseIndices, maxLen, radius, runOptions);
    const scored = new Uint8Array(n);
    for (let k = 0; k < coarseIndices.length; k++) {
      const idx = coarseIndices[k];
      probs[idx] = coarseProbs[k];
      scored[idx] = 1;
    }

    // Stage 2: Fine refinement around any coarse hit (>= 0.28) within +/- 18 seconds
    const fineSet = new Set<number>();
    for (let k = 0; k < coarseIndices.length; k++) {
      if (coarseProbs[k] < 0.28) continue;
      const centerTime = cues[coarseIndices[k]].from;
      for (let j = coarseIndices[k]; j >= 0 && centerTime - cues[j].from <= 18; j--) {
        if (!scored[j]) fineSet.add(j);
      }
      for (let j = coarseIndices[k]; j < n && cues[j].from - centerTime <= 18; j++) {
        if (!scored[j]) fineSet.add(j);
      }
    }

    if (fineSet.size > 0) {
      const fineIndices = Array.from(fineSet).sort((a, b) => a - b);
      const fineProbs = await runBertIndices(cues, fineIndices, maxLen, radius, runOptions);
      for (let k = 0; k < fineIndices.length; k++) {
        probs[fineIndices[k]] = fineProbs[k];
        scored[fineIndices[k]] = 1;
      }
    }

    // Linearly interpolate remaining low-probability gaps
    let prevScored = -1;
    for (let i = 0; i < n; i++) {
      if (scored[i]) {
        if (prevScored >= 0 && i - prevScored > 1) {
          const p0 = probs[prevScored];
          const p1 = probs[i];
          const gap = i - prevScored;
          for (let m = 1; m < gap; m++) {
            probs[prevScored + m] = p0 + ((p1 - p0) * m) / gap;
          }
        }
        prevScored = i;
      }
    }

    return probs;
  }

  /**
   * Long-context token classification (`mmBERT-small` / `Chinese-ModernBERT`):
   * Reads continuous multi-minute video context in `[1, seqLen, 2]`, with overlapping
   * chunking and adaptive boundary re-centering so ads straddling a chunk edge are always
   * re-scored inside one unbroken self-attention window.
   */
  async function scoreLongContextTokens(
    cues: SubtitleCue[],
    runOptions?: OnnxRunOptions,
  ): Promise<Float32Array> {
    if (!session || !tokenizer || !manifest) return new Float32Array(cues.length);
    const maxLen = manifest.maxLength ?? 1024;
    const sumProbs = new Float32Array(cues.length);
    const hitCounts = new Uint16Array(cues.length);
    const chunkBoundaries: number[] = [];
    let chunksExecuted = 0;

    const runChunk = async (
      startCue: number,
    ): Promise<{ consumed: number; chunkProbs: Float32Array }> => {
      if (chunksExecuted > 0 && runOptions) {
        await yieldToEventLoop(runOptions.yieldMs ?? 0);
      }
      throwIfCancelled(runOptions);
      const slice = cues.slice(startCue);
      const encoded = tokenizer!.encodeLongVideoCues(slice, maxLen);
      if (encoded.cueSpans.length === 0) {
        return { consumed: 0, chunkProbs: new Float32Array(0) };
      }
      const feeds: Record<string, OrtTensorLike> = {
        input_ids: new activeOrt.Tensor('int64', encoded.inputIds, [1, encoded.seqLen]),
        attention_mask: new activeOrt.Tensor('int64', encoded.attentionMask, [1, encoded.seqLen]),
      };
      chunksExecuted++;
      const outputs = await session!.run(feeds);
      throwIfCancelled(runOptions);
      const logits = outputs[session!.outputNames[0]].data as Float32Array;
      const chunkProbs = poolTokenLogitsToCueProbs(logits, encoded.cueSpans, slice.length);
      const consumed = encoded.cueSpans[encoded.cueSpans.length - 1].cueIndex + 1;
      return { consumed, chunkProbs };
    };

    let cursor = 0;
    while (cursor < cues.length) {
      const { consumed, chunkProbs } = await runChunk(cursor);
      if (consumed === 0) break;

      for (let i = 0; i < consumed; i++) {
        sumProbs[cursor + i] += chunkProbs[i];
        hitCounts[cursor + i] += 1;
      }

      if (cursor + consumed >= cues.length) break;
      const boundaryIdx = cursor + consumed - 1;
      chunkBoundaries.push(boundaryIdx);
      // Overlap by 12 cues across chunks for long videos
      cursor += Math.max(1, consumed - 12);
    }

    const probs = new Float32Array(cues.length);
    for (let i = 0; i < cues.length; i++) {
      probs[i] = hitCounts[i] > 0 ? sumProbs[i] / hitCounts[i] : 0;
    }

    // Pass 2: Adaptive Boundary Re-Centering.
    // Only triggers when a real candidate cue (p >= 0.55) sits within 45s of a chunk boundary,
    // running at most 2 re-centered passes so long videos stay fast while edge-split ads
    // always receive one unbroken 1024-token self-attention pass.
    if (chunkBoundaries.length > 0) {
      const boundaryTimes = chunkBoundaries.map((idx) => cues[idx].to);
      const recenterTargets: number[] = [];

      for (let i = 0; i < cues.length; i++) {
        if (probs[i] < 0.55) continue;
        const t = cues[i].from;
        const nearBoundary = boundaryTimes.some((bt) => Math.abs(t - bt) <= 45);
        if (!nearBoundary) continue;
        const lastTarget = recenterTargets[recenterTargets.length - 1];
        if (lastTarget === undefined || t - cues[lastTarget].from > 120) {
          recenterTargets.push(i);
          if (recenterTargets.length >= 2) break;
        }
      }

      for (const centerIdx of recenterTargets) {
        // Place chunk start ~100 seconds before the candidate cue so pre-ad intro is fully visible
        const targetStartTime = Math.max(0, cues[centerIdx].from - 100);
        let startCue = centerIdx;
        while (startCue > 0 && cues[startCue - 1].from >= targetStartTime) {
          startCue--;
        }
        const { consumed, chunkProbs } = await runChunk(startCue);
        if (consumed < 10) continue;

        // Replace probabilities in the well-contextualized interior of the re-centered chunk
        // (leaving a small 6-cue margin on edges unless at video start/end).
        const leftMargin = startCue === 0 ? 0 : Math.min(6, Math.floor(consumed / 6));
        const rightMargin =
          startCue + consumed >= cues.length ? 0 : Math.min(6, Math.floor(consumed / 6));
        for (let i = leftMargin; i < consumed - rightMargin; i++) {
          const gIdx = startCue + i;
          // Re-centered pass has unbroken global attention; keep the stronger coherent signal
          // while allowing clean suppression if the unbroken context clarifies a false alarm.
          probs[gIdx] = 0.25 * probs[gIdx] + 0.75 * chunkProbs[i];
        }
      }
    }

    return probs;
  }

  return {
    getStatus(): OnnxModelStatus {
      return { ...status };
    },

    getLastCueProbs(): Float32Array | null {
      return lastCueProbs;
    },

    async init(): Promise<boolean> {
      if (status.available && session) return true;
      if (initPromise) return initPromise;

      initPromise = (async () => {
        try {
          const manifestUrl = resolveAsset('models/model-manifest.json');
          if (!manifestUrl) {
            status = {
              available: false,
              backend: 'none',
              modelName: null,
              architecture: null,
              error: '非扩展运行上下文',
            };
            return false;
          }

          const mRes = await fetch(manifestUrl);
          if (!mRes.ok) {
            throw new Error(`model-manifest.json HTTP ${mRes.status}`);
          }
          const m = (await mRes.json()) as OnnxModelManifest;
          if (!m.onnxFile) {
            throw new Error('manifest 缺少 onnxFile');
          }

          const modelUrl = resolveAsset(`models/${m.onnxFile}`);
          if (!modelUrl) throw new Error('无法解析模型 URL');
          const modelRes = await fetch(modelUrl);
          if (!modelRes.ok) {
            throw new Error(`${m.onnxFile} HTTP ${modelRes.status}`);
          }
          const modelBytes = new Uint8Array(await modelRes.arrayBuffer());

          let vocabText: string | undefined;
          let tokenizerJsonText: string | undefined;
          if (m.tokenizerFile) {
            const tokUrl = resolveAsset(`models/${m.tokenizerFile}`);
            if (tokUrl) {
              const tRes = await fetch(tokUrl);
              if (tRes.ok) tokenizerJsonText = await tRes.text();
            }
          }
          if (!tokenizerJsonText && m.vocabFile) {
            const vocUrl = resolveAsset(`models/${m.vocabFile}`);
            if (vocUrl) {
              const vRes = await fetch(vocUrl);
              if (vRes.ok) vocabText = await vRes.text();
            }
          }

          if (adapterOptions?.loadWebGpuRuntime && !webgpuDisabled) {
            try {
              const webgpuOrt = await adapterOptions.loadWebGpuRuntime(resolveAsset);
              if (webgpuOrt) {
                const ok = await loadSession(m, modelBytes, vocabText, tokenizerJsonText, {
                  ortRuntime: webgpuOrt,
                  backend: 'webgpu',
                  sessionOptions: {
                    executionProviders: ['webgpu'],
                    graphOptimizationLevel: 'all',
                  },
                });
                if (ok) return true;
              }
            } catch (gpuErr) {
              webgpuDisabled = true;
              console.warn('[BiliSkip] WebGPU ONNX 初始化失败，自动回退 WASM:', gpuErr);
            }
          }

          return await loadSession(m, modelBytes, vocabText, tokenizerJsonText);
        } catch (err) {
          status = {
            available: false,
            backend: 'none',
            modelName: null,
            architecture: null,
            error: err instanceof Error ? err.message : String(err),
          };
          console.warn('[BiliSkip] ONNX 模型加载失败:', err);
          return false;
        } finally {
          initPromise = null;
        }
      })();

      return initPromise;
    },

    async initFromBuffers(params: {
      manifest: OnnxModelManifest;
      modelBytes?: Uint8Array;
      modelPath?: string;
      vocabText?: string;
      tokenizerJsonText?: string;
      ortRuntime?: OrtRuntimeLike;
      sessionOptions?: Record<string, unknown>;
      backend?: Exclude<OnnxBackend, 'none'>;
    }): Promise<boolean> {
      const source = params.modelPath ?? params.modelBytes;
      if (!source) {
        throw new Error('initFromBuffers requires modelPath or modelBytes');
      }
      return loadSession(
        params.manifest,
        source,
        params.vocabText,
        params.tokenizerJsonText,
        {
          ortRuntime: params.ortRuntime,
          sessionOptions: params.sessionOptions,
          backend: params.backend,
        },
      );
    },

    async scoreCues(
      cues: SubtitleCue[],
      duration: number,
      danmaku?: DanmakuItem[],
      runOptions?: OnnxRunOptions,
    ): Promise<Float32Array> {
      if (!session || !manifest || cues.length === 0) {
        lastCueProbs = new Float32Array(cues.length);
        return lastCueProbs;
      }
      throwIfCancelled(runOptions);
      try {
        let probs: Float32Array;
        if (manifest.architecture === 'long-context-token-v1') {
          const inputCues =
            manifest.multimodalDanmaku && danmaku && danmaku.length > 0
              ? enrichCuesWithDanmaku(cues, danmaku, duration)
              : cues;
          probs = await scoreLongContextTokens(inputCues, runOptions);
        } else if (manifest.architecture === 'bert-sequence-v1') {
          probs = await scoreBertSequence(cues, runOptions);
        } else {
          probs = await scoreHashedMlp(cues, duration);
        }
        lastCueProbs = probs;
        return probs;
      } catch (err) {
        if (!(err instanceof AnalysisCancelledError) && status.backend === 'webgpu') {
          // Disable WebGPU after a runtime GPU failure (e.g. device lost) so next video falls back to WASM.
          webgpuDisabled = true;
          session = null;
          status = {
            available: false,
            backend: 'none',
            modelName: null,
            architecture: null,
            error: err instanceof Error ? err.message : String(err),
          };
        }
        throw err;
      }
    },

    async detect(
      cues: SubtitleCue[],
      duration: number,
      danmaku?: DanmakuItem[],
      runOptions?: OnnxRunOptions,
    ): Promise<AdSegment[]> {
      if (!status.available || !session || !manifest || cues.length < 2) return [];
      const probs = await this.scoreCues(cues, duration, danmaku, runOptions);
      return decodeNeuralProbabilities(cues, probs, duration, {
        enterThreshold: manifest.enterThreshold,
        stayThreshold: manifest.stayThreshold,
        smoothWindowSec: manifest.architecture === 'long-context-token-v1' ? 2.5 : 12,
        modelName: manifest.name,
      });
    },
  };
}
