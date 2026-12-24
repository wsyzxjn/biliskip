import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parentPort, workerData } from 'node:worker_threads';
import * as ort from 'onnxruntime-web/wasm';
import { analyzeVideoOnDevice } from '../ai/engine.ts';
import {
  createLocalOnnxAdapter,
  type OnnxModelManifest,
  type OrtRuntimeLike,
} from '../ai/onnx-adapter.ts';
import { SerialAnalysisQueue } from '../ai/worker-queue.ts';
import type { AnalyzePayload, DetectionResult } from '../types/index.ts';

interface WorkerInitData {
  pluginDir: string;
  dataDir?: string;
}

type WorkerMessage =
  | {
      type?: 'analyze';
      requestId: number;
      ownerKey?: string;
      payload: AnalyzePayload;
    }
  | {
      type: 'cancel';
      ownerKey?: string;
      requestId?: number;
    };

interface WorkerResponse {
  requestId: number;
  ok: boolean;
  cancelled?: boolean;
  result?: DetectionResult;
  cueProbs?: number[];
  error?: string;
}

const { pluginDir, dataDir } = (workerData ?? {}) as WorkerInitData;
const onnxEngine = createLocalOnnxAdapter();
const nodeRequire = createRequire(import.meta.url);
let initAttempted = false;
let initPromise: Promise<boolean> | null = null;
let initError: string | null = null;

function loadNativeOrtRuntime(): OrtRuntimeLike | null {
  const candidates = [
    join(pluginDir, 'ort-node'),
    ...(dataDir ? [join(dataDir, 'ort-node')] : []),
    'onnxruntime-node',
  ];
  for (const candidate of candidates) {
    if (candidate !== 'onnxruntime-node' && !existsSync(join(candidate, 'dist', 'index.js'))) {
      continue;
    }
    try {
      const mod = nodeRequire(candidate) as Partial<OrtRuntimeLike>;
      if (mod?.InferenceSession?.create && mod?.Tensor) {
        return mod as OrtRuntimeLike;
      }
    } catch {
      // Try next candidate or fall back to WASM
    }
  }
  return null;
}

async function ensureOnnxReady(): Promise<boolean> {
  if (onnxEngine.getStatus().available) return true;
  if (initAttempted && !initPromise) return false;
  if (initPromise) return initPromise;

  initAttempted = true;
  initPromise = (async () => {
    try {
      const modelsDir = join(pluginDir, 'models');
      const manifestPath = join(modelsDir, 'model-manifest.json');
      const manifest = JSON.parse(readFileSync(manifestPath, 'utf-8')) as OnnxModelManifest;
      const modelPath = join(modelsDir, manifest.onnxFile);
      const tokenizerJsonText = manifest.tokenizerFile
        ? readFileSync(join(modelsDir, manifest.tokenizerFile), 'utf-8')
        : undefined;
      const vocabText =
        !tokenizerJsonText && manifest.vocabFile
          ? readFileSync(join(modelsDir, manifest.vocabFile), 'utf-8')
          : undefined;

      const nativeOrt = loadNativeOrtRuntime();
      if (nativeOrt) {
        try {
          const ok = await onnxEngine.initFromBuffers({
            manifest,
            modelPath,
            vocabText,
            tokenizerJsonText,
            ortRuntime: nativeOrt,
            backend: 'native',
            sessionOptions: {
              executionProviders: ['cpu'],
              graphOptimizationLevel: 'all',
              intraOpNumThreads: 1,
              interOpNumThreads: 1,
              executionMode: 'sequential',
            },
          });
          if (ok) return true;
        } catch (nativeErr) {
          initError = `native fallback: ${nativeErr instanceof Error ? nativeErr.message : String(nativeErr)}`;
        }
      }

      const ortDir = join(pluginDir, 'ort');
      const mjsPath = join(ortDir, 'ort-wasm-simd-threaded.mjs');
      const wasmPath = join(ortDir, 'ort-wasm-simd-threaded.wasm');

      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      if (existsSync(mjsPath) && existsSync(wasmPath)) {
        ort.env.wasm.wasmPaths = {
          mjs: pathToFileURL(mjsPath).href,
          wasm: wasmPath,
        };
      } else {
        ort.env.wasm.wasmPaths = pathToFileURL(`${ortDir}/`).href;
      }

      const modelBytes = new Uint8Array(readFileSync(modelPath));
      return await onnxEngine.initFromBuffers({
        manifest,
        modelBytes,
        vocabText,
        tokenizerJsonText,
        backend: 'wasm',
      });
    } catch (err) {
      initError = err instanceof Error ? err.message : String(err);
      return false;
    } finally {
      initPromise = null;
    }
  })();

  return initPromise;
}

const analysisQueue = new SerialAnalysisQueue<
  AnalyzePayload,
  { result: DetectionResult; cueProbs?: number[] }
>({
  run: async (job, shouldCancel) => {
    const desktopPayload: AnalyzePayload = {
      ...job.payload,
      config: {
        ...job.payload.config,
        enableChromeAI: false,
      },
    };

    if (desktopPayload.config.enableOnnxModel) {
      await ensureOnnxReady();
    }

    const isNative = onnxEngine.getStatus().backend === 'native';
    const result = await analyzeVideoOnDevice(desktopPayload, onnxEngine, {
      shouldCancel,
      yieldMs: isNative ? 25 : 60,
    });
    const capturedProbs = onnxEngine.getLastCueProbs?.() ?? null;
    if (!result.stats.onnxModelLoaded && initError && !result.stats.onnxError) {
      result.stats.onnxError = initError;
    }

    return {
      result,
      cueProbs: capturedProbs ? Array.from(capturedProbs) : undefined,
    };
  },
  onResult: (requestId, output) => {
    const resp: WorkerResponse = {
      requestId,
      ok: true,
      result: output.result,
      cueProbs: output.cueProbs,
    };
    parentPort?.postMessage(resp);
  },
  onCancelled: (requestId) => {
    const resp: WorkerResponse = {
      requestId,
      ok: false,
      cancelled: true,
    };
    parentPort?.postMessage(resp);
  },
  onError: (requestId, error) => {
    const resp: WorkerResponse = {
      requestId,
      ok: false,
      error,
    };
    parentPort?.postMessage(resp);
  },
});

parentPort?.on('message', (msg: WorkerMessage) => {
  if (msg.type === 'cancel') {
    if (msg.requestId !== undefined) {
      analysisQueue.cancelRequest(msg.requestId);
    } else if (msg.ownerKey) {
      analysisQueue.cancelOwner(msg.ownerKey);
    }
    return;
  }

  analysisQueue.enqueue({
    requestId: msg.requestId,
    ownerKey: msg.ownerKey,
    payload: msg.payload,
  });
});
