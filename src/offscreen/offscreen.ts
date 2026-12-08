import { analyzeVideoOnDevice } from '../ai/engine.ts';
import { isChromeAiAvailable } from '../ai/chrome-ai.ts';
import type { AnalyzePayload, DetectionResult, RuntimeMessage } from '../types/index.ts';

interface WorkerResponse {
  requestId: number;
  ok: boolean;
  result?: DetectionResult;
  error?: string;
}

let worker: Worker | null = null;
let nextReqId = 1;
const pending = new Map<
  number,
  { resolve: (r: DetectionResult) => void; reject: (e: Error) => void }
>();

function getWorker(): Worker | null {
  if (worker) return worker;
  try {
    worker = new Worker(chrome.runtime.getURL('worker.js'), { type: 'module' });
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const { requestId, ok, result, error } = event.data;
      const entry = pending.get(requestId);
      if (!entry) return;
      pending.delete(requestId);
      if (ok && result) {
        entry.resolve(result);
      } else {
        entry.reject(new Error(error ?? 'Worker inference failed'));
      }
    };
    worker.onerror = (err) => {
      console.warn('[BiliSkip] Worker error:', err);
      for (const [, entry] of pending) {
        entry.reject(new Error('Worker crashed'));
      }
      pending.clear();
      worker = null;
    };
    return worker;
  } catch {
    return null;
  }
}

async function runAnalysis(payload: AnalyzePayload): Promise<DetectionResult> {
  // If Chrome Built-in AI is enabled and available in the offscreen window context,
  // run directly in the offscreen document so `LanguageModel` is accessible;
  // otherwise offload compute to the dedicated Web Worker.
  const canUseWindowChromeAi = payload.config.enableChromeAI && (await isChromeAiAvailable());
  if (canUseWindowChromeAi) {
    return analyzeVideoOnDevice(payload);
  }

  const w = getWorker();
  if (!w) {
    return analyzeVideoOnDevice(payload);
  }

  const requestId = nextReqId++;
  return new Promise<DetectionResult>((resolve, reject) => {
    pending.set(requestId, { resolve, reject });
    w.postMessage({ requestId, payload });
  });
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
  if (msg.type !== 'OFFSCREEN_ANALYZE') return false;

  runAnalysis(msg.payload)
    .then((result) => sendResponse({ ok: true, result }))
    .catch((err) =>
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      }),
    );
  return true;
});
