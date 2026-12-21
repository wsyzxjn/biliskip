import { analyzeVideoOnDevice } from '../ai/engine.ts';
import { isChromeAiAvailable } from '../ai/chrome-ai.ts';
import type { AnalyzePayload, DetectionResult, RuntimeMessage } from '../types/index.ts';

interface WorkerResponse {
  requestId: number;
  ok: boolean;
  cancelled?: boolean;
  result?: DetectionResult;
  error?: string;
}

interface AnalysisOutcome {
  result?: DetectionResult;
  cancelled?: boolean;
}

let worker: Worker | null = null;
let nextReqId = 1;
const pending = new Map<
  number,
  { resolve: (r: AnalysisOutcome) => void; reject: (e: Error) => void }
>();

function getWorker(): Worker | null {
  if (worker) return worker;
  try {
    worker = new Worker(chrome.runtime.getURL('worker.js'), { type: 'module' });
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const { requestId, ok, cancelled, result, error } = event.data;
      const entry = pending.get(requestId);
      if (!entry) return;
      pending.delete(requestId);
      if (cancelled) {
        entry.resolve({ cancelled: true });
      } else if (ok && result) {
        entry.resolve({ result });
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

async function runAnalysis(payload: AnalyzePayload, ownerKey?: string): Promise<AnalysisOutcome> {
  // If Chrome Built-in AI is enabled and available in the offscreen window context,
  // run directly in the offscreen document so `LanguageModel` is accessible;
  // otherwise offload compute to the dedicated Web Worker.
  const canUseWindowChromeAi = payload.config.enableChromeAI && (await isChromeAiAvailable());
  if (canUseWindowChromeAi) {
    return { result: await analyzeVideoOnDevice(payload) };
  }

  const w = getWorker();
  if (!w) {
    return { result: await analyzeVideoOnDevice(payload) };
  }

  const requestId = nextReqId++;
  return new Promise<AnalysisOutcome>((resolve, reject) => {
    pending.set(requestId, { resolve, reject });
    w.postMessage({ type: 'analyze', requestId, ownerKey, payload });
  });
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
  if (msg.type === 'OFFSCREEN_CANCEL') {
    worker?.postMessage({ type: 'cancel', ownerKey: msg.ownerKey });
    sendResponse({ ok: true });
    return true;
  }

  if (msg.type !== 'OFFSCREEN_ANALYZE') return false;

  runAnalysis(msg.payload, msg.ownerKey)
    .then((outcome) => {
      if (outcome.cancelled) {
        sendResponse({ ok: false, cancelled: true });
      } else {
        sendResponse({ ok: true, result: outcome.result });
      }
    })
    .catch((err) =>
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      }),
    );
  return true;
});
