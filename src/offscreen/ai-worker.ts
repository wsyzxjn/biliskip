import { analyzeVideoOnDevice } from '../ai/engine.ts';
import type { AnalyzePayload, DetectionResult } from '../types/index.ts';

interface WorkerRequest {
  requestId: number;
  payload: AnalyzePayload;
}

interface WorkerResponse {
  requestId: number;
  ok: boolean;
  result?: DetectionResult;
  error?: string;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const { requestId, payload } = event.data;
  try {
    const result = await analyzeVideoOnDevice(payload);
    const resp: WorkerResponse = { requestId, ok: true, result };
    self.postMessage(resp);
  } catch (err) {
    const resp: WorkerResponse = {
      requestId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(resp);
  }
};
