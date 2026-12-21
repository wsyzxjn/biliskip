import { analyzeVideoOnDevice } from '../ai/engine.ts';
import { AnalysisCancelledError, createLocalOnnxAdapter } from '../ai/onnx-adapter.ts';
import { loadWebGpuOrtRuntime } from '../ai/webgpu-runtime.ts';
import { SerialAnalysisQueue } from '../ai/worker-queue.ts';
import type { AnalyzePayload, DetectionResult } from '../types/index.ts';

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
  error?: string;
}

const onnxEngine = createLocalOnnxAdapter({
  loadWebGpuRuntime: loadWebGpuOrtRuntime,
});

const analysisQueue = new SerialAnalysisQueue<AnalyzePayload, DetectionResult>({
  run: async (job, shouldCancel) => {
    if (job.payload.config.enableOnnxModel) {
      await onnxEngine.init();
      if (shouldCancel()) {
        throw new AnalysisCancelledError();
      }
    }
    const isWebGpu = onnxEngine.getStatus().backend === 'webgpu';
    return analyzeVideoOnDevice(job.payload, onnxEngine, {
      shouldCancel,
      yieldMs: isWebGpu ? 12 : 60,
    });
  },
  onResult: (requestId, result) => {
    const resp: WorkerResponse = { requestId, ok: true, result };
    self.postMessage(resp);
  },
  onCancelled: (requestId) => {
    const resp: WorkerResponse = { requestId, ok: false, cancelled: true };
    self.postMessage(resp);
  },
  onError: (requestId, error) => {
    const resp: WorkerResponse = { requestId, ok: false, error };
    self.postMessage(resp);
  },
});

self.onmessage = (event: MessageEvent<WorkerMessage>) => {
  const msg = event.data;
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
};
