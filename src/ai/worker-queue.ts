import { AnalysisCancelledError } from './onnx-adapter.ts';

export interface QueuedJob<TPayload> {
  requestId: number;
  ownerKey?: string;
  payload: TPayload;
}

export interface QueueHandlers<TPayload, TResult> {
  run: (job: QueuedJob<TPayload>, shouldCancel: () => boolean) => Promise<TResult>;
  onResult: (requestId: number, result: TResult) => void;
  onCancelled: (requestId: number) => void;
  onError: (requestId: number, message: string) => void;
}

/**
 * Single-flight serial execution queue with per-owner superseding and cooperative cancellation.
 * Shared by both BiliLoader Node `worker_threads` and Chrome MV3 Offscreen Web Worker so
 * `session.run()` is never called concurrently and switching/closing videos stops stale work fast.
 */
export class SerialAnalysisQueue<TPayload, TResult> {
  private queue: Array<QueuedJob<TPayload>> = [];
  private activeJob: QueuedJob<TPayload> | null = null;
  private cancelledIds = new Set<number>();
  private draining = false;
  private handlers: QueueHandlers<TPayload, TResult>;

  constructor(handlers: QueueHandlers<TPayload, TResult>) {
    this.handlers = handlers;
  }

  enqueue(job: QueuedJob<TPayload>): void {
    if (job.ownerKey) {
      this.cancelOwner(job.ownerKey);
    }
    this.queue.push(job);
    void this.drain();
  }

  cancelRequest(requestId: number): void {
    this.cancelledIds.add(requestId);
    const idx = this.queue.findIndex((item) => item.requestId === requestId);
    if (idx >= 0) {
      this.queue.splice(idx, 1);
      this.cancelledIds.delete(requestId);
      this.handlers.onCancelled(requestId);
    }
  }

  cancelOwner(ownerKey: string): void {
    if (!ownerKey) return;
    if (this.activeJob && this.activeJob.ownerKey === ownerKey) {
      this.cancelledIds.add(this.activeJob.requestId);
    }
    const kept: Array<QueuedJob<TPayload>> = [];
    for (const queued of this.queue) {
      if (queued.ownerKey === ownerKey) {
        this.cancelledIds.delete(queued.requestId);
        this.handlers.onCancelled(queued.requestId);
      } else {
        kept.push(queued);
      }
    }
    this.queue = kept;
  }

  private async drain(): Promise<void> {
    if (this.draining) return;
    this.draining = true;
    try {
      while (this.queue.length > 0) {
        const job = this.queue.shift()!;
        if (this.cancelledIds.has(job.requestId)) {
          this.cancelledIds.delete(job.requestId);
          this.handlers.onCancelled(job.requestId);
          continue;
        }
        this.activeJob = job;
        const shouldCancel = () => this.cancelledIds.has(job.requestId);
        try {
          const result = await this.handlers.run(job, shouldCancel);
          if (shouldCancel()) {
            this.handlers.onCancelled(job.requestId);
          } else {
            this.handlers.onResult(job.requestId, result);
          }
        } catch (err) {
          if (err instanceof AnalysisCancelledError || shouldCancel()) {
            this.handlers.onCancelled(job.requestId);
          } else {
            this.handlers.onError(
              job.requestId,
              err instanceof Error ? err.message : String(err),
            );
          }
        } finally {
          this.activeJob = null;
          this.cancelledIds.delete(job.requestId);
        }
      }
    } finally {
      this.draining = false;
    }
  }
}
