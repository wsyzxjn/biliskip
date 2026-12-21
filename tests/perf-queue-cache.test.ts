import assert from 'node:assert/strict';
import test from 'node:test';
import { AnalysisCancelledError, createLocalOnnxAdapter } from '../src/ai/onnx-adapter.ts';
import { SerialAnalysisQueue } from '../src/ai/worker-queue.ts';
import {
  AnalysisResultCache,
  buildAnalysisCacheKey,
  isCacheableResult,
} from '../src/shared/cache.ts';
import { onnxBackendLabel } from '../src/shared/meta.ts';
import {
  DEFAULT_CONFIG,
  type AnalyzePayload,
  type DetectionResult,
} from '../src/types/index.ts';

function makeSamplePayload(bvid: string, cid = 100): AnalyzePayload {
  return {
    video: { bvid, aid: 1, cid, title: 'test', duration: 300, page: 1 },
    subtitles: [{ from: 1, to: 5, content: '测试字幕' }],
    danmaku: [],
    comments: [],
    config: { ...DEFAULT_CONFIG },
  };
}

function makeSampleResult(bvid: string, onnxModelLoaded = true): DetectionResult {
  return {
    bvid,
    cid: 100,
    segments: [],
    stats: {
      engineUsed: '多信号融合',
      subtitleCount: 1,
      danmakuCount: 0,
      commentCount: 0,
      elapsedMs: 12,
      chromeAiAvailable: false,
      onnxModelLoaded,
    },
    analyzedAt: 1000,
  };
}

test('AnalysisResultCache enforces LRU limit, TTL expiration, and serialization roundtrip', () => {
  const cache = new AnalysisResultCache({ maxEntries: 2, ttlMs: 1000 });
  cache.set('k1', makeSampleResult('BV1'), 100);
  cache.set('k2', makeSampleResult('BV2'), 200);
  assert.equal(cache.get('k1', 300)?.bvid, 'BV1');
  cache.set('k3', makeSampleResult('BV3'), 400);

  assert.equal(cache.size, 2);
  assert.equal(cache.get('k2', 450), null);
  assert.equal(cache.get('k1', 450)?.bvid, 'BV1');
  assert.equal(cache.get('k3', 450)?.bvid, 'BV3');

  const serialized = cache.serialize(500);
  const restored = new AnalysisResultCache({ maxEntries: 2, ttlMs: 1000 });
  restored.load(serialized, 1200);
  assert.equal(restored.get('k1', 1200), null);
  assert.equal(restored.get('k3', 1200)?.bvid, 'BV3');

  const payload = makeSamplePayload('BV1');
  assert.equal(isCacheableResult(payload, makeSampleResult('BV1', true)), true);
  assert.equal(isCacheableResult(payload, makeSampleResult('BV1', false)), false);
  assert.notEqual(
    buildAnalysisCacheKey(payload),
    buildAnalysisCacheKey({ ...payload, config: { ...payload.config, minConfidence: 0.65 } }),
  );
});

test('SerialAnalysisQueue runs strictly serially and supersedes stale owner jobs', async () => {
  let activeCount = 0;
  let maxConcurrency = 0;
  const resolved: Array<{ id: number; val: string }> = [];
  const cancelled: number[] = [];
  const errors: Array<{ id: number; msg: string }> = [];

  const queue = new SerialAnalysisQueue<string, string>({
    run: async (job, shouldCancel) => {
      activeCount++;
      maxConcurrency = Math.max(maxConcurrency, activeCount);
      try {
        for (let step = 0; step < 4; step++) {
          if (shouldCancel()) throw new AnalysisCancelledError();
          await new Promise((r) => setTimeout(r, 15));
        }
        return `done:${job.payload}`;
      } finally {
        activeCount--;
      }
    },
    onResult: (id, val) => resolved.push({ id, val }),
    onCancelled: (id) => cancelled.push(id),
    onError: (id, msg) => errors.push({ id, msg }),
  });

  queue.enqueue({ requestId: 1, ownerKey: 'A', payload: 'A1' });
  queue.enqueue({ requestId: 2, ownerKey: 'B', payload: 'B1' });
  await new Promise((r) => setTimeout(r, 10));
  queue.enqueue({ requestId: 3, ownerKey: 'A', payload: 'A2' });

  await new Promise((r) => setTimeout(r, 220));

  assert.equal(maxConcurrency, 1);
  assert.deepEqual(errors, []);
  assert.deepEqual(cancelled, [1]);
  assert.deepEqual(resolved, [
    { id: 2, val: 'done:B1' },
    { id: 3, val: 'done:A2' },
  ]);
});

test('LocalOnnxEngine honors cooperative cancellation between chunks', async () => {
  let runCalls = 0;
  const fakeRuntime = {
    InferenceSession: {
      create: async () => ({
        inputNames: ['input_ids', 'attention_mask'],
        outputNames: ['logits'],
        run: async (feeds: Record<string, { data: unknown }>) => {
          runCalls++;
          const ids = feeds.input_ids.data as BigInt64Array;
          return { logits: { data: new Float32Array(ids.length * 2) } };
        },
      }),
    },
    Tensor: class {
      data: unknown;
      constructor(_type: 'float32' | 'int64', data: Float32Array | BigInt64Array) {
        this.data = data;
      }
    },
  };

  const engine = createLocalOnnxAdapter();
  await engine.initFromBuffers({
    manifest: {
      name: 'FakeLong',
      version: '1.0.0',
      architecture: 'long-context-token-v1',
      onnxFile: 'fake.onnx',
      maxLength: 16,
    },
    modelPath: 'fake.onnx',
    tokenizerJsonText: JSON.stringify({
      added_tokens: [
        { id: 0, content: '<pad>', special: true },
        { id: 1, content: '<eos>', special: true },
        { id: 2, content: '<bos>', special: true },
        { id: 3, content: '<unk>', special: true },
      ],
      model: {
        type: 'BPE',
        vocab: { '<pad>': 0, '<eos>': 1, '<bos>': 2, '<unk>': 3, a: 4, b: 5 },
        merges: [],
      },
    }),
    ortRuntime: fakeRuntime,
    backend: 'native',
  });

  assert.equal(engine.getStatus().backend, 'native');
  const cues = Array.from({ length: 40 }, (_, i) => ({
    from: i * 2,
    to: i * 2 + 2,
    content: 'ab ab',
  }));

  await assert.rejects(
    () =>
      engine.scoreCues(cues, 100, undefined, {
        shouldCancel: () => runCalls >= 2,
        yieldMs: 0,
      }),
    (err: unknown) => err instanceof AnalysisCancelledError,
  );
  assert.equal(runCalls, 2);
});

test('LocalOnnxEngine selects WebGPU when available and falls back cleanly to WASM on init or runtime error', async () => {
  assert.equal(onnxBackendLabel('webgpu'), 'WebGPU');
  assert.equal(onnxBackendLabel('native'), '原生');
  assert.equal(onnxBackendLabel('wasm'), 'WASM');
  assert.equal(onnxBackendLabel('none'), '');

  const manifest = {
    name: 'FakeQ4',
    version: '2.4.0',
    architecture: 'long-context-token-v1',
    onnxFile: 'fake.onnx',
    tokenizerFile: 'tokenizer.json',
    maxLength: 16,
  };
  const tokenizerJson = JSON.stringify({
    added_tokens: [
      { id: 0, content: '<pad>', special: true },
      { id: 1, content: '<eos>', special: true },
      { id: 2, content: '<bos>', special: true },
      { id: 3, content: '<unk>', special: true },
    ],
    model: {
      type: 'BPE',
      vocab: { '<pad>': 0, '<eos>': 1, '<bos>': 2, '<unk>': 3, a: 4 },
      merges: [],
    },
  });

  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL) => {
    const s = String(url);
    if (s.endsWith('model-manifest.json')) {
      return new Response(JSON.stringify(manifest), { status: 200 });
    }
    if (s.endsWith('tokenizer.json')) {
      return new Response(tokenizerJson, { status: 200 });
    }
    return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
  }) as typeof fetch;

  class FakeTensor {
    data: unknown;
    constructor(_type: 'float32' | 'int64', data: Float32Array | BigInt64Array) {
      this.data = data;
    }
  }

  try {
    const seenWebGpuOpts: Array<Record<string, unknown> | undefined> = [];
    const seenWasmOpts: Array<Record<string, unknown> | undefined> = [];

    const makeRuntime = (
      sink: Array<Record<string, unknown> | undefined>,
      opts?: { failCreate?: boolean; failRun?: boolean },
    ) => ({
      InferenceSession: {
        create: async (_src: string | Uint8Array, sessionOptions?: Record<string, unknown>) => {
          sink.push(sessionOptions);
          if (opts?.failCreate) throw new Error('WebGPU shader compile failed');
          return {
            inputNames: ['input_ids', 'attention_mask'],
            outputNames: ['logits'],
            run: async (feeds: Record<string, { data: unknown }>) => {
              if (opts?.failRun) throw new Error('GPUDevice lost');
              const ids = feeds.input_ids.data as BigInt64Array;
              return { logits: { data: new Float32Array(ids.length * 2) } };
            },
          };
        },
      },
      Tensor: FakeTensor,
    });

    // 1. WebGPU create failure -> automatic fallback to WASM
    const fallbackEngine = createLocalOnnxAdapter({
      resolveAssetUrl: (p) => `chrome-extension://test/${p}`,
      loadWebGpuRuntime: async () => makeRuntime(seenWebGpuOpts, { failCreate: true }),
      wasmRuntime: makeRuntime(seenWasmOpts),
    });
    assert.equal(await fallbackEngine.init(), true);
    assert.equal(fallbackEngine.getStatus().backend, 'wasm');
    assert.deepEqual(seenWebGpuOpts[0]?.executionProviders, ['webgpu']);
    assert.deepEqual(seenWasmOpts[0]?.executionProviders, ['wasm']);

    // 2. WebGPU succeeds on init, then fails at runtime (GPU device lost) -> next init falls back to WASM
    let webGpuLoadCount = 0;
    const runtimeFailEngine = createLocalOnnxAdapter({
      resolveAssetUrl: (p) => `chrome-extension://test/${p}`,
      loadWebGpuRuntime: async () => {
        webGpuLoadCount++;
        return makeRuntime([], { failRun: true });
      },
      wasmRuntime: makeRuntime([]),
    });
    assert.equal(await runtimeFailEngine.init(), true);
    assert.equal(runtimeFailEngine.getStatus().backend, 'webgpu');
    await assert.rejects(
      () => runtimeFailEngine.scoreCues([{ from: 0, to: 2, content: 'a' }], 10),
      /GPUDevice lost/,
    );
    assert.equal(runtimeFailEngine.getStatus().available, false);
    assert.equal(await runtimeFailEngine.init(), true);
    assert.equal(runtimeFailEngine.getStatus().backend, 'wasm');
    assert.equal(webGpuLoadCount, 1);
  } finally {
    globalThis.fetch = origFetch;
  }
});
