import * as ortWebGpu from 'onnxruntime-web/webgpu';
import type { OrtRuntimeLike } from './onnx-adapter.ts';

interface NavigatorWithGpu {
  gpu?: {
    requestAdapter(): Promise<unknown | null>;
  };
}

/**
 * Probes WebGPU adapter availability and configures the dedicated ONNX Runtime Web
 * WebGPU (Asyncify) runtime. Kept isolated from `onnx-adapter.ts` so Node/BiliLoader
 * and content scripts do not pay the bundle size of `onnxruntime-web/webgpu`.
 */
export async function loadWebGpuOrtRuntime(
  resolveAssetUrl: (path: string) => string | null,
): Promise<OrtRuntimeLike | null> {
  if (typeof navigator === 'undefined') return null;
  const gpu = (navigator as unknown as NavigatorWithGpu).gpu;
  if (!gpu || typeof gpu.requestAdapter !== 'function') return null;

  let adapter: unknown | null = null;
  try {
    adapter = await gpu.requestAdapter();
  } catch {
    return null;
  }
  if (!adapter) return null;

  const mjsUrl = resolveAssetUrl('ort/ort-wasm-simd-threaded.asyncify.mjs');
  const wasmUrl = resolveAssetUrl('ort/ort-wasm-simd-threaded.asyncify.wasm');
  if (!mjsUrl || !wasmUrl) return null;

  ortWebGpu.env.wasm.numThreads = 1;
  ortWebGpu.env.wasm.proxy = false;
  ortWebGpu.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: wasmUrl };

  return ortWebGpu as unknown as OrtRuntimeLike;
}
