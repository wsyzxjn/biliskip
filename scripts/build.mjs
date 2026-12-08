import * as esbuild from 'esbuild';
import { cpSync, mkdirSync, rmSync, existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');
const distDir = resolve(rootDir, 'dist');
const isWatch = process.argv.includes('--watch');

function copyStaticAssets() {
  mkdirSync(distDir, { recursive: true });
  cpSync(resolve(rootDir, 'manifest.json'), resolve(distDir, 'manifest.json'));
  cpSync(resolve(rootDir, 'src/content/content.css'), resolve(distDir, 'content.css'));
  cpSync(resolve(rootDir, 'src/popup/popup.html'), resolve(distDir, 'popup.html'));
  cpSync(resolve(rootDir, 'src/popup/popup.css'), resolve(distDir, 'popup.css'));
  cpSync(resolve(rootDir, 'src/collector/collector.html'), resolve(distDir, 'collector.html'));
  cpSync(resolve(rootDir, 'src/collector/collector.css'), resolve(distDir, 'collector.css'));
  cpSync(resolve(rootDir, 'src/offscreen/offscreen.html'), resolve(distDir, 'offscreen.html'));

  const iconsDir = resolve(rootDir, 'icons');
  if (existsSync(iconsDir)) {
    cpSync(iconsDir, resolve(distDir, 'icons'), { recursive: true });
  }

  const modelsDir = resolve(rootDir, 'models');
  if (existsSync(modelsDir)) {
    cpSync(modelsDir, resolve(distDir, 'models'), { recursive: true });
  }

  // Bundle onnxruntime-web WASM runtime files locally so inference is 100% offline.
  const ortSrcDir = resolve(rootDir, 'node_modules/onnxruntime-web/dist');
  const ortDstDir = resolve(distDir, 'ort');
  mkdirSync(ortDstDir, { recursive: true });
  for (const file of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) {
    const srcPath = resolve(ortSrcDir, file);
    if (existsSync(srcPath)) {
      cpSync(srcPath, resolve(ortDstDir, file));
    }
  }
}

const commonOptions = {
  bundle: true,
  sourcemap: true,
  target: ['chrome120'],
  logLevel: 'info',
};

const builds = [
  {
    ...commonOptions,
    entryPoints: [resolve(rootDir, 'src/content/index.ts')],
    outfile: resolve(distDir, 'content.js'),
    format: 'iife',
  },
  {
    ...commonOptions,
    entryPoints: [resolve(rootDir, 'src/background/service-worker.ts')],
    outfile: resolve(distDir, 'background.js'),
    format: 'esm',
  },
  {
    ...commonOptions,
    entryPoints: [resolve(rootDir, 'src/offscreen/offscreen.ts')],
    outfile: resolve(distDir, 'offscreen.js'),
    format: 'esm',
  },
  {
    ...commonOptions,
    entryPoints: [resolve(rootDir, 'src/offscreen/ai-worker.ts')],
    outfile: resolve(distDir, 'worker.js'),
    format: 'esm',
  },
  {
    ...commonOptions,
    entryPoints: [resolve(rootDir, 'src/popup/popup.ts')],
    outfile: resolve(distDir, 'popup.js'),
    format: 'esm',
  },
  {
    ...commonOptions,
    entryPoints: [resolve(rootDir, 'src/collector/collector.ts')],
    outfile: resolve(distDir, 'collector.js'),
    format: 'esm',
  },
];

async function run() {
  if (!isWatch) {
    rmSync(distDir, { recursive: true, force: true });
  }
  copyStaticAssets();

  if (isWatch) {
    const contexts = await Promise.all(builds.map((cfg) => esbuild.context(cfg)));
    await Promise.all(contexts.map((ctx) => ctx.watch()));
    console.log('[BiliSkip] Watching for changes...');
  } else {
    await Promise.all(builds.map((cfg) => esbuild.build(cfg)));
    console.log('[BiliSkip] Build complete -> dist/');
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
