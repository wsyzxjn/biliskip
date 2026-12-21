import * as esbuild from 'esbuild';
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');
const outDir = resolve(rootDir, 'dist-bililoader');
const shouldInstall = process.argv.includes('--install');

function resolveInstallDir() {
  const destIdx = process.argv.indexOf('--dest');
  if (destIdx !== -1 && process.argv[destIdx + 1]) {
    return resolve(process.argv[destIdx + 1]);
  }
  const profile =
    process.env.BILILOADER_PROFILE ||
    (process.platform === 'win32'
      ? join(process.env.APPDATA || join(homedir(), 'AppData', 'Roaming'), 'BiliLoader')
      : join(homedir(), '.config', 'BiliLoader'));
  return join(profile, 'plugins', 'biliskip');
}

function copyStaticAssets() {
  mkdirSync(join(outDir, 'src'), { recursive: true });
  mkdirSync(join(outDir, 'assets'), { recursive: true });
  mkdirSync(join(outDir, 'ort'), { recursive: true });

  cpSync(resolve(rootDir, 'src/bililoader/manifest.json'), join(outDir, 'manifest.json'));
  cpSync(resolve(rootDir, 'src/content/content.css'), join(outDir, 'assets', 'content.css'));
  cpSync(resolve(rootDir, 'src/bililoader/player.css'), join(outDir, 'assets', 'player.css'));

  const modelsDir = resolve(rootDir, 'models');
  if (existsSync(modelsDir)) {
    cpSync(modelsDir, join(outDir, 'models'), { recursive: true });
  }

  const ortSrcDir = resolve(rootDir, 'node_modules/onnxruntime-web/dist');
  for (const file of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) {
    const srcPath = join(ortSrcDir, file);
    if (existsSync(srcPath)) {
      cpSync(srcPath, join(outDir, 'ort', file));
    }
  }

  copyNativeOrtRuntime();
}

function copyJsFilesOnly(srcDir, dstDir) {
  mkdirSync(dstDir, { recursive: true });
  for (const name of readdirSync(srcDir)) {
    if (name.endsWith('.js') || name === 'package.json') {
      cpSync(join(srcDir, name), join(dstDir, name));
    }
  }
}

function copyNativeOrtRuntime() {
  const ortNodeRoot = resolve(rootDir, 'node_modules/onnxruntime-node');
  const ortCommonRoot = resolve(rootDir, 'node_modules/onnxruntime-common');
  const platform = process.platform;
  const arch = process.arch;
  const nativeBinSrc = join(ortNodeRoot, 'bin', 'napi-v6', platform, arch);

  if (!existsSync(join(nativeBinSrc, 'onnxruntime_binding.node')) || !existsSync(ortCommonRoot)) {
    console.log(`[BiliSkip] Native onnxruntime-node unavailable for ${platform}/${arch}, using WASM fallback.`);
    return;
  }

  const ortNodeDst = join(outDir, 'ort-node');
  const nativeBinDst = join(ortNodeDst, 'bin', 'napi-v6', platform, arch);
  mkdirSync(nativeBinDst, { recursive: true });

  cpSync(join(ortNodeRoot, 'package.json'), join(ortNodeDst, 'package.json'));
  copyJsFilesOnly(join(ortNodeRoot, 'dist'), join(ortNodeDst, 'dist'));

  for (const file of readdirSync(nativeBinSrc)) {
    if (platform === 'darwin' && /^libonnxruntime\.1\.\d+\.\d+\.dylib$/.test(file)) {
      continue;
    }
    cpSync(join(nativeBinSrc, file), join(nativeBinDst, file));
  }

  const commonDst = join(ortNodeDst, 'node_modules', 'onnxruntime-common');
  mkdirSync(commonDst, { recursive: true });
  cpSync(join(ortCommonRoot, 'package.json'), join(commonDst, 'package.json'));
  copyJsFilesOnly(join(ortCommonRoot, 'dist', 'cjs'), join(commonDst, 'dist', 'cjs'));
  console.log(`[BiliSkip] Bundled native onnxruntime-node (${platform}/${arch}) -> ort-node/`);
}

async function buildPlugin() {
  rmSync(outDir, { recursive: true, force: true });
  copyStaticAssets();

  await Promise.all([
    esbuild.build({
      entryPoints: [resolve(rootDir, 'src/bililoader/main.ts')],
      outfile: join(outDir, 'src', 'main.js'),
      bundle: true,
      platform: 'node',
      format: 'cjs',
      target: 'node16',
      external: ['electron'],
      logLevel: 'info',
    }),
    esbuild.build({
      entryPoints: [resolve(rootDir, 'src/bililoader/ai-worker.ts')],
      outfile: join(outDir, 'src', 'worker.mjs'),
      bundle: true,
      platform: 'node',
      format: 'esm',
      target: 'node16',
      logLevel: 'info',
    }),
    esbuild.build({
      entryPoints: [resolve(rootDir, 'src/bililoader/preload.ts')],
      outfile: join(outDir, 'src', 'preload.js'),
      bundle: true,
      platform: 'browser',
      format: 'iife',
      target: 'chrome108',
      external: ['electron'],
      logLevel: 'info',
    }),
    esbuild.build({
      entryPoints: [resolve(rootDir, 'src/bililoader/renderer.ts')],
      outfile: join(outDir, 'src', 'renderer.js'),
      bundle: true,
      platform: 'browser',
      format: 'esm',
      target: 'chrome108',
      logLevel: 'info',
    }),
  ]);

  console.log(`[BiliSkip] BiliLoader plugin built -> ${outDir}`);

  if (shouldInstall) {
    const installDir = resolveInstallDir();
    rmSync(installDir, { recursive: true, force: true });
    mkdirSync(dirname(installDir), { recursive: true });
    cpSync(outDir, installDir, { recursive: true });
    console.log(`[BiliSkip] Installed to ${installDir}`);
  }
}

buildPlugin().catch((err) => {
  console.error(err);
  process.exit(1);
});
