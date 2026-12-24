import * as esbuild from 'esbuild';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');
const outDir = resolve(rootDir, 'dist-bililoader');
const shouldInstall = process.argv.includes('--install');
const isPortable = process.argv.includes('--portable');

function readArgValue(flag) {
  const idx = process.argv.indexOf(flag);
  if (idx !== -1 && process.argv[idx + 1]) {
    return process.argv[idx + 1];
  }
  return null;
}

const packNativeRuntimesDir = readArgValue('--pack-native-runtimes');
const releaseRepo = readArgValue('--repo') || 'wsyzxjn/biliskip';
const pluginManifest = JSON.parse(
  readFileSync(resolve(rootDir, 'src/bililoader/manifest.json'), 'utf-8'),
);
const releaseTag = readArgValue('--release-tag') || `v${pluginManifest.version}`;

function resolveInstallDir() {
  const customDest = readArgValue('--dest');
  if (customDest) return resolve(customDest);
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

  if (!isPortable) {
    copyNativeOrtRuntime(process.platform, process.arch, join(outDir, 'ort-node'));
  } else {
    console.log('[BiliSkip] Portable mode enabled: omitting bundled ort-node/ (using WASM fallback + on-demand native runtime).');
  }
}

function copyJsFilesOnly(srcDir, dstDir) {
  mkdirSync(dstDir, { recursive: true });
  for (const name of readdirSync(srcDir)) {
    if (name.endsWith('.js') || name === 'package.json') {
      cpSync(join(srcDir, name), join(dstDir, name));
    }
  }
}

function shouldSkipNativeBinary(platform, fileName) {
  if (platform === 'darwin' && /^libonnxruntime\.1\.\d+\.\d+\.dylib$/.test(fileName)) {
    return true;
  }
  if (platform === 'win32' && (fileName === 'DirectML.dll' || fileName === 'dxcompiler.dll')) {
    return true;
  }
  return false;
}

function copyNativeOrtRuntime(platform, arch, ortNodeDst) {
  const ortNodeRoot = resolve(rootDir, 'node_modules/onnxruntime-node');
  const ortCommonRoot = resolve(rootDir, 'node_modules/onnxruntime-common');
  const nativeBinSrc = join(ortNodeRoot, 'bin', 'napi-v6', platform, arch);

  if (!existsSync(join(nativeBinSrc, 'onnxruntime_binding.node')) || !existsSync(ortCommonRoot)) {
    console.log(`[BiliSkip] Native onnxruntime-node unavailable for ${platform}/${arch}, using WASM fallback.`);
    return false;
  }

  const nativeBinDst = join(ortNodeDst, 'bin', 'napi-v6', platform, arch);
  mkdirSync(nativeBinDst, { recursive: true });

  cpSync(join(ortNodeRoot, 'package.json'), join(ortNodeDst, 'package.json'));
  copyJsFilesOnly(join(ortNodeRoot, 'dist'), join(ortNodeDst, 'dist'));

  for (const file of readdirSync(nativeBinSrc)) {
    if (shouldSkipNativeBinary(platform, file)) {
      continue;
    }
    cpSync(join(nativeBinSrc, file), join(nativeBinDst, file));
  }

  const commonDst = join(ortNodeDst, 'node_modules', 'onnxruntime-common');
  mkdirSync(commonDst, { recursive: true });
  cpSync(join(ortCommonRoot, 'package.json'), join(commonDst, 'package.json'));
  copyJsFilesOnly(join(ortCommonRoot, 'dist', 'cjs'), join(commonDst, 'dist', 'cjs'));
  console.log(`[BiliSkip] Bundled native onnxruntime-node (${platform}/${arch}) -> ${ortNodeDst}`);
  return true;
}

function packAllNativeRuntimes(outputDirPath) {
  const ortNodeRoot = resolve(rootDir, 'node_modules/onnxruntime-node');
  const ortPkgPath = join(ortNodeRoot, 'package.json');
  const napiRoot = join(ortNodeRoot, 'bin', 'napi-v6');
  if (!existsSync(ortPkgPath) || !existsSync(napiRoot)) {
    throw new Error('onnxruntime-node is not installed; cannot pack native runtimes.');
  }

  const ortPkg = JSON.parse(readFileSync(ortPkgPath, 'utf-8'));
  const ortVersion = String(ortPkg.version || '').trim();
  if (!ortVersion) {
    throw new Error('Missing onnxruntime-node version.');
  }

  const resolvedOut = resolve(outputDirPath);
  mkdirSync(resolvedOut, { recursive: true });

  const targets = {};
  const platforms = readdirSync(napiRoot, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();

  for (const platform of platforms) {
    const platformDir = join(napiRoot, platform);
    const arches = readdirSync(platformDir, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name)
      .sort();

    for (const arch of arches) {
      const target = `${platform}-${arch}`;
      const stageDir = join(resolvedOut, `.stage-${target}`);
      rmSync(stageDir, { recursive: true, force: true });

      try {
        const ok = copyNativeOrtRuntime(platform, arch, stageDir);
        if (!ok) continue;

        const fileName = `biliskip-ort-node-${target}.tar.gz`;
        const archivePath = join(resolvedOut, fileName);
        rmSync(archivePath, { force: true });

        execFileSync('tar', ['-czf', archivePath, '-C', stageDir, '.'], {
          env: { ...process.env, COPYFILE_DISABLE: '1' },
        });

        const archiveBytes = readFileSync(archivePath);
        const sha256 = createHash('sha256').update(archiveBytes).digest('hex');
        const size = statSync(archivePath).size;
        targets[target] = {
          file: fileName,
          url: `https://github.com/${releaseRepo}/releases/download/${encodeURIComponent(releaseTag)}/${fileName}`,
          sha256,
          size,
        };
        console.log(
          `[BiliSkip] Packed native runtime ${fileName} (${(size / (1024 * 1024)).toFixed(2)} MB, sha256=${sha256.slice(0, 12)}...)`,
        );
      } finally {
        rmSync(stageDir, { recursive: true, force: true });
      }
    }
  }

  const targetKeys = Object.keys(targets);
  if (targetKeys.length === 0) {
    throw new Error('No native onnxruntime-node binaries found to pack.');
  }

  const runtimeManifest = {
    ortVersion,
    releaseTag,
    repo: releaseRepo,
    targets,
  };
  writeFileSync(
    join(outDir, 'ort-runtime-manifest.json'),
    JSON.stringify(runtimeManifest, null, 2) + '\n',
    'utf-8',
  );
  console.log(
    `[BiliSkip] Wrote ort-runtime-manifest.json (ort v${ortVersion}, ${targetKeys.length} targets: ${targetKeys.join(', ')})`,
  );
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

  if (packNativeRuntimesDir) {
    packAllNativeRuntimes(packNativeRuntimesDir);
  }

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
