import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  createReadStream,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { join, resolve, sep } from 'node:path';
import { promisify } from 'node:util';
import type { NativeRuntimeStatus } from './types.ts';

const execFileAsync = promisify(execFile);

export const ORT_RUNTIME_MANIFEST_FILE = 'ort-runtime-manifest.json';
export const INSTALLED_ORT_META_FILE = '.ort-runtime.json';
export const MAX_NATIVE_RUNTIME_BYTES = 40 * 1024 * 1024;

export interface OrtRuntimeTargetEntry {
  file: string;
  url: string;
  sha256: string;
  size: number;
}

export interface OrtRuntimeManifest {
  ortVersion: string;
  releaseTag?: string;
  repo?: string;
  targets: Record<string, OrtRuntimeTargetEntry>;
}

export interface InstalledOrtMeta {
  ortVersion: string;
  target: string;
  sha256?: string;
  installedAt?: string;
}

export interface NativeRuntimeResolvedState {
  target: string;
  source: 'bundled' | 'downloaded' | 'none';
  runtimeDir: string | null;
  manifest: OrtRuntimeManifest | null;
  targetEntry: OrtRuntimeTargetEntry | null;
  installedMeta: InstalledOrtMeta | null;
  needsUpdate: boolean;
  canDownload: boolean;
}

export function getRuntimeTarget(
  platform: string = process.platform,
  arch: string = process.arch,
): string {
  return `${platform}-${arch}`;
}

export function hasValidOrtNodeDir(
  dirPath: string,
  platform: string = process.platform,
  arch: string = process.arch,
): boolean {
  if (!dirPath) return false;
  const entryJs = join(dirPath, 'dist', 'index.js');
  const nativeBinding = join(dirPath, 'bin', 'napi-v6', platform, arch, 'onnxruntime_binding.node');
  return existsSync(entryJs) && existsSync(nativeBinding);
}

export function readOrtRuntimeManifest(pluginDir: string): OrtRuntimeManifest | null {
  const manifestPath = join(pluginDir, ORT_RUNTIME_MANIFEST_FILE);
  if (!existsSync(manifestPath)) return null;
  try {
    const parsed = JSON.parse(readFileSync(manifestPath, 'utf-8')) as Partial<OrtRuntimeManifest>;
    if (
      !parsed ||
      typeof parsed.ortVersion !== 'string' ||
      !parsed.ortVersion.trim() ||
      !parsed.targets ||
      typeof parsed.targets !== 'object'
    ) {
      return null;
    }
    return {
      ortVersion: parsed.ortVersion.trim(),
      releaseTag: typeof parsed.releaseTag === 'string' ? parsed.releaseTag : undefined,
      repo: typeof parsed.repo === 'string' ? parsed.repo : undefined,
      targets: parsed.targets as Record<string, OrtRuntimeTargetEntry>,
    };
  } catch {
    return null;
  }
}

export function readInstalledOrtMeta(runtimeDir: string): InstalledOrtMeta | null {
  const metaPath = join(runtimeDir, INSTALLED_ORT_META_FILE);
  if (!existsSync(metaPath)) return null;
  try {
    const parsed = JSON.parse(readFileSync(metaPath, 'utf-8')) as Partial<InstalledOrtMeta>;
    if (
      !parsed ||
      typeof parsed.ortVersion !== 'string' ||
      typeof parsed.target !== 'string'
    ) {
      return null;
    }
    return {
      ortVersion: parsed.ortVersion,
      target: parsed.target,
      sha256: typeof parsed.sha256 === 'string' ? parsed.sha256 : undefined,
      installedAt: typeof parsed.installedAt === 'string' ? parsed.installedAt : undefined,
    };
  } catch {
    return null;
  }
}

export function isValidTargetEntry(entry: unknown): entry is OrtRuntimeTargetEntry {
  if (!entry || typeof entry !== 'object') return false;
  const candidate = entry as Partial<OrtRuntimeTargetEntry>;
  if (typeof candidate.url !== 'string' || !candidate.url.startsWith('https://')) return false;
  if (typeof candidate.file !== 'string' || !candidate.file.trim()) return false;
  if (typeof candidate.sha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(candidate.sha256)) {
    return false;
  }
  if (typeof candidate.size !== 'number' || !Number.isFinite(candidate.size) || candidate.size <= 0) {
    return false;
  }
  return true;
}

export function resolveNativeRuntimeState(options: {
  pluginDir: string;
  dataDir: string;
  platform?: string;
  arch?: string;
}): NativeRuntimeResolvedState {
  const platform = options.platform ?? process.platform;
  const arch = options.arch ?? process.arch;
  const target = getRuntimeTarget(platform, arch);
  const manifest = readOrtRuntimeManifest(options.pluginDir);
  const rawEntry = manifest?.targets?.[target];
  const targetEntry = isValidTargetEntry(rawEntry) ? rawEntry : null;

  const bundledDir = join(options.pluginDir, 'ort-node');
  if (hasValidOrtNodeDir(bundledDir, platform, arch)) {
    return {
      target,
      source: 'bundled',
      runtimeDir: bundledDir,
      manifest,
      targetEntry,
      installedMeta: null,
      needsUpdate: false,
      canDownload: false,
    };
  }

  const downloadedDir = join(options.dataDir, 'ort-node');
  if (hasValidOrtNodeDir(downloadedDir, platform, arch)) {
    const installedMeta = readInstalledOrtMeta(downloadedDir);
    const matchesVersion =
      !manifest ||
      (installedMeta?.target === target && installedMeta.ortVersion === manifest.ortVersion);
    return {
      target,
      source: 'downloaded',
      runtimeDir: downloadedDir,
      manifest,
      targetEntry,
      installedMeta,
      needsUpdate: !matchesVersion && Boolean(targetEntry),
      canDownload: Boolean(targetEntry),
    };
  }

  return {
    target,
    source: 'none',
    runtimeDir: null,
    manifest,
    targetEntry,
    installedMeta: null,
    needsUpdate: false,
    canDownload: Boolean(targetEntry),
  };
}

export function buildNativeRuntimeStatus(
  resolved: NativeRuntimeResolvedState,
  options: {
    autoDownloadEnabled: boolean;
    activePhase?: 'downloading' | 'extracting' | null;
    downloadedBytes?: number;
    totalBytes?: number;
    lastError?: string | null;
  },
): NativeRuntimeStatus {
  const base: NativeRuntimeStatus = {
    target: resolved.target,
    phase: 'idle',
    source: resolved.source,
    ortVersion: resolved.manifest?.ortVersion,
    installedVersion:
      resolved.source === 'downloaded'
        ? (resolved.installedMeta?.ortVersion ?? resolved.manifest?.ortVersion)
        : resolved.manifest?.ortVersion,
    downloadSize: resolved.targetEntry?.size,
    autoDownloadEnabled: options.autoDownloadEnabled,
    canDownload: resolved.canDownload,
  };

  if (options.activePhase) {
    return {
      ...base,
      phase: options.activePhase,
      downloadedBytes: options.downloadedBytes,
      totalBytes: options.totalBytes ?? resolved.targetEntry?.size,
    };
  }

  if (resolved.source === 'bundled' || (resolved.source === 'downloaded' && !resolved.needsUpdate)) {
    return {
      ...base,
      phase: 'ready',
    };
  }

  if (options.lastError) {
    return {
      ...base,
      phase: 'error',
      error: options.lastError,
    };
  }

  if (!resolved.canDownload) {
    return {
      ...base,
      phase: 'unsupported',
    };
  }

  return base;
}

export function validateExtractedTree(rootDir: string, currentDir: string = rootDir): void {
  const resolvedRoot = resolve(rootDir);
  for (const entry of readdirSync(currentDir, { withFileTypes: true })) {
    const entryPath = resolve(currentDir, entry.name);
    if (!entryPath.startsWith(resolvedRoot + sep)) {
      throw new Error(`运行时压缩包包含非法路径: ${entry.name}`);
    }
    if (entry.isSymbolicLink()) {
      throw new Error(`运行时压缩包包含不允许的符号链接: ${entry.name}`);
    }
    if (entry.isDirectory()) {
      validateExtractedTree(rootDir, entryPath);
    }
  }
}

export async function verifySha256File(filePath: string, expectedHex: string): Promise<boolean> {
  const hash = createHash('sha256');
  await new Promise<void>((resolvePromise, rejectPromise) => {
    const stream = createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('end', () => resolvePromise());
    stream.on('error', (err) => rejectPromise(err));
  });
  return hash.digest('hex').toLowerCase() === expectedHex.toLowerCase();
}

export async function extractTarGz(archivePath: string, destDir: string): Promise<void> {
  mkdirSync(destDir, { recursive: true });
  const tarBin =
    process.platform === 'win32'
      ? join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe')
      : 'tar';
  if (process.platform === 'win32' && !existsSync(tarBin)) {
    throw new Error('系统缺少内置 tar.exe，无法解压原生运行时');
  }
  await execFileAsync(tarBin, ['-xzf', archivePath, '-C', destDir], {
    timeout: 60000,
    windowsHide: true,
  });
}

export async function installExtractedRuntime(options: {
  archivePath: string;
  dataDir: string;
  ortVersion: string;
  target: string;
  sha256: string;
  platform?: string;
  arch?: string;
}): Promise<string> {
  const platform = options.platform ?? process.platform;
  const arch = options.arch ?? process.arch;
  const matchesHash = await verifySha256File(options.archivePath, options.sha256);
  if (!matchesHash) {
    throw new Error('原生运行时校验失败（SHA-256 不匹配）');
  }

  const stamp = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
  const stagingDir = join(options.dataDir, `.ort-node-staging-${stamp}`);
  const targetDir = join(options.dataDir, 'ort-node');
  const backupDir = join(options.dataDir, `.ort-node-backup-${stamp}`);

  try {
    await extractTarGz(options.archivePath, stagingDir);
    validateExtractedTree(stagingDir);
    if (!hasValidOrtNodeDir(stagingDir, platform, arch)) {
      throw new Error(`解压后的原生运行时缺少 ${platform}/${arch} 二进制文件`);
    }

    const meta: InstalledOrtMeta = {
      ortVersion: options.ortVersion,
      target: options.target,
      sha256: options.sha256,
      installedAt: new Date().toISOString(),
    };
    writeFileSync(join(stagingDir, INSTALLED_ORT_META_FILE), JSON.stringify(meta, null, 2), 'utf-8');

    if (existsSync(targetDir)) {
      renameSync(targetDir, backupDir);
    }
    renameSync(stagingDir, targetDir);
    if (existsSync(backupDir)) {
      rmSync(backupDir, { recursive: true, force: true });
    }
    return targetDir;
  } catch (err) {
    rmSync(stagingDir, { recursive: true, force: true });
    if (existsSync(backupDir) && !existsSync(targetDir)) {
      try {
        renameSync(backupDir, targetDir);
      } catch {
        // Keep original error
      }
    }
    throw err;
  }
}

export function removeDownloadedRuntime(dataDir: string): boolean {
  const targetDir = join(dataDir, 'ort-node');
  if (!existsSync(targetDir)) return false;
  rmSync(targetDir, { recursive: true, force: true });
  return true;
}
