import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import {
  buildNativeRuntimeStatus,
  getRuntimeTarget,
  hasValidOrtNodeDir,
  installExtractedRuntime,
  INSTALLED_ORT_META_FILE,
  ORT_RUNTIME_MANIFEST_FILE,
  removeDownloadedRuntime,
  resolveNativeRuntimeState,
  validateExtractedTree,
  verifySha256File,
} from '../src/bililoader/native-runtime.ts';

function createFakeOrtDir(baseDir: string, platform: string, arch: string): void {
  mkdirSync(join(baseDir, 'dist'), { recursive: true });
  mkdirSync(join(baseDir, 'bin', 'napi-v6', platform, arch), { recursive: true });
  writeFileSync(join(baseDir, 'dist', 'index.js'), 'module.exports = {};\n', 'utf-8');
  writeFileSync(
    join(baseDir, 'bin', 'napi-v6', platform, arch, 'onnxruntime_binding.node'),
    'fake-binary',
    'utf-8',
  );
}

function writeManifest(pluginDir: string, ortVersion: string, target: string, sha256: string): void {
  writeFileSync(
    join(pluginDir, ORT_RUNTIME_MANIFEST_FILE),
    JSON.stringify({
      ortVersion,
      releaseTag: 'v0.4.0',
      repo: 'wsyzxjn/biliskip',
      targets: {
        [target]: {
          file: `biliskip-ort-node-${target}.tar.gz`,
          url: `https://github.com/wsyzxjn/biliskip/releases/download/v0.4.0/biliskip-ort-node-${target}.tar.gz`,
          sha256,
          size: 12345678,
        },
      },
    }),
    'utf-8',
  );
}

describe('BiliLoader native runtime management', () => {
  const dummySha = 'a'.repeat(64);

  it('prefers bundled ort-node over downloaded runtime', () => {
    const root = mkdtempSync(join(tmpdir(), 'biliskip-rt-test-'));
    try {
      const pluginDir = join(root, 'plugin');
      const dataDir = join(root, 'data');
      mkdirSync(pluginDir, { recursive: true });
      mkdirSync(dataDir, { recursive: true });
      createFakeOrtDir(join(pluginDir, 'ort-node'), 'darwin', 'arm64');
      writeManifest(pluginDir, '1.31.1', 'darwin-arm64', dummySha);

      const resolved = resolveNativeRuntimeState({
        pluginDir,
        dataDir,
        platform: 'darwin',
        arch: 'arm64',
      });
      assert.equal(resolved.source, 'bundled');
      assert.equal(resolved.canDownload, false);
      const status = buildNativeRuntimeStatus(resolved, { autoDownloadEnabled: true });
      assert.equal(status.phase, 'ready');
      assert.equal(status.source, 'bundled');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('detects downloaded runtime version match and stale update need', () => {
    const root = mkdtempSync(join(tmpdir(), 'biliskip-rt-test-'));
    try {
      const pluginDir = join(root, 'plugin');
      const dataDir = join(root, 'data');
      mkdirSync(pluginDir, { recursive: true });
      mkdirSync(dataDir, { recursive: true });
      const downloadedDir = join(dataDir, 'ort-node');
      createFakeOrtDir(downloadedDir, 'win32', 'x64');
      writeFileSync(
        join(downloadedDir, INSTALLED_ORT_META_FILE),
        JSON.stringify({ ortVersion: '1.31.1', target: 'win32-x64' }),
        'utf-8',
      );
      writeManifest(pluginDir, '1.31.1', 'win32-x64', dummySha);

      const fresh = resolveNativeRuntimeState({
        pluginDir,
        dataDir,
        platform: 'win32',
        arch: 'x64',
      });
      assert.equal(fresh.source, 'downloaded');
      assert.equal(fresh.needsUpdate, false);
      assert.equal(buildNativeRuntimeStatus(fresh, { autoDownloadEnabled: true }).phase, 'ready');

      writeManifest(pluginDir, '1.32.0', 'win32-x64', dummySha);
      const stale = resolveNativeRuntimeState({
        pluginDir,
        dataDir,
        platform: 'win32',
        arch: 'x64',
      });
      assert.equal(stale.source, 'downloaded');
      assert.equal(stale.needsUpdate, true);
      assert.equal(buildNativeRuntimeStatus(stale, { autoDownloadEnabled: true }).phase, 'idle');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('reports idle for downloadable target and unsupported when absent from manifest', () => {
    const root = mkdtempSync(join(tmpdir(), 'biliskip-rt-test-'));
    try {
      const pluginDir = join(root, 'plugin');
      const dataDir = join(root, 'data');
      mkdirSync(pluginDir, { recursive: true });
      mkdirSync(dataDir, { recursive: true });
      writeManifest(pluginDir, '1.31.1', 'linux-x64', dummySha);

      const supported = resolveNativeRuntimeState({
        pluginDir,
        dataDir,
        platform: 'linux',
        arch: 'x64',
      });
      assert.equal(supported.canDownload, true);
      assert.equal(buildNativeRuntimeStatus(supported, { autoDownloadEnabled: true }).phase, 'idle');

      const unsupported = resolveNativeRuntimeState({
        pluginDir,
        dataDir,
        platform: 'freebsd',
        arch: 'x64',
      });
      assert.equal(unsupported.canDownload, false);
      assert.equal(
        buildNativeRuntimeStatus(unsupported, { autoDownloadEnabled: true }).phase,
        'unsupported',
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('verifies sha256, extracts tar.gz atomically, writes metadata, and removes cleanly', async () => {
    const root = mkdtempSync(join(tmpdir(), 'biliskip-rt-test-'));
    try {
      const stageDir = join(root, 'stage');
      const dataDir = join(root, 'data');
      mkdirSync(dataDir, { recursive: true });
      const target = getRuntimeTarget('darwin', 'arm64');
      createFakeOrtDir(stageDir, 'darwin', 'arm64');

      const archivePath = join(root, `biliskip-ort-node-${target}.tar.gz`);
      execFileSync('tar', ['-czf', archivePath, '-C', stageDir, '.'], {
        env: { ...process.env, COPYFILE_DISABLE: '1' },
      });
      const expectedSha = createHash('sha256').update(readFileSync(archivePath)).digest('hex');

      assert.equal(await verifySha256File(archivePath, expectedSha), true);
      assert.equal(await verifySha256File(archivePath, '0'.repeat(64)), false);

      const installedPath = await installExtractedRuntime({
        archivePath,
        dataDir,
        ortVersion: '1.31.1',
        target,
        sha256: expectedSha,
        platform: 'darwin',
        arch: 'arm64',
      });
      assert.equal(hasValidOrtNodeDir(installedPath, 'darwin', 'arm64'), true);
      assert.equal(existsSync(join(installedPath, INSTALLED_ORT_META_FILE)), true);

      await assert.rejects(
        () =>
          installExtractedRuntime({
            archivePath,
            dataDir,
            ortVersion: '1.31.1',
            target,
            sha256: 'f'.repeat(64),
            platform: 'darwin',
            arch: 'arm64',
          }),
        /SHA-256/,
      );

      assert.equal(removeDownloadedRuntime(dataDir), true);
      assert.equal(existsSync(installedPath), false);
      assert.equal(removeDownloadedRuntime(dataDir), false);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects symbolic links in extracted tree', () => {
    const root = mkdtempSync(join(tmpdir(), 'biliskip-rt-test-'));
    try {
      const targetFile = join(root, 'real.txt');
      writeFileSync(targetFile, 'hello', 'utf-8');
      symlinkSync(targetFile, join(root, 'link.txt'));
      assert.throws(() => validateExtractedTree(root), /符号链接/);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
