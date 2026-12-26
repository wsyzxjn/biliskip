import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { type TestContext } from 'node:test';
import { runInNewContext } from 'node:vm';
import { buildSync } from 'esbuild';
import manifest from '../src/bililoader/manifest.json' with { type: 'json' };
import defaults from '../src/bililoader/defaults.json' with { type: 'json' };
import { onPageLoaded } from '../src/bililoader/renderer.ts';
import { DEFAULT_CONFIG } from '../src/types/index.ts';

const playerUrl = 'https://bilipc.bilibili.com/player.html?bvid=BV123';
const require = createRequire(import.meta.url);

function loadMain(t: TestContext) {
  const profile = mkdtempSync(join(tmpdir(), 'biliskip-profile-'));
  const plugin = join(profile, 'plugins', manifest.id);
  const data = join(profile, 'data', manifest.id);
  mkdirSync(join(plugin, 'src'), { recursive: true });
  writeFileSync(
    join(plugin, 'ort-runtime-manifest.json'),
    JSON.stringify({
      ortVersion: '1.0.0',
      targets: {
        [`${process.platform}-${process.arch}`]: {
          file: 'runtime.tar.gz',
          url: 'https://example.org/runtime.tar.gz',
          sha256: 'a'.repeat(64),
          size: 10,
        },
      },
    }),
  );
  const app = new EventEmitter();
  const { outputFiles } = buildSync({
    entryPoints: ['src/bililoader/main.ts'],
    platform: 'node',
    format: 'cjs',
    external: ['electron'],
    bundle: true,
    write: false,
  });
  const module = { exports: {} as typeof import('../src/bililoader/main.ts') };
  runInNewContext(outputFiles[0].text, {
    module,
    __dirname: join(plugin, 'src'),
    require: (id: string) => (id === 'electron' ? { app } : require(id)),
    process,
    console,
    setTimeout,
    clearTimeout,
    URL,
  });

  const methods = new Map();
  const settings = new EventEmitter();
  const values = { ...defaults };
  function set<K extends keyof typeof defaults>(key: K, value: (typeof defaults)[K]) {
    values[key] = value;
    settings.emit('change', key, value);
  }
  const cleanup: Array<() => void> = [];
  t.after(() => {
    for (const dispose of cleanup) dispose();
    assert.equal(app.listenerCount('web-contents-created'), 0);
    rmSync(profile, { recursive: true, force: true });
  });
  module.exports.onActivate({
    pluginId: manifest.id,
    config: {
      get: (key) => values[key],
      onChange: (listener) => {
        settings.on('change', listener);
        return () => settings.off('change', listener);
      },
    },
    ipc: {
      handle(method, handler) {
        assert.equal(methods.has(method), false);
        methods.set(method, handler);
      },
    },
    onDispose: (fn) => cleanup.push(fn),
  });
  return { app, main: module.exports, methods, set, plugin, data };
}

test('BiliLoader loads shared defaults and plugin-scoped IPC before the first window', (t) => {
  assert.equal(manifest.defaults, './defaults.json');
  assert.deepEqual(defaults, {
    ...DEFAULT_CONFIG,
    enableChromeAI: false,
    showInspectorPill: true,
    autoDownloadNativeRuntime: true,
  });
  const { methods, plugin, data } = loadMain(t);
  methods.get('recordUsageEvent')({ kind: 'segment_skipped', seconds: 20 });
  assert.equal(methods.get('getUsageStats')().secondsSaved, 20);
  assert.equal(JSON.parse(readFileSync(join(data, 'usage-stats.json'), 'utf8')).segmentsSkipped, 1);
  assert.equal(existsSync(join(plugin, 'data')), false);
});

test('per-field configuration changes preserve unrelated runtime settings', (t) => {
  const { methods, set } = loadMain(t);
  const status = methods.get('getNativeRuntimeStatus');
  assert.equal(status().phase, 'scheduled');
  set('autoSkip', false);
  assert.equal(status().phase, 'scheduled');
  assert.equal(status().autoDownloadEnabled, true);
  set('enableOnnxModel', false);
  assert.equal(status().phase, 'idle');
  assert.equal(status().autoDownloadEnabled, true);
  set('autoDownloadNativeRuntime', false);
  set('enableOnnxModel', true);
  assert.equal(status().autoDownloadEnabled, false);
  assert.equal(status().phase, 'idle');
});

test('only single-window player views reuse the loader preload, exactly once', (t) => {
  const { app, main } = loadMain(t);
  const session = {};
  const loader = join('BiliLoader', 'packages', 'core', 'src', 'hooks', 'preload.js');
  main.onBrowserWindowCreated({
    webContents: Object.assign(new EventEmitter(), {
      session,
      getType: () => 'window',
      _getPreloadPaths: () => ['client.js', loader],
    }),
  });
  function createView(viewSession: object, paths = ['view.js']) {
    const contents = Object.assign(new EventEmitter(), {
      session: viewSession,
      getType: () => 'browserView',
      _getPreloadPaths: () => paths,
    });
    app.emit('web-contents-created', {}, contents);
    contents.emit('did-start-navigation', {}, playerUrl, false, true);
    return contents;
  }

  const view = createView(session);
  assert.deepEqual([...view._getPreloadPaths()], ['view.js', loader]);
  view.emit('did-start-navigation', {}, 'https://www.bilibili.com/', false, false);
  assert.deepEqual([...view._getPreloadPaths()], ['view.js', loader]);
  view.emit('did-start-navigation', {}, 'https://example.org/player.html', false, true);
  assert.deepEqual([...view._getPreloadPaths()], ['view.js']);
  assert.deepEqual([...createView(session, [loader])._getPreloadPaths()], [loader]);
  assert.deepEqual([...createView({})._getPreloadPaths()], ['view.js']);
  const managed = { registerPreloadScript() {} };
  main.onBrowserWindowCreated({
    webContents: Object.assign(new EventEmitter(), {
      session: managed,
      getType: () => 'window',
      _getPreloadPaths: () => [loader],
    }),
  });
  assert.deepEqual([...createView(managed)._getPreloadPaths()], ['view.js']);
});

test('players cancel only their own job on navigation or window close and release page resources', async (t) => {
  const styles = new Set<string>();
  const win = Object.assign(new EventTarget(), { setInterval, clearInterval });
  const doc = Object.assign(new EventTarget(), {
    head: { appendChild: (link: HTMLLinkElement) => styles.add(link.href) },
    createElement: () => ({
      href: '',
      remove() {
        styles.delete(this.href);
      },
    }),
    getElementById: () => null,
    querySelector: () => null,
  });
  Object.assign(globalThis, { window: win, document: doc, location: new URL(playerUrl) });
  t.after(() => {
    for (const key of ['window', 'document', 'location']) Reflect.deleteProperty(globalThis, key);
  });

  const calls: { method: string; owner: string }[] = [];
  const settings = new EventEmitter();
  const config = { ...defaults, showInspectorPill: false };
  const video = { bvid: 'BV123', aid: 1, cid: 2, duration: 300, page: 1, title: 'test' };
  function mount(id: string) {
    const controller = new AbortController();
    const { signal } = controller;
    t.after(() => controller.abort());
    onPageLoaded(playerUrl, {
      signal,
      onDispose: (cleanup) => signal.addEventListener('abort', cleanup, { once: true }),
      assets: { url: (file) => `bililoader://plugin/${id}/${file}` },
      config: {
        get: (key) => config[key],
        set: async () => {},
        onChange: (listener) => {
          settings.on('change', listener);
          return () => settings.off('change', listener);
        },
      },
      ipc: {
        async invoke(method: string, ...args: unknown[]) {
          if (method === 'fetchSignals') {
            return {
              video,
              subtitles: [{ from: 0, to: 3, content: '片头' }],
              danmaku: [],
              comments: [],
            };
          }
          if (method === 'analyzeVideo' || method === 'cancelAnalysis') {
            calls.push({ method, owner: args[0] as string });
          }
          if (method === 'analyzeVideo') return { cancelled: true };
        },
      } as Parameters<typeof onPageLoaded>[1]['ipc'],
    });
    return controller;
  }

  const first = mount('one');
  const second = mount('two');
  await new Promise((resolve) => setImmediate(resolve));
  const owners = calls.filter((call) => call.method === 'analyzeVideo').map((call) => call.owner);
  assert.equal(owners.length, 2);
  assert.notEqual(owners[0], owners[1]);
  assert.equal(styles.size, 4);
  calls.length = 0;
  first.abort();
  assert.deepEqual(calls, [{ method: 'cancelAnalysis', owner: owners[0] }]);
  assert.equal(settings.listenerCount('change'), 1);
  assert.equal(styles.size, 2);
  win.dispatchEvent(new Event('beforeunload'));
  assert.deepEqual(calls[1], { method: 'cancelAnalysis', owner: owners[1] });
  second.abort();
  assert.equal(calls.length, 2);
  assert.equal(settings.listenerCount('change'), 0);
  assert.equal(styles.size, 0);
});
