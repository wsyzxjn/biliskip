import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { Worker } from 'node:worker_threads';
import { createBilibiliApi, type HttpGetText } from '../bilibili/api.ts';
import { formatTime } from '../bilibili/skip-controller.ts';
import {
  AnalysisResultCache,
  buildAnalysisCacheKey,
  isCacheableResult,
  type SerializedCacheEntry,
} from '../shared/cache.ts';
import { applyUsageEvent } from '../shared/meta.ts';
import {
  DEFAULT_USAGE_STATS,
  type AnalyzePayload,
  type DetectionResult,
  type UsageEvent,
  type UsageStats,
} from '../types/index.ts';
import {
  BILILOADER_DEFAULT_CONFIG,
  BILILOADER_PLUGIN_ID,
  type AnalyzeVideoRequest,
  type AnalyzeVideoResponse,
  type BiliLoaderPluginConfig,
  type FetchSignalsRequest,
  type FetchSignalsResponse,
} from './types.ts';

interface ElectronCookie {
  name: string;
  value: string;
}

interface ElectronNetResponse {
  statusCode: number;
  on(event: 'data', listener: (chunk: Buffer) => void): void;
  on(event: 'end', listener: () => void): void;
  on(event: 'error', listener: (err: Error) => void): void;
}

interface ElectronNetRequest {
  setHeader(name: string, value: string): void;
  on(event: 'response', listener: (res: ElectronNetResponse) => void): void;
  on(event: 'error', listener: (err: Error) => void): void;
  end(): void;
  abort(): void;
}

interface ElectronWebContents {
  id?: number;
  getType?: () => string;
  _getPreloadPaths?: () => string[];
  send?: (channel: string, ...args: unknown[]) => void;
  once?: (event: 'destroyed', listener: () => void) => void;
}

interface ElectronIpcEvent {
  sender?: ElectronWebContents;
}

interface ElectronModule {
  app: {
    on(event: 'before-quit', listener: () => void): void;
    on(
      event: 'web-contents-created',
      listener: (event: unknown, webContents: ElectronWebContents) => void,
    ): void;
  };
  ipcMain: {
    handle(
      channel: string,
      listener: (event: ElectronIpcEvent, method: string, ...args: unknown[]) => Promise<unknown>,
    ): void;
  };
  net: {
    request(options: { url: string; method?: string; useSessionCookies?: boolean }): ElectronNetRequest;
  };
  session: {
    defaultSession: {
      cookies: {
        get(filter: { url?: string; domain?: string }): Promise<ElectronCookie[]>;
      };
    };
  };
  webContents?: {
    getAllWebContents(): ElectronWebContents[];
  };
}

interface BiliLoaderGlobal {
  api?: {
    readConfig?: (pluginId: string) => Record<string, unknown> | undefined;
    writeConfig?: (pluginId: string, config: Record<string, unknown>) => boolean;
  };
  plugins?: Record<
    string,
    {
      path?: {
        plugin?: string;
        data?: string;
        injects?: {
          renderer?: string;
        };
      };
    }
  >;
}

interface BiliAppGlobal {
  storeService?: {
    getAuthCookies?: () => Array<{ name?: string; value?: string }> | undefined;
  };
}

declare const require: (id: string) => unknown;

const electron = require('electron') as ElectronModule;
const { app, ipcMain, net, session, webContents } = electron;

interface LoggerLike {
  info(...args: unknown[]): void;
  warn(...args: unknown[]): void;
  error(...args: unknown[]): void;
}

function createLogger(): LoggerLike {
  try {
    const resourcesPath = (process as unknown as { resourcesPath?: string }).resourcesPath;
    if (resourcesPath) {
      const electronLog = require(join(resourcesPath, 'app.asar', 'node_modules', 'electron-log')) as LoggerLike;
      if (electronLog && typeof electronLog.info === 'function') {
        return electronLog;
      }
    }
  } catch {
    // Fallback to console
  }
  return console;
}

const logger = createLogger();

function logMsg(level: 'info' | 'warn' | 'error', message: string): void {
  logger[level](`[BiliSkip] ${message}`);
}

const USER_AGENT =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36';
const REQUEST_TIMEOUT_MS = 15000;

let worker: Worker | null = null;
let nextReqId = 1;
let ipcRegistered = false;
let quitHookRegistered = false;
let viewHookRegistered = false;
let cacheLoaded = false;

interface WorkerJobOutput {
  result?: DetectionResult;
  cancelled?: boolean;
  cueProbs?: number[];
}

const pendingWorkerRequests = new Map<
  number,
  { resolve: (output: WorkerJobOutput) => void; reject: (err: Error) => void }
>();
const resultCache = new AnalysisResultCache();
const inFlightAnalyses = new Map<string, Promise<AnalyzeVideoResponse>>();
const watchedDestroyOwners = new Set<string>();

function getPluginDir(): string {
  const loader = (globalThis as unknown as { BiliLoader?: BiliLoaderGlobal }).BiliLoader;
  return loader?.plugins?.[BILILOADER_PLUGIN_ID]?.path?.plugin ?? resolve(__dirname, '..');
}

function getDataDir(): string {
  const loader = (globalThis as unknown as { BiliLoader?: BiliLoaderGlobal }).BiliLoader;
  const dir = loader?.plugins?.[BILILOADER_PLUGIN_ID]?.path?.data ?? join(getPluginDir(), 'data');
  if (!existsSync(dir)) {
    mkdirSync(dir, { recursive: true });
  }
  return dir;
}

async function inspectAuthCookies(url: string): Promise<{
  hasSessionSessdata: boolean;
  fallbackCookieHeader: string;
  cookieCount: number;
  hasAnySessdata: boolean;
}> {
  const cookieMap = new Map<string, string>();
  let hasSessionSessdata = false;

  try {
    const sessionCookies = await session.defaultSession.cookies.get({ url });
    for (const cookie of sessionCookies) {
      if (cookie.name && cookie.value) {
        cookieMap.set(cookie.name, cookie.value);
        if (cookie.name === 'SESSDATA') hasSessionSessdata = true;
      }
    }
  } catch {
    // Ignore session cookie read error
  }

  let addedFromStore = false;
  try {
    const biliApp = (globalThis as unknown as { biliApp?: BiliAppGlobal }).biliApp;
    const authCookies = biliApp?.storeService?.getAuthCookies?.() ?? [];
    for (const cookie of authCookies) {
      if (cookie?.name && cookie?.value && !cookieMap.has(cookie.name)) {
        cookieMap.set(cookie.name, cookie.value);
        addedFromStore = true;
      }
    }
  } catch {
    // Ignore storeService error
  }

  const fallbackCookieHeader =
    !hasSessionSessdata && addedFromStore
      ? Array.from(cookieMap.entries())
          .map(([name, value]) => `${name}=${value}`)
          .join('; ')
      : '';

  return {
    hasSessionSessdata,
    fallbackCookieHeader,
    cookieCount: cookieMap.size,
    hasAnySessdata: cookieMap.has('SESSDATA'),
  };
}

const electronHttpGet: HttpGetText = async (url, options) => {
  const withAuth = Boolean(options?.withAuth);
  const auth = withAuth ? await inspectAuthCookies(url) : null;

  return new Promise((resolvePromise, rejectPromise) => {
    const req = net.request({
      url,
      method: 'GET',
      useSessionCookies: withAuth,
    });

    req.setHeader('User-Agent', USER_AGENT);
    req.setHeader('Referer', 'https://www.bilibili.com/');
    req.setHeader('Origin', 'https://www.bilibili.com');
    if (auth?.fallbackCookieHeader) {
      req.setHeader('Cookie', auth.fallbackCookieHeader);
    }

    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try {
        req.abort();
      } catch {
        // Ignore abort error
      }
      rejectPromise(new Error(`请求超时: ${url}`));
    }, REQUEST_TIMEOUT_MS);

    req.on('response', (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (chunk) => chunks.push(chunk));
      res.on('end', () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolvePromise({
          ok: res.statusCode >= 200 && res.statusCode < 300,
          status: res.statusCode,
          text: Buffer.concat(chunks).toString('utf-8'),
        });
      });
      res.on('error', (err) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        rejectPromise(err);
      });
    });

    req.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      rejectPromise(err);
    });

    req.end();
  });
};

const bilibiliApi = createBilibiliApi(electronHttpGet, {
  info: (msg) => logMsg('info', msg),
  warn: (msg) => logMsg('warn', msg),
});

async function fetchSignals(req: FetchSignalsRequest): Promise<FetchSignalsResponse> {
  const res = await bilibiliApi.fetchVideoSignals(req);
  const { video, subtitles, danmaku, comments } = res;
  logMsg(
    'info',
    `信号已获取 ${video.bvid} (cid=${video.cid}, dur=${video.duration}s): 字幕=${subtitles.length}, 弹幕=${danmaku.length}, 评论=${comments.length}, 标签=${video.tags?.length ?? 0}`,
  );
  return res;
}

function getInferenceWorker(): Worker {
  if (worker) return worker;

  const pluginDir = getPluginDir();
  const workerPath = join(__dirname, 'worker.mjs');
  worker = new Worker(workerPath, {
    workerData: { pluginDir },
  });

  worker.on(
    'message',
    (msg: {
      requestId: number;
      ok: boolean;
      cancelled?: boolean;
      result?: DetectionResult;
      cueProbs?: number[];
      error?: string;
    }) => {
      const pending = pendingWorkerRequests.get(msg.requestId);
      if (!pending) return;
      pendingWorkerRequests.delete(msg.requestId);
      if (msg.cancelled) {
        pending.resolve({ cancelled: true });
      } else if (msg.ok && msg.result) {
        pending.resolve({ result: msg.result, cueProbs: msg.cueProbs });
      } else {
        pending.reject(new Error(msg.error ?? 'Worker inference failed'));
      }
    },
  );

  const resetWorker = (reason: string) => {
    for (const [, entry] of pendingWorkerRequests) {
      entry.reject(new Error(reason));
    }
    pendingWorkerRequests.clear();
    worker = null;
  };

  worker.on('error', (err: unknown) => {
    const message = err instanceof Error ? err.message : String(err);
    logMsg('error', `Worker 异常: ${message}`);
    resetWorker(message || 'Worker error');
  });

  worker.on('exit', (code) => {
    if (code !== 0) {
      resetWorker(`Worker exited with code ${code}`);
    } else {
      worker = null;
    }
  });

  if (!quitHookRegistered) {
    quitHookRegistered = true;
    app.on('before-quit', () => {
      if (worker) {
        void worker.terminate();
        worker = null;
      }
    });
  }

  return worker;
}

function getCacheFilePath(): string {
  return join(getDataDir(), 'analysis-cache.json');
}

function ensureCacheLoaded(): void {
  if (cacheLoaded) return;
  cacheLoaded = true;
  const filePath = getCacheFilePath();
  if (!existsSync(filePath)) return;
  try {
    const raw = JSON.parse(readFileSync(filePath, 'utf-8')) as SerializedCacheEntry[];
    resultCache.load(raw);
  } catch {
    // Ignore corrupted cache file
  }
}

function persistCache(): void {
  try {
    writeFileSync(getCacheFilePath(), JSON.stringify(resultCache.serialize()), 'utf-8');
  } catch (err) {
    logMsg('warn', `保存分析缓存失败: ${err instanceof Error ? err.message : String(err)}`);
  }
}

function getOwnerKey(event?: ElectronIpcEvent): string {
  const senderId = event?.sender?.id;
  return senderId !== undefined ? `wc:${senderId}` : 'default';
}

function cancelOwnerAnalysis(ownerKey: string): void {
  if (!worker) return;
  worker.postMessage({ type: 'cancel', ownerKey });
}

function watchSenderDestroy(event?: ElectronIpcEvent): void {
  const sender = event?.sender;
  if (!sender || sender.id === undefined || typeof sender.once !== 'function') return;
  const ownerKey = `wc:${sender.id}`;
  if (watchedDestroyOwners.has(ownerKey)) return;
  watchedDestroyOwners.add(ownerKey);
  sender.once('destroyed', () => {
    watchedDestroyOwners.delete(ownerKey);
    cancelOwnerAnalysis(ownerKey);
  });
}

function recordOnnxDebugScores(
  payload: AnalyzePayload,
  result: DetectionResult,
  cueProbs?: number[],
): void {
  if (!cueProbs || cueProbs.length === 0) return;
  try {
    const cues = payload.subtitles.map((cue, idx) => ({
      from: Number(cue.from.toFixed(1)),
      to: Number(cue.to.toFixed(1)),
      prob: Number((cueProbs[idx] ?? 0).toFixed(4)),
      content: cue.content,
    }));
    const dump = {
      bvid: payload.video.bvid,
      cid: payload.video.cid,
      title: payload.video.title,
      duration: payload.video.duration,
      analyzedAt: result.analyzedAt,
      stats: result.stats,
      segments: result.segments,
      cues,
    };
    writeFileSync(join(getDataDir(), 'last-onnx-scores.json'), JSON.stringify(dump), 'utf-8');

    const buckets = new Map<number, { maxProb: number; at: number }>();
    for (const cue of cues) {
      const bucket = Math.floor(cue.from / 30) * 30;
      const prev = buckets.get(bucket);
      if (!prev || cue.prob > prev.maxProb) {
        buckets.set(bucket, { maxProb: cue.prob, at: cue.from });
      }
    }
    const top = Array.from(buckets.values())
      .sort((a, b) => b.maxProb - a.maxProb)
      .slice(0, 5)
      .map((item) => `${formatTime(item.at)}(${item.maxProb.toFixed(2)})`)
      .join(', ');
    if (top) {
      logMsg('info', `ONNX 峰值 Top5 (${payload.video.bvid}): ${top}`);
    }
  } catch (err) {
    logMsg('warn', `保存 ONNX 调试打分失败: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function analyzeVideo(
  req: AnalyzeVideoRequest,
  event?: ElectronIpcEvent,
): Promise<AnalyzeVideoResponse> {
  ensureCacheLoaded();
  watchSenderDestroy(event);

  const ownerKey = getOwnerKey(event);
  const cacheKey = buildAnalysisCacheKey(req.payload);
  const flightKey = `${ownerKey}:${cacheKey}`;

  if (!req.force) {
    const cached = resultCache.get(cacheKey);
    if (cached) {
      cancelOwnerAnalysis(ownerKey);
      logMsg('info', `命中缓存 ${cached.bvid}: 检出=${cached.segments.length} 处 (0ms)`);
      return { result: cached };
    }
    const inFlight = inFlightAnalyses.get(flightKey);
    if (inFlight) return inFlight;
  }

  const job = (async (): Promise<AnalyzeVideoResponse> => {
    const activeWorker = getInferenceWorker();
    const requestId = nextReqId++;
    const output = await new Promise<WorkerJobOutput>((resolvePromise, rejectPromise) => {
      pendingWorkerRequests.set(requestId, { resolve: resolvePromise, reject: rejectPromise });
      activeWorker.postMessage({
        type: 'analyze',
        requestId,
        ownerKey,
        payload: req.payload,
      });
    });

    if (output.cancelled || !output.result) {
      logMsg('info', `已取消过时分析 ${req.payload.video.bvid} (${ownerKey})`);
      return { cancelled: true };
    }

    const { result, cueProbs } = output;
    recordOnnxDebugScores(req.payload, result, cueProbs);

    if (isCacheableResult(req.payload, result)) {
      resultCache.set(cacheKey, result);
      persistCache();
    }

    const backendTag = result.stats.onnxBackend ? `[${result.stats.onnxBackend}]` : '';
    logMsg(
      'info',
      `分析完成 ${result.bvid}: 检出=${result.segments.length} 处, 引擎=${result.stats.engineUsed}${backendTag}, 耗时=${result.stats.elapsedMs}ms${result.stats.onnxError ? `, onnxError=${result.stats.onnxError}` : ''}`,
    );
    return { result };
  })().finally(() => {
    if (inFlightAnalyses.get(flightKey) === job) {
      inFlightAnalyses.delete(flightKey);
    }
  });

  inFlightAnalyses.set(flightKey, job);
  return job;
}

function getStatsFilePath(): string {
  return join(getDataDir(), 'usage-stats.json');
}

function getUsageStats(): UsageStats {
  const filePath = getStatsFilePath();
  if (!existsSync(filePath)) return { ...DEFAULT_USAGE_STATS };
  try {
    const raw = JSON.parse(readFileSync(filePath, 'utf-8')) as Partial<UsageStats>;
    return { ...DEFAULT_USAGE_STATS, ...raw };
  } catch {
    return { ...DEFAULT_USAGE_STATS };
  }
}

function saveUsageStats(stats: UsageStats): UsageStats {
  try {
    writeFileSync(getStatsFilePath(), JSON.stringify(stats, null, 2), 'utf-8');
  } catch (err) {
    console.warn('[BiliSkip] 保存统计数据失败:', err);
  }
  return stats;
}

function recordUsageEvent(event: UsageEvent): UsageStats {
  return saveUsageStats(applyUsageEvent(getUsageStats(), event));
}

function resetUsageStats(): UsageStats {
  return saveUsageStats({ ...DEFAULT_USAGE_STATS });
}

function readPluginConfig(): Record<string, unknown> {
  try {
    const loader = (globalThis as unknown as { BiliLoader?: BiliLoaderGlobal }).BiliLoader;
    return loader?.api?.readConfig?.(BILILOADER_PLUGIN_ID) ?? {};
  } catch {
    return {};
  }
}

function writePluginConfigPatch(patch: Partial<BiliLoaderPluginConfig>): BiliLoaderPluginConfig {
  const current = readPluginConfig();
  const next: BiliLoaderPluginConfig = {
    ...BILILOADER_DEFAULT_CONFIG,
    ...(current as Partial<BiliLoaderPluginConfig>),
    ...patch,
    enableChromeAI: false,
  };
  try {
    const loader = (globalThis as unknown as { BiliLoader?: BiliLoaderGlobal }).BiliLoader;
    const saved = loader?.api?.writeConfig?.(BILILOADER_PLUGIN_ID, next as unknown as Record<string, unknown>);
    if (saved) {
      for (const wc of webContents?.getAllWebContents() ?? []) {
        wc.send?.('BiliLoader.configChanged', BILILOADER_PLUGIN_ID, next);
      }
    }
  } catch (err) {
    logMsg('warn', `写入配置失败: ${err instanceof Error ? err.message : String(err)}`);
  }
  return next;
}

function getRendererUrl(): string {
  const loader = (globalThis as unknown as { BiliLoader?: BiliLoaderGlobal }).BiliLoader;
  const rendererPath =
    loader?.plugins?.[BILILOADER_PLUGIN_ID]?.path?.injects?.renderer ??
    join(getPluginDir(), 'src', 'renderer.js');
  return `local:///${rendererPath}`;
}

function attachBrowserViewPreloadSupport(): void {
  if (viewHookRegistered) return;
  viewHookRegistered = true;

  const preloadPath = join(__dirname, 'preload.js');
  app.on('web-contents-created', (_event, wc) => {
    if (wc.getType?.() !== 'browserView') return;
    if (typeof wc._getPreloadPaths !== 'function') return;

    const origGetPreloadPaths = wc._getPreloadPaths.bind(wc);
    wc._getPreloadPaths = () => {
      const paths = origGetPreloadPaths();
      const hasBiliLoaderPreload = paths.some((p) => p.endsWith(join('hooks', 'preload.js')));
      if (hasBiliLoaderPreload || paths.includes(preloadPath)) return paths;
      return [...paths, preloadPath];
    };
    logMsg('info', '已为单窗口播放器 BrowserView 挂载 BiliSkip 预加载脚本');
  });
}

const apiMethods: Record<string, (event: ElectronIpcEvent, ...args: unknown[]) => unknown> = {
  readConfig: () => readPluginConfig(),
  writeConfig: (_event, patch) =>
    writePluginConfigPatch((patch ?? {}) as Partial<BiliLoaderPluginConfig>),
  getRendererUrl: () => getRendererUrl(),
  fetchSignals: (_event, req) => fetchSignals(req as FetchSignalsRequest),
  analyzeVideo: (event, req) => analyzeVideo(req as AnalyzeVideoRequest, event),
  cancelAnalysis: (event) => {
    cancelOwnerAnalysis(getOwnerKey(event));
    return true;
  },
  getUsageStats: () => getUsageStats(),
  recordUsageEvent: (_event, usageEvent) => recordUsageEvent(usageEvent as UsageEvent),
  resetUsageStats: () => resetUsageStats(),
  log: (_event, level, message) => {
    const lvl = level === 'error' || level === 'warn' ? level : 'info';
    logMsg(lvl, String(message ?? ''));
  },
};

export function onBrowserWindowCreated(): void {
  if (ipcRegistered) return;
  ipcRegistered = true;

  attachBrowserViewPreloadSupport();
  logMsg('info', `主进程 IPC 已注册 (pluginDir=${getPluginDir()})`);
  ipcMain.handle('BiliLoader.biliskip.api', async (event, method: string, ...args: unknown[]) => {
    const fn = apiMethods[method];
    if (!fn) {
      throw new Error(`未知 BiliSkip IPC 方法: ${method}`);
    }
    return await Promise.resolve(fn(event, ...args));
  });
}
