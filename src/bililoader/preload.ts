import type { UsageEvent } from '../types/index.ts';
import {
  BILILOADER_PLUGIN_ID,
  type AnalyzeVideoRequest,
  type BiliLoaderPluginConfig,
  type BiliSkipBridge,
  type FetchSignalsRequest,
  type NativeRuntimeStatus,
} from './types.ts';

interface ContextBridgeLike {
  exposeInMainWorld(apiKey: string, api: unknown): void;
}

interface IpcRendererLike {
  invoke(channel: string, ...args: unknown[]): Promise<unknown>;
  on(channel: string, listener: (_event: unknown, ...args: unknown[]) => void): void;
  removeListener(channel: string, listener: (_event: unknown, ...args: unknown[]) => void): void;
}

declare const contextBridge: ContextBridgeLike | undefined;
declare const ipcRenderer: IpcRendererLike | undefined;
declare const BiliLoader: unknown;
declare const require: ((id: string) => unknown) | undefined;

const CHANNEL = 'BiliLoader.biliskip.api';
const RUNTIME_STATUS_CHANNEL = 'BiliLoader.biliskip.runtimeStatus';
const isStandalonePreload = typeof BiliLoader === 'undefined';

function resolveElectronBridge(): {
  bridgeApi: ContextBridgeLike;
  ipcApi: IpcRendererLike;
} | null {
  if (typeof contextBridge !== 'undefined' && typeof ipcRenderer !== 'undefined') {
    return { bridgeApi: contextBridge, ipcApi: ipcRenderer };
  }
  if (typeof require === 'function') {
    const mod = require('electron') as {
      contextBridge?: ContextBridgeLike;
      ipcRenderer?: IpcRendererLike;
    };
    if (mod?.contextBridge && mod?.ipcRenderer) {
      return { bridgeApi: mod.contextBridge, ipcApi: mod.ipcRenderer };
    }
  }
  return null;
}

function initPreload(): void {
  // Standalone preload (single-window BrowserView) is strictly scoped to player.html.
  if (
    isStandalonePreload &&
    (location.origin !== 'https://bilipc.bilibili.com' || location.pathname !== '/player.html')
  ) {
    return;
  }

  const apis = resolveElectronBridge();
  if (!apis) return;
  const { bridgeApi, ipcApi } = apis;

  const bridge: BiliSkipBridge = {
    standalonePlayer: isStandalonePreload,
    readConfig: () =>
      ipcApi.invoke(CHANNEL, 'readConfig') as ReturnType<BiliSkipBridge['readConfig']>,
    writeConfig: (patch: Partial<BiliLoaderPluginConfig>) =>
      ipcApi.invoke(CHANNEL, 'writeConfig', patch) as ReturnType<BiliSkipBridge['writeConfig']>,
    fetchSignals: (req: FetchSignalsRequest) =>
      ipcApi.invoke(CHANNEL, 'fetchSignals', req) as ReturnType<BiliSkipBridge['fetchSignals']>,
    analyzeVideo: (req: AnalyzeVideoRequest) =>
      ipcApi.invoke(CHANNEL, 'analyzeVideo', req) as ReturnType<BiliSkipBridge['analyzeVideo']>,
    cancelAnalysis: () =>
      ipcApi.invoke(CHANNEL, 'cancelAnalysis').then(() => undefined) as ReturnType<
        BiliSkipBridge['cancelAnalysis']
      >,
    getUsageStats: () =>
      ipcApi.invoke(CHANNEL, 'getUsageStats') as ReturnType<BiliSkipBridge['getUsageStats']>,
    recordUsageEvent: (event: UsageEvent) =>
      ipcApi.invoke(CHANNEL, 'recordUsageEvent', event) as ReturnType<
        BiliSkipBridge['recordUsageEvent']
      >,
    resetUsageStats: () =>
      ipcApi.invoke(CHANNEL, 'resetUsageStats') as ReturnType<BiliSkipBridge['resetUsageStats']>,
    getNativeRuntimeStatus: () =>
      ipcApi.invoke(CHANNEL, 'getNativeRuntimeStatus') as ReturnType<
        BiliSkipBridge['getNativeRuntimeStatus']
      >,
    installNativeRuntime: () =>
      ipcApi.invoke(CHANNEL, 'installNativeRuntime') as ReturnType<
        BiliSkipBridge['installNativeRuntime']
      >,
    removeNativeRuntime: () =>
      ipcApi.invoke(CHANNEL, 'removeNativeRuntime') as ReturnType<
        BiliSkipBridge['removeNativeRuntime']
      >,
    log: (level: 'info' | 'warn' | 'error', message: string) => {
      void ipcApi.invoke(CHANNEL, 'log', level, message).catch(() => {});
    },
    onConfigChanged: (listener: (config: Partial<BiliLoaderPluginConfig>) => void) => {
      const handler = (_event: unknown, pluginId: unknown, nextConfig: unknown) => {
        if (pluginId === BILILOADER_PLUGIN_ID && nextConfig && typeof nextConfig === 'object') {
          listener(nextConfig as Partial<BiliLoaderPluginConfig>);
        }
      };
      ipcApi.on('BiliLoader.configChanged', handler);
      return () => ipcApi.removeListener('BiliLoader.configChanged', handler);
    },
    onNativeRuntimeStatusChanged: (listener: (status: NativeRuntimeStatus) => void) => {
      const handler = (_event: unknown, status: unknown) => {
        if (status && typeof status === 'object') {
          listener(status as NativeRuntimeStatus);
        }
      };
      ipcApi.on(RUNTIME_STATUS_CHANNEL, handler);
      return () => ipcApi.removeListener(RUNTIME_STATUS_CHANNEL, handler);
    },
  };

  bridgeApi.exposeInMainWorld('__biliskip__', bridge);

  if (isStandalonePreload) {
    const mountRenderer = async () => {
      try {
        const rendererUrl = (await ipcApi.invoke(CHANNEL, 'getRendererUrl')) as string;
        if (!rendererUrl) return;
        const script = document.createElement('script');
        script.type = 'module';
        script.src = rendererUrl;
        (document.head || document.documentElement).appendChild(script);
      } catch (err) {
        void ipcApi.invoke(
          CHANNEL,
          'log',
          'error',
          `单窗口播放器加载 renderer 失败: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    };

    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', () => void mountRenderer(), { once: true });
    } else {
      void mountRenderer();
    }
  }
}

initPreload();
