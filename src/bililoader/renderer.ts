import { runFastLocalPass } from '../ai/fast-pass.ts';
import { fetchSubtitles, parseBvidFromUrl } from '../bilibili/api.ts';
import { SkipController } from '../bilibili/skip-controller.ts';
import { PlayerOverlay } from '../content/overlay.ts';
import {
  formatDurationCompact,
  formatFastBadgeText,
  formatReadyBadgeText,
  modeToThreshold,
  partitionSegments,
  SENSITIVITY_MODES,
  SENSITIVITY_PRESETS,
  thresholdToMode,
  type SensitivityMode,
} from '../shared/meta.ts';
import {
  DEFAULT_USAGE_STATS,
  type DetectionResult,
  type UsageStats,
  type VideoContext,
} from '../types/index.ts';
import { PlayerInspector, type InspectorState } from './inspector.ts';
import {
  BILILOADER_DEFAULT_CONFIG,
  type BiliLoaderPluginConfig,
  type BiliSkipBridge,
  type NativeRuntimeStatus,
} from './types.ts';

interface BiliPlayerManifest {
  bvid?: string;
  aid?: number | string;
  cid?: number | string;
  p?: number | string;
}

interface BiliPlayerInstance {
  getManifest?: () => BiliPlayerManifest | null | undefined;
  getDuration?: () => number;
  seek?: (time: number) => void;
}

interface BiliLoaderConfigManager {
  get(key: string): unknown;
  set(key: string, value: unknown): Promise<boolean>;
}

interface BiliLoaderAssetsManager {
  url(path: string): string;
}

interface BiliLoaderPluginContext {
  pluginId: string;
  config: BiliLoaderConfigManager;
  assets: BiliLoaderAssetsManager;
}

interface BiliLoaderSettingsView {
  createSettingsItem(options: { name: string; className: string; children: unknown[] }): void;
}

interface BiliComponentInstance {
  renderVNode(): unknown;
}

interface BiliComponentsApi {
  Checkbox: new (opts: Record<string, unknown>) => unknown;
  Select: new (opts: Record<string, unknown>) => unknown;
  Button: new (opts: Record<string, unknown>) => BiliComponentInstance;
  FlexRow: new (opts: Record<string, unknown>) => BiliComponentInstance;
  Margin: Record<string, string>;
  Toast: { show(opts: { content: string }): void };
}

interface VueGlobal {
  h(
    tag: string | Record<string, unknown>,
    props?: Record<string, unknown> | null,
    children?: unknown,
  ): unknown;
  reactive?<T extends object>(target: T): T;
  onUnmounted?(fn: () => void): void;
}

declare global {
  interface Window {
    __biliskip__?: BiliSkipBridge;
    biliPlayer?: BiliPlayerInstance;
    BiliComponents?: BiliComponentsApi;
  }
}

declare const Vue: VueGlobal;

export const configDefaults: BiliLoaderPluginConfig = { ...BILILOADER_DEFAULT_CONFIG };

const STYLE_LINK_ID = 'biliskip-player-styles';
const PANEL_STYLE_LINK_ID = 'biliskip-panel-styles';
const STATS_TEXT_ID = 'biliskip-usage-stats-text';
const RUNTIME_TEXT_ID = 'biliskip-native-runtime-text';
const POLL_INTERVAL_MS = 800;

let configManager: BiliLoaderConfigManager | null = null;
let assetsManager: BiliLoaderAssetsManager | null = null;
let currentConfig: BiliLoaderPluginConfig = { ...BILILOADER_DEFAULT_CONFIG };
let activePlayerApp: DesktopPlayerApp | null = null;
let unsubscribeConfig: (() => void) | null = null;

function readConfigSnapshot(mgr: BiliLoaderConfigManager): BiliLoaderPluginConfig {
  const merged: BiliLoaderPluginConfig = { ...BILILOADER_DEFAULT_CONFIG };
  for (const key of Object.keys(BILILOADER_DEFAULT_CONFIG) as Array<keyof BiliLoaderPluginConfig>) {
    const value = mgr.get(key);
    if (value !== undefined) {
      (merged as unknown as Record<string, unknown>)[key] = value;
    }
  }
  merged.enableChromeAI = false;
  return merged;
}

function injectPlayerStyles(): void {
  if (!document.getElementById(STYLE_LINK_ID)) {
    const href = assetsManager?.url('content.css') ?? 'local://plugin/biliskip/content.css';
    const link = document.createElement('link');
    link.id = STYLE_LINK_ID;
    link.rel = 'stylesheet';
    link.href = href;
    document.head.appendChild(link);
  }
  if (!document.getElementById(PANEL_STYLE_LINK_ID)) {
    const panelHref = assetsManager?.url('player.css') ?? 'local://plugin/biliskip/player.css';
    const panelLink = document.createElement('link');
    panelLink.id = PANEL_STYLE_LINK_ID;
    panelLink.rel = 'stylesheet';
    panelLink.href = panelHref;
    document.head.appendChild(panelLink);
  }
}

interface DetectedVideoIdentity {
  key: string;
  bvid?: string;
  aid?: number;
  cid?: number;
  page: number;
}

function detectCurrentVideoIdentity(): DetectedVideoIdentity | null {
  try {
    const manifest = window.biliPlayer?.getManifest?.();
    if (manifest) {
      const bvid = typeof manifest.bvid === 'string' && /^BV[0-9A-Za-z]+$/i.test(manifest.bvid)
        ? manifest.bvid
        : undefined;
      const aidNum = Number(manifest.aid);
      const aid = Number.isFinite(aidNum) && aidNum > 0 ? aidNum : undefined;
      const cidNum = Number(manifest.cid);
      const cid = Number.isFinite(cidNum) && cidNum > 0 ? cidNum : undefined;
      const pageNum = Number(manifest.p);
      const page = Number.isFinite(pageNum) && pageNum >= 1 ? pageNum : 1;

      if (bvid || aid) {
        const key = `${bvid ?? `av${aid}`}#${cid ?? `p${page}`}`;
        return { key, bvid, aid, cid, page };
      }
    }
  } catch {
    // Ignore player hydration errors
  }

  try {
    const parsed = parseBvidFromUrl(location.href);
    const url = new URL(location.href);
    const aidParam = Number(url.searchParams.get('aid'));
    const cidParam = Number(url.searchParams.get('cid'));
    const bvid = parsed?.bvid;
    const aid = Number.isFinite(aidParam) && aidParam > 0 ? aidParam : undefined;
    const cid = Number.isFinite(cidParam) && cidParam > 0 ? cidParam : undefined;
    const page = parsed?.page ?? 1;

    if (bvid || aid) {
      const key = `${bvid ?? `av${aid}`}#${cid ?? `p${page}`}`;
      return { key, bvid, aid, cid, page };
    }
  } catch {
    // Ignore URL parse errors
  }

  return null;
}

class DesktopPlayerApp {
  private controller = new SkipController();
  private overlay = new PlayerOverlay();
  private inspector: PlayerInspector;
  private currentKey = '';
  private currentTarget: DetectedVideoIdentity | null = null;
  private currentVideo: VideoContext | null = null;
  private currentResult: DetectionResult | null = null;
  private currentStatus: InspectorState['status'] = 'idle';
  private currentSignalCounts: InspectorState['signalCounts'] = undefined;
  private currentError: string | undefined = undefined;
  private videoEl: HTMLVideoElement | null = null;
  private pollTimer: number | null = null;
  private runToken = 0;
  private disposed = false;

  constructor() {
    this.inspector = new PlayerInspector({
      onJump: (time) => this.seekTo(time),
      onToggleIgnore: (segmentId, ignored) => {
        this.controller.setSegmentIgnored(segmentId, ignored);
        if (ignored) {
          void window.__biliskip__?.recordUsageEvent({ kind: 'skip_undone' });
        }
        if (this.currentResult) {
          this.currentResult = {
            ...this.currentResult,
            segments: this.controller.getSegments(),
          };
        }
        this.refreshOverlay();
        this.renderInspector();
      },
      onReanalyze: () => {
        this.currentKey = '';
        void this.checkAndAnalyze(true);
      },
      onToggleAutoSkip: (next) => {
        void window.__biliskip__?.writeConfig({ autoSkip: next });
      },
      onSelectMode: (mode) => {
        void window.__biliskip__?.writeConfig({ minConfidence: modeToThreshold(mode) });
      },
    });
  }

  start(): void {
    injectPlayerStyles();
    window.addEventListener('popstate', this.onPotentialChange);
    window.addEventListener('hashchange', this.onPotentialChange);
    window.addEventListener('pagehide', this.onPageHide);
    this.pollTimer = window.setInterval(this.onPollTick, POLL_INTERVAL_MS);
    window.__biliskip__?.log('info', `播放器页已挂载 (${location.href})`);
    this.renderInspector();
    void this.checkAndAnalyze(false);
  }

  destroy(): void {
    this.disposed = true;
    this.runToken++;
    void window.__biliskip__?.cancelAnalysis().catch(() => {});
    window.removeEventListener('popstate', this.onPotentialChange);
    window.removeEventListener('hashchange', this.onPotentialChange);
    window.removeEventListener('pagehide', this.onPageHide);
    if (this.pollTimer !== null) {
      window.clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
    if (this.videoEl) {
      this.videoEl.removeEventListener('timeupdate', this.onTimeUpdate);
      this.videoEl.removeEventListener('seeked', this.onTimeUpdate);
      this.videoEl.removeEventListener('loadedmetadata', this.onMetadataLoaded);
      this.videoEl = null;
    }
    this.overlay.clear();
    this.inspector.clear();
  }

  onConfigUpdated(prev: BiliLoaderPluginConfig, next: BiliLoaderPluginConfig): void {
    if (!next.enabled) {
      void window.__biliskip__?.cancelAnalysis().catch(() => {});
      this.overlay.clear();
      this.inspector.clear();
      return;
    }
    const needReanalyze =
      prev.enabled !== next.enabled ||
      prev.minConfidence !== next.minConfidence ||
      prev.enableOnnxModel !== next.enableOnnxModel ||
      prev.enableDanmakuFusion !== next.enableDanmakuFusion ||
      prev.enableCommentAirdrop !== next.enableCommentAirdrop ||
      prev.enableTagIsland !== next.enableTagIsland;

    if (needReanalyze) {
      this.currentKey = '';
      this.currentTarget = null;
      void this.checkAndAnalyze(true);
    } else {
      this.refreshOverlay();
      this.renderInspector();
    }
  }

  private onPageHide = (): void => {
    void window.__biliskip__?.cancelAnalysis().catch(() => {});
  };

  private isSameVideoTarget(identity: DetectedVideoIdentity): boolean {
    const prev = this.currentTarget;
    if (!prev) return false;
    const samePrimary =
      (identity.bvid && prev.bvid && identity.bvid === prev.bvid) ||
      (identity.aid && prev.aid && identity.aid === prev.aid);
    if (!samePrimary || identity.page !== prev.page) return false;
    if (prev.cid && identity.cid && prev.cid !== identity.cid) return false;
    if (!prev.cid && identity.cid) {
      prev.cid = identity.cid;
      this.currentKey = identity.key;
    }
    return true;
  }

  private onPotentialChange = (): void => {
    void this.checkAndAnalyze(false);
  };

  private onPollTick = (): void => {
    this.attachVideoListener();
    const identity = detectCurrentVideoIdentity();
    if (identity && identity.key !== this.currentKey && !this.isSameVideoTarget(identity)) {
      void this.checkAndAnalyze(false);
      return;
    }
    // Bpx player occasionally rebuilds progress bar DOM on resize/fullscreen.
    if (
      currentConfig.enabled &&
      currentConfig.showProgressMarkers &&
      this.currentResult &&
      this.controller.getSegments().length > 0 &&
      !document.getElementById('biliskip-progress-layer')
    ) {
      this.refreshOverlay();
    }
    this.inspector.ensureMounted();
  };

  private findVideoElement(): HTMLVideoElement | null {
    return (
      document.querySelector<HTMLVideoElement>('.bpx-player-video-wrap video') ??
      document.querySelector<HTMLVideoElement>('video') ??
      document.querySelector<HTMLVideoElement>('bwp-video')
    );
  }

  private attachVideoListener(): void {
    const el = this.findVideoElement();
    if (!el || el === this.videoEl) return;

    if (this.videoEl) {
      this.videoEl.removeEventListener('timeupdate', this.onTimeUpdate);
      this.videoEl.removeEventListener('seeked', this.onTimeUpdate);
      this.videoEl.removeEventListener('loadedmetadata', this.onMetadataLoaded);
    }

    this.videoEl = el;
    this.videoEl.addEventListener('timeupdate', this.onTimeUpdate);
    this.videoEl.addEventListener('seeked', this.onTimeUpdate);
    this.videoEl.addEventListener('loadedmetadata', this.onMetadataLoaded);
  }

  private getDuration(): number {
    if (this.videoEl && Number.isFinite(this.videoEl.duration) && this.videoEl.duration > 0) {
      return this.videoEl.duration;
    }
    const playerDuration = window.biliPlayer?.getDuration?.();
    if (typeof playerDuration === 'number' && Number.isFinite(playerDuration) && playerDuration > 0) {
      return playerDuration;
    }
    return this.currentVideo?.duration ?? 0;
  }

  private seekTo(target: number): void {
    if (typeof window.biliPlayer?.seek === 'function') {
      try {
        window.biliPlayer.seek(target);
        return;
      } catch {
        // Fallback to media element currentTime
      }
    }
    if (this.videoEl) {
      this.videoEl.currentTime = target;
    }
  }

  private onMetadataLoaded = (): void => {
    this.refreshOverlay();
  };

  private onTimeUpdate = (): void => {
    if (!currentConfig.enabled || !this.videoEl) return;
    const duration = this.getDuration();
    const decision = this.controller.evaluate(this.videoEl.currentTime, currentConfig.autoSkip, {
      duration,
    });
    if (!decision.shouldSkip || !decision.segment || decision.targetTime === undefined) return;

    const beforeTime = this.videoEl.currentTime;
    const target =
      duration > 0 ? Math.min(duration - 0.5, decision.targetTime) : decision.targetTime;

    this.seekTo(target);
    window.__biliskip__?.log(
      'info',
      `自动跳过 ${this.currentVideo?.bvid ?? ''} ${beforeTime.toFixed(1)}s -> ${target.toFixed(1)}s`,
    );
    void window.__biliskip__?.recordUsageEvent({
      kind: 'segment_skipped',
      seconds: Math.max(0, target - beforeTime),
    });

    if (currentConfig.showSkipToast) {
      this.overlay.showSkipToast(decision.segment, () => {
        const undo = this.controller.undoLastSkip();
        if (undo) {
          void window.__biliskip__?.recordUsageEvent({ kind: 'skip_undone' });
          this.seekTo(undo.returnTime);
          if (this.currentResult) {
            this.currentResult = {
              ...this.currentResult,
              segments: this.controller.getSegments(),
            };
          }
          this.refreshOverlay();
          this.renderInspector();
        }
      });
    }
  };

  private refreshOverlay(): void {
    if (!currentConfig.enabled || !this.currentResult) {
      this.overlay.clear();
      return;
    }
    this.overlay.renderProgressMarkers(
      this.controller.getSegments(),
      this.getDuration(),
      currentConfig.showProgressMarkers,
    );
  }

  private renderInspector(): void {
    this.inspector.render({
      status: this.currentStatus,
      video: this.currentVideo,
      result: this.currentResult,
      segments: this.controller.getSegments(),
      signalCounts: this.currentSignalCounts,
      error: this.currentError,
      config: currentConfig,
      visible: currentConfig.enabled && currentConfig.showInspectorPill,
    });
  }

  private async checkAndAnalyze(force: boolean): Promise<void> {
    if (this.disposed) return;
    const bridge = window.__biliskip__;
    if (!bridge) return;

    const identity = detectCurrentVideoIdentity();
    if (!identity) return;
    if (!force && (identity.key === this.currentKey || this.isSameVideoTarget(identity))) {
      this.attachVideoListener();
      return;
    }

    this.currentKey = identity.key;
    this.currentTarget = { ...identity };
    const token = ++this.runToken;
    void bridge.cancelAnalysis().catch(() => {});
    bridge.log('info', `检测到视频切换: ${identity.key}`);
    this.controller.reset();
    this.overlay.clear();
    this.currentResult = null;
    this.currentVideo = null;
    this.currentSignalCounts = undefined;
    this.currentError = undefined;

    if (!currentConfig.enabled) {
      this.currentStatus = 'idle';
      this.renderInspector();
      return;
    }

    this.attachVideoListener();
    this.currentStatus = 'fetching';
    this.overlay.showStatusBadge('B站跳恰饭 · 读取字幕中...', 0);
    this.renderInspector();

    try {
      const fetched = await bridge.fetchSignals({
        bvid: identity.bvid,
        aid: identity.aid,
        cid: identity.cid,
        page: identity.page,
        enableDanmaku: currentConfig.enableDanmakuFusion,
        enableComments: currentConfig.enableCommentAirdrop,
      });
      if (this.disposed || token !== this.runToken) return;

      const { video, danmaku, comments } = fetched;
      let subtitles = fetched.subtitles;
      if (subtitles.length === 0) {
        try {
          const rendererSubs = await fetchSubtitles(video.bvid, video.cid);
          if (this.disposed || token !== this.runToken) return;
          if (rendererSubs.length > 0) {
            subtitles = rendererSubs;
            bridge.log('info', `渲染进程回退拉取字幕成功 (${video.bvid}): ${subtitles.length} 条`);
          }
        } catch (subErr) {
          bridge.log(
            'warn',
            `渲染进程拉取字幕失败 (${video.bvid}): ${subErr instanceof Error ? subErr.message : String(subErr)}`,
          );
        }
      }

      this.currentVideo = video;
      this.currentKey = `${video.bvid}#${video.cid}`;
      this.currentTarget = {
        key: this.currentKey,
        bvid: video.bvid,
        aid: video.aid,
        cid: video.cid,
        page: video.page,
      };
      this.currentSignalCounts = {
        subtitles: subtitles.length,
        danmaku: danmaku.length,
        comments: comments.length,
        tags: video.tags?.length ?? 0,
      };
      this.attachVideoListener();

      const payload = {
        video,
        subtitles,
        danmaku,
        comments,
        config: { ...currentConfig, enableChromeAI: false },
      };

      // Phase 1 (<10ms): instant local multi-signal pass while ONNX refines in worker thread.
      const fastSegments = runFastLocalPass(payload);

      this.currentStatus = 'analyzing';
      if (fastSegments.length > 0) {
        this.controller.setSegments(fastSegments);
        this.currentResult = {
          bvid: video.bvid,
          cid: video.cid,
          segments: fastSegments,
          stats: {
            engineUsed: '多信号融合 (深度模型精修中...)',
            subtitleCount: subtitles.length,
            danmakuCount: danmaku.length,
            commentCount: comments.length,
            elapsedMs: 1,
            chromeAiAvailable: false,
            onnxModelLoaded: false,
          },
          analyzedAt: Date.now(),
        };
        this.refreshOverlay();
        this.overlay.showStatusBadge(formatFastBadgeText(fastSegments), 0);
      } else {
        this.overlay.showStatusBadge('B站跳恰饭 · 端侧分析中...', 0);
      }
      this.renderInspector();

      const resp = await bridge.analyzeVideo({ payload, force });
      if (this.disposed || token !== this.runToken || resp.cancelled || !resp.result) return;
      const result = resp.result;

      this.currentResult = result;
      this.currentStatus = 'ready';
      this.controller.setSegments(result.segments);
      this.attachVideoListener();
      this.refreshOverlay();
      this.renderInspector();

      this.overlay.showStatusBadge(
        formatReadyBadgeText(result.segments),
        result.segments.length > 0 ? 4500 : 2800,
      );

      const { skipSegments } = partitionSegments(result.segments);
      void bridge.recordUsageEvent({
        kind: 'video_scanned',
        hasAd: skipSegments.length > 0,
      });

      window.setTimeout(() => {
        if (!this.disposed && token === this.runToken) {
          this.attachVideoListener();
          this.refreshOverlay();
          this.inspector.ensureMounted();
        }
      }, 1500);
    } catch (err) {
      if (this.disposed || token !== this.runToken) return;
      const msg = err instanceof Error ? err.message : String(err);
      console.warn('[BiliSkip] 分析失败:', err);
      bridge.log('warn', `分析失败 (${identity.key}): ${msg}`);
      this.currentStatus = 'error';
      this.currentError = msg;
      this.overlay.showStatusBadge('B站跳恰饭 · 信号获取失败', 3500);
      this.renderInspector();
    }
  }
}

function formatStatsLine(stats: UsageStats): string {
  const denom = Math.max(stats.segmentsSkipped, stats.skipsUndone);
  const undoRate = denom > 0 ? Math.round((stats.skipsUndone / denom) * 100) : 0;
  return `已扫描 ${stats.videosScanned} 个视频 · 已跳过 ${stats.segmentsSkipped} 处 · 撤销率 ${undoRate}% · 累计省时 ${formatDurationCompact(stats.secondsSaved)}`;
}

function subscribeConfigUpdates(): void {
  unsubscribeConfig?.();
  unsubscribeConfig =
    window.__biliskip__?.onConfigChanged((incoming) => {
      const prev = currentConfig;
      currentConfig = { ...BILILOADER_DEFAULT_CONFIG, ...incoming, enableChromeAI: false };
      activePlayerApp?.onConfigUpdated(prev, currentConfig);
    }) ?? null;
}

function ensurePlayerAppStarted(): void {
  if (activePlayerApp) return;
  activePlayerApp = new DesktopPlayerApp();
  activePlayerApp.start();
}

export const onReady = (ctx: BiliLoaderPluginContext): void => {
  configManager = ctx.config;
  assetsManager = ctx.assets;
  currentConfig = readConfigSnapshot(ctx.config);
  subscribeConfigUpdates();
};

export const onPageLoaded = async (url: string): Promise<void> => {
  if (url.includes('/player.html') || location.pathname.endsWith('/player.html')) {
    ensurePlayerAppStarted();
  }
};

// Self-bootstrap when loaded directly inside single-window player BrowserView.
if (
  typeof window !== 'undefined' &&
  window.__biliskip__?.standalonePlayer &&
  location.pathname.endsWith('/player.html')
) {
  void (async () => {
    try {
      const saved = await window.__biliskip__?.readConfig();
      currentConfig = { ...BILILOADER_DEFAULT_CONFIG, ...(saved ?? {}), enableChromeAI: false };
    } catch {
      currentConfig = { ...BILILOADER_DEFAULT_CONFIG };
    }
    subscribeConfigUpdates();
    ensurePlayerAppStarted();
  })();
}

export const onPageUnloaded = (): void => {
  if (activePlayerApp) {
    activePlayerApp.destroy();
    activePlayerApp = null;
  }
};

function formatMegabytes(bytes: number | undefined): string {
  if (!bytes || !Number.isFinite(bytes)) return '';
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatNativeRuntimeStatus(status: NativeRuntimeStatus | null): string {
  if (!status) return '加速引擎：检测中...';
  if (status.phase === 'downloading') {
    const total = status.totalBytes || status.downloadSize || 0;
    const received = status.downloadedBytes || 0;
    const percent = total > 0 ? Math.min(100, Math.round((received / total) * 100)) : 0;
    return total > 0
      ? `加速引擎：正在下载原生加速包 ${percent}% (${formatMegabytes(received)} / ${formatMegabytes(total)})`
      : '加速引擎：正在下载原生加速包...';
  }
  if (status.phase === 'extracting') {
    return '加速引擎：正在校验并解压原生加速包...';
  }
  if (status.phase === 'ready') {
    const verTag = status.installedVersion ? ` v${status.installedVersion}` : '';
    const sourceTag = status.source === 'bundled' ? '已内置' : '已安装';
    return `加速引擎：原生 ONNX${verTag}（${sourceTag}，${status.target}）`;
  }
  if (status.phase === 'error') {
    return `加速引擎：WASM 兜底（原生包下载失败：${status.error ?? '网络异常'}）`;
  }
  if (status.phase === 'unsupported') {
    return `加速引擎：WASM 兜底（${status.target} 暂未提供预编译原生包）`;
  }
  const sizeHint = status.downloadSize ? `，约 ${formatMegabytes(status.downloadSize)}` : '';
  return `加速引擎：WASM 兜底（可安装原生 ONNX 加速${sizeHint}）`;
}

export const onSettingsPageLoaded = async (view: BiliLoaderSettingsView): Promise<void> => {
  const components = window.BiliComponents;
  if (!components || !configManager) return;
  const { Checkbox, Select, Button, FlexRow, Margin, Toast } = components;
  const cfg = configManager;

  let initialStats: UsageStats = { ...DEFAULT_USAGE_STATS };
  try {
    const loaded = await window.__biliskip__?.getUsageStats();
    if (loaded) initialStats = loaded;
  } catch {
    // Keep default stats
  }

  let initialRuntimeStatus: NativeRuntimeStatus | null = null;
  try {
    initialRuntimeStatus = (await window.__biliskip__?.getNativeRuntimeStatus()) ?? null;
  } catch {
    // Keep null status
  }

  const RuntimeStatusRow = {
    setup() {
      const reactiveState = Vue.reactive
        ? Vue.reactive({ status: initialRuntimeStatus, busy: false })
        : { status: initialRuntimeStatus, busy: false };

      const updateDomFallback = (status: NativeRuntimeStatus | null) => {
        const el = document.getElementById(RUNTIME_TEXT_ID);
        if (el) el.textContent = formatNativeRuntimeStatus(status);
      };

      const unsubscribe = window.__biliskip__?.onNativeRuntimeStatusChanged?.((nextStatus) => {
        reactiveState.status = nextStatus;
        if (nextStatus.phase !== 'downloading' && nextStatus.phase !== 'extracting') {
          reactiveState.busy = false;
        }
        updateDomFallback(nextStatus);
      });

      Vue.onUnmounted?.(() => {
        unsubscribe?.();
      });

      return () => {
        const currentStatus = reactiveState.status;
        const isWorking =
          reactiveState.busy ||
          currentStatus?.phase === 'downloading' ||
          currentStatus?.phase === 'extracting';

        const rowChildren: unknown[] = [
          Vue.h(
            'p',
            {
              id: RUNTIME_TEXT_ID,
              class: 'b_text text2 fs_4',
              style: 'margin: 0 12px 0 0;',
            },
            formatNativeRuntimeStatus(currentStatus),
          ),
        ];

        if (currentStatus?.source === 'downloaded' && currentStatus.phase === 'ready') {
          rowChildren.push(
            new Button({
              text: '移除原生包',
              disabled: isWorking,
              onClick: async () => {
                reactiveState.busy = true;
                try {
                  const next = await window.__biliskip__?.removeNativeRuntime();
                  if (next) reactiveState.status = next;
                  Toast.show({ content: '已移除原生加速包，将回退至 WASM' });
                } finally {
                  reactiveState.busy = false;
                  updateDomFallback(reactiveState.status);
                }
              },
            }),
          );
        } else if (currentStatus?.canDownload && currentStatus.source !== 'bundled') {
          rowChildren.push(
            new Button({
              text: isWorking
                ? '安装中...'
                : currentStatus.phase === 'error'
                  ? '重试安装原生加速'
                  : '立即安装原生加速',
              disabled: isWorking,
              onClick: async () => {
                reactiveState.busy = true;
                try {
                  const next = await window.__biliskip__?.installNativeRuntime();
                  if (next) reactiveState.status = next;
                  if (next?.phase === 'ready') {
                    Toast.show({ content: '原生 ONNX 加速引擎已安装，下个视频即刻生效' });
                  } else if (next?.phase === 'error') {
                    Toast.show({ content: `安装失败：${next.error ?? '网络异常'}` });
                  }
                } finally {
                  reactiveState.busy = false;
                  updateDomFallback(reactiveState.status);
                }
              },
            }),
          );
        }

        return new FlexRow({
          children: rowChildren,
          margin: { marginTop: Margin.XS },
        }).renderVNode();
      };
    },
  };

  const currentMode = thresholdToMode(Number(cfg.get('minConfidence') ?? 0.75));

  view.createSettingsItem({
    name: 'B站跳恰饭 (BiliSkip)',
    className: 'bl-biliskip-item',
    children: [
      new Checkbox({
        label: '启用 B站跳恰饭',
        defaultValue: Boolean(cfg.get('enabled')),
        onChange: (value: boolean) => cfg.set('enabled', value),
        margin: { marginTop: Margin.MD },
      }),
      new Checkbox({
        label: '自动跳过恰饭片段（关闭后仅在进度条标黄）',
        defaultValue: Boolean(cfg.get('autoSkip')),
        onChange: (value: boolean) => cfg.set('autoSkip', value),
        margin: { marginTop: Margin.XS },
      }),
      new Select({
        label: '识别灵敏度',
        defaultValue: currentMode,
        options: SENSITIVITY_MODES.map((mode) => ({
          label: SENSITIVITY_PRESETS[mode].selectLabel,
          value: mode,
        })),
        onChange: (mode: SensitivityMode) => cfg.set('minConfidence', modeToThreshold(mode)),
        margin: { marginTop: Margin.MD },
      }),
      new Checkbox({
        label: '启用本地 ONNX 深度模型（端侧离线识别）',
        defaultValue: Boolean(cfg.get('enableOnnxModel')),
        onChange: (value: boolean) => cfg.set('enableOnnxModel', value),
        margin: { marginTop: Margin.MD },
      }),
      new Checkbox({
        label: '自动在后台下载本机原生加速引擎（ONNX Runtime，首次约 10–17 MB）',
        defaultValue: Boolean(cfg.get('autoDownloadNativeRuntime') ?? true),
        onChange: async (value: boolean) => {
          await cfg.set('autoDownloadNativeRuntime', value);
          if (value && Boolean(cfg.get('enableOnnxModel') ?? true)) {
            const currentStatus = await window.__biliskip__?.getNativeRuntimeStatus();
            if (
              currentStatus &&
              currentStatus.canDownload &&
              currentStatus.phase !== 'ready' &&
              currentStatus.phase !== 'downloading' &&
              currentStatus.phase !== 'extracting'
            ) {
              void window.__biliskip__?.installNativeRuntime();
            }
          }
        },
        margin: { marginTop: Margin.XS },
      }),
      Vue.h(RuntimeStatusRow),
      new Checkbox({
        label: '启用弹幕空降坐标融合',
        defaultValue: Boolean(cfg.get('enableDanmakuFusion')),
        onChange: (value: boolean) => cfg.set('enableDanmakuFusion', value),
        margin: { marginTop: Margin.XS },
      }),
      new Checkbox({
        label: '启用评论区置顶/热评空降融合',
        defaultValue: Boolean(cfg.get('enableCommentAirdrop')),
        onChange: (value: boolean) => cfg.set('enableCommentAirdrop', value),
        margin: { marginTop: Margin.XS },
      }),
      new Checkbox({
        label: '启用非标题标签孤岛交叉识别（游戏/品牌软广增强）',
        defaultValue: Boolean(cfg.get('enableTagIsland')),
        onChange: (value: boolean) => cfg.set('enableTagIsland', value),
        margin: { marginTop: Margin.XS },
      }),
      new Checkbox({
        label: '在进度条高亮标记恰饭区间',
        defaultValue: Boolean(cfg.get('showProgressMarkers')),
        onChange: (value: boolean) => cfg.set('showProgressMarkers', value),
        margin: { marginTop: Margin.XS },
      }),
      new Checkbox({
        label: '跳过时在右下角显示「撤销」提示',
        defaultValue: Boolean(cfg.get('showSkipToast')),
        onChange: (value: boolean) => cfg.set('showSkipToast', value),
        margin: { marginTop: Margin.XS },
      }),
      new Checkbox({
        label: '在播放器底栏显示「跳恰饭」观测面板入口',
        defaultValue: Boolean(cfg.get('showInspectorPill')),
        onChange: (value: boolean) => cfg.set('showInspectorPill', value),
        margin: { marginTop: Margin.XS },
      }),
      new FlexRow({
        children: [
          Vue.h(
            'p',
            {
              id: STATS_TEXT_ID,
              class: 'b_text text2 fs_4',
              style: 'margin: 0 12px 0 0;',
            },
            formatStatsLine(initialStats),
          ),
          new Button({
            text: '清空统计',
            onClick: async () => {
              const fresh =
                (await window.__biliskip__?.resetUsageStats()) ?? { ...DEFAULT_USAGE_STATS };
              const el = document.getElementById(STATS_TEXT_ID);
              if (el) el.textContent = formatStatsLine(fresh);
              Toast.show({ content: 'BiliSkip 本地统计已清零' });
            },
          }),
        ],
        margin: { marginTop: Margin.MD },
      }),
    ],
  });
};
