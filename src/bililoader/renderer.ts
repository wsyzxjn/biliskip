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
} from '../shared/meta.ts';
import type { DetectionResult, UsageStats, VideoContext } from '../types/index.ts';
import { PlayerInspector, type InspectorState } from './inspector.ts';
import defaults from './defaults.json' with { type: 'json' };
import type { BiliLoaderPluginConfig, NativeRuntimeStatus, PluginMethods } from './types.ts';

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

interface RendererContext {
  config: {
    get<K extends keyof BiliLoaderPluginConfig>(key: K): BiliLoaderPluginConfig[K];
    set<K extends keyof BiliLoaderPluginConfig>(
      key: K,
      value: BiliLoaderPluginConfig[K],
    ): Promise<void>;
    onChange(listener: (key: keyof BiliLoaderPluginConfig, value: unknown) => void): () => void;
  };
  ipc: {
    invoke<M extends keyof PluginMethods>(
      method: M,
      ...args: Parameters<PluginMethods[M]>
    ): Promise<Awaited<ReturnType<PluginMethods[M]>>>;
  };
  assets: { url(path: string): string };
  signal: AbortSignal;
  onDispose(cleanup: () => void): void;
}

interface BiliLoaderSettingsView {
  bind(
    config: RendererContext['config'],
    key: keyof BiliLoaderPluginConfig,
    control: BiliComponentsApi['Checkbox'] | BiliComponentsApi['Select'],
    props: Record<string, unknown>,
  ): unknown;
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
  reactive<T extends object>(target: T): T;
}

declare global {
  interface Window {
    biliPlayer?: BiliPlayerInstance;
    BiliComponents: BiliComponentsApi;
  }
}

declare const Vue: VueGlobal;

const POLL_INTERVAL_MS = 800;
const configKeys = Object.keys(defaults) as (keyof BiliLoaderPluginConfig)[];

function readConfigSnapshot(config: RendererContext['config']): BiliLoaderPluginConfig {
  return Object.fromEntries(configKeys.map((key) => [key, config.get(key)])) as BiliLoaderPluginConfig;
}

function injectPlayerStyles(ctx: RendererContext): void {
  for (const path of ['content.css', 'player.css']) {
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = ctx.assets.url(path);
    document.head.appendChild(link);
    ctx.onDispose(() => link.remove());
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

  private readonly ctx: RendererContext;
  private readonly ownerKey = crypto.randomUUID();
  private config: BiliLoaderPluginConfig;

  constructor(ctx: RendererContext) {
    this.ctx = ctx;
    this.config = readConfigSnapshot(ctx.config);
    this.inspector = new PlayerInspector({
      onJump: (time) => this.seekTo(time),
      onToggleIgnore: (segmentId, ignored) => {
        this.controller.setSegmentIgnored(segmentId, ignored);
        if (ignored) {
          void this.ctx.ipc.invoke('recordUsageEvent', { kind: 'skip_undone' });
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
        void ctx.config.set('autoSkip', next).catch(this.onConfigSaveFailed);
      },
      onSelectMode: (mode) => {
        void ctx.config.set('minConfidence', modeToThreshold(mode)).catch(this.onConfigSaveFailed);
      },
    });
  }

  start(): void {
    const { ctx } = this;
    injectPlayerStyles(ctx);
    ctx.onDispose(
      ctx.config.onChange(() => {
        const prev = this.config;
        this.config = readConfigSnapshot(ctx.config);
        this.onConfigUpdated(prev, this.config);
      }),
    );
    window.addEventListener('popstate', this.onPotentialChange, { signal: ctx.signal });
    window.addEventListener('hashchange', this.onPotentialChange, { signal: ctx.signal });
    // BiliLoader closes its IPC bindings on pagehide. Cancel while they are still live.
    window.addEventListener('beforeunload', this.destroy, { signal: ctx.signal });
    ctx.onDispose(this.destroy);
    this.pollTimer = window.setInterval(this.onPollTick, POLL_INTERVAL_MS);
    this.log('info', `播放器页已挂载 (${location.href})`);
    this.renderInspector();
    void this.checkAndAnalyze(false);
  }

  private log(level: 'info' | 'warn', message: string): void {
    void this.ctx.ipc.invoke('log', level, message).catch(() => {});
  }

  private async cancelAnalysis(): Promise<void> {
    try {
      await this.ctx.ipc.invoke('cancelAnalysis', this.ownerKey);
    } catch (error) {
      if (!this.ctx.signal.aborted) console.warn('[BiliSkip] 取消分析失败', error);
    }
  }

  private destroy = (): void => {
    if (this.disposed) return;
    this.disposed = true;
    this.runToken++;
    void this.cancelAnalysis();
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
  };

  private onConfigSaveFailed = (error: unknown): void => {
    if (this.disposed) return;
    console.warn('[BiliSkip] 保存设置失败', error);
    this.overlay.showStatusBadge('跳恰饭设置保存失败，请检查配置文件的写入权限', 3500);
  };

  private onConfigUpdated(prev: BiliLoaderPluginConfig, next: BiliLoaderPluginConfig): void {
    if (!next.enabled) {
      this.runToken++;
      void this.cancelAnalysis();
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
      this.config.enabled &&
      this.config.showProgressMarkers &&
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
    if (!this.config.enabled || !this.videoEl) return;
    const duration = this.getDuration();
    const decision = this.controller.evaluate(this.videoEl.currentTime, this.config.autoSkip, {
      duration,
    });
    if (!decision.shouldSkip || !decision.segment || decision.targetTime === undefined) return;

    const beforeTime = this.videoEl.currentTime;
    const target =
      duration > 0 ? Math.min(duration - 0.5, decision.targetTime) : decision.targetTime;

    this.seekTo(target);
    this.log(
      'info',
      `自动跳过 ${this.currentVideo?.bvid ?? ''} ${beforeTime.toFixed(1)}s -> ${target.toFixed(1)}s`,
    );
    void this.ctx.ipc.invoke('recordUsageEvent', {
      kind: 'segment_skipped',
      seconds: Math.max(0, target - beforeTime),
    });

    if (this.config.showSkipToast) {
      this.overlay.showSkipToast(decision.segment, () => {
        const undo = this.controller.undoLastSkip();
        if (undo) {
          void this.ctx.ipc.invoke('recordUsageEvent', { kind: 'skip_undone' });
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
    if (!this.config.enabled || !this.currentResult) {
      this.overlay.clear();
      return;
    }
    this.overlay.renderProgressMarkers(
      this.controller.getSegments(),
      this.getDuration(),
      this.config.showProgressMarkers,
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
      config: this.config,
      visible: this.config.enabled && this.config.showInspectorPill,
    });
  }

  private async checkAndAnalyze(force: boolean): Promise<void> {
    if (this.disposed) return;
    const { ipc } = this.ctx;

    const identity = detectCurrentVideoIdentity();
    if (!identity) return;
    if (!force && (identity.key === this.currentKey || this.isSameVideoTarget(identity))) {
      this.attachVideoListener();
      return;
    }

    this.currentKey = identity.key;
    this.currentTarget = { ...identity };
    const token = ++this.runToken;
    void this.cancelAnalysis();
    this.log('info', `检测到视频切换: ${identity.key}`);
    this.controller.reset();
    this.overlay.clear();
    this.currentResult = null;
    this.currentVideo = null;
    this.currentSignalCounts = undefined;
    this.currentError = undefined;

    if (!this.config.enabled) {
      this.currentStatus = 'idle';
      this.renderInspector();
      return;
    }

    this.attachVideoListener();
    this.currentStatus = 'fetching';
    this.overlay.showStatusBadge('B站跳恰饭 · 读取字幕中...', 0);
    this.renderInspector();

    try {
      const fetched = await ipc.invoke('fetchSignals', {
        bvid: identity.bvid,
        aid: identity.aid,
        cid: identity.cid,
        page: identity.page,
        enableDanmaku: this.config.enableDanmakuFusion,
        enableComments: this.config.enableCommentAirdrop,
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
            this.log('info', `渲染进程回退拉取字幕成功 (${video.bvid}): ${subtitles.length} 条`);
          }
        } catch (subErr) {
          if (this.disposed || token !== this.runToken) return;
          this.log(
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
        config: { ...this.config, enableChromeAI: false },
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

      const resp = await ipc.invoke('analyzeVideo', this.ownerKey, { payload, force });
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
      void ipc.invoke('recordUsageEvent', {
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
      this.log('warn', `分析失败 (${identity.key}): ${msg}`);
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

export function onPageLoaded(url: string, ctx: RendererContext): void {
  if (new URL(url).pathname.endsWith('/player.html')) {
    new DesktopPlayerApp(ctx).start();
  }
}

function formatMegabytes(bytes: number | undefined): string {
  if (bytes === undefined || !Number.isFinite(bytes) || bytes < 0) return '';
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatNativeRuntimeStatus(status: NativeRuntimeStatus): string {
  if (status.phase === 'scheduled') return '加速引擎：即将自动下载原生加速包';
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

export async function onSettingsPageLoaded(
  view: BiliLoaderSettingsView,
  ctx: RendererContext,
): Promise<void> {
  const { config, ipc, signal } = ctx;
  const { Checkbox, Select, Button, FlexRow, Margin, Toast } = window.BiliComponents;
  const [stats, status] = await Promise.all([
    ipc.invoke('getUsageStats'),
    ipc.invoke('getNativeRuntimeStatus'),
  ]);
  if (signal.aborted) return;

  const state = Vue.reactive({ stats, status, busy: false });
  const installing = () =>
    state.status.phase === 'downloading' || state.status.phase === 'extracting';

  // Plugin IPC is request/response only. Refresh progress only during an install.
  let timer: number | undefined;
  async function refreshStatus(): Promise<void> {
    window.clearTimeout(timer);
    const next = await ipc.invoke('getNativeRuntimeStatus');
    if (signal.aborted) return;
    state.status = next;
    scheduleRefresh();
  }
  function scheduleRefresh(): void {
    window.clearTimeout(timer);
    if (!signal.aborted && (state.status.phase === 'scheduled' || installing() || state.busy)) {
      timer = window.setTimeout(() => void refreshStatus(), 500);
    }
  }
  scheduleRefresh();
  ctx.onDispose(() => window.clearTimeout(timer));
  ctx.onDispose(
    config.onChange((key) => {
      if (key === 'autoDownloadNativeRuntime' || key === 'enableOnnxModel') void refreshStatus();
    }),
  );

  async function changeRuntime(
    action: 'installNativeRuntime' | 'removeNativeRuntime',
  ): Promise<void> {
    state.busy = true;
    scheduleRefresh();
    try {
      const next = await ipc.invoke(action);
      if (signal.aborted) return;
      state.status = next;
      if (action === 'removeNativeRuntime') {
        Toast.show({ content: '已移除原生加速包，将回退至 WASM' });
      } else if (next.phase === 'ready') {
        Toast.show({ content: '原生 ONNX 加速引擎已安装，下个视频即刻生效' });
      } else if (next.phase === 'error') {
        Toast.show({ content: `安装失败：${next.error ?? '网络异常'}` });
      }
    } finally {
      state.busy = false;
      scheduleRefresh();
    }
  }

  const RuntimeStatusRow = {
    render() {
      const { phase, source, canDownload } = state.status;
      const busy = state.busy || installing();
      const children: unknown[] = [
        Vue.h(
          'p',
          { class: 'b_text text2 fs_4', style: 'margin: 0 12px 0 0;' },
          formatNativeRuntimeStatus(state.status),
        ),
      ];
      if (source === 'downloaded' && phase === 'ready') {
        children.push(
          new Button({
            text: '移除原生包',
            disabled: busy,
            onClick: () => changeRuntime('removeNativeRuntime'),
          }),
        );
      } else if (canDownload && source !== 'bundled') {
        children.push(
          new Button({
            text: busy ? '安装中...' : phase === 'error' ? '重试安装原生加速' : '立即安装原生加速',
            disabled: busy,
            onClick: () => changeRuntime('installNativeRuntime'),
          }),
        );
      }
      return new FlexRow({ children, margin: { marginTop: Margin.XS } }).renderVNode();
    },
  };

  view.createSettingsItem({
    name: 'B站跳恰饭 (BiliSkip)',
    className: 'bl-biliskip-item',
    children: [
      view.bind(config, 'enabled', Checkbox, {
        label: '启用 B站跳恰饭',
        margin: { marginTop: Margin.MD },
      }),
      view.bind(config, 'autoSkip', Checkbox, {
        label: '自动跳过恰饭片段（关闭后仅在进度条标黄）',
        margin: { marginTop: Margin.XS },
      }),
      view.bind(config, 'minConfidence', Select, {
        label: '识别灵敏度',
        options: SENSITIVITY_MODES.map((mode) => ({
          label: SENSITIVITY_PRESETS[mode].selectLabel,
          value: modeToThreshold(mode),
        })),
        margin: { marginTop: Margin.MD },
      }),
      view.bind(config, 'enableOnnxModel', Checkbox, {
        label: '启用本地 ONNX 深度模型（端侧离线识别）',
        margin: { marginTop: Margin.MD },
      }),
      view.bind(config, 'autoDownloadNativeRuntime', Checkbox, {
        label: '自动在后台下载本机原生加速引擎（ONNX Runtime，首次约 10–17 MB）',
        margin: { marginTop: Margin.XS },
      }),
      Vue.h(RuntimeStatusRow),
      view.bind(config, 'enableDanmakuFusion', Checkbox, {
        label: '启用弹幕空降坐标融合',
        margin: { marginTop: Margin.XS },
      }),
      view.bind(config, 'enableCommentAirdrop', Checkbox, {
        label: '启用评论区置顶/热评空降融合',
        margin: { marginTop: Margin.XS },
      }),
      view.bind(config, 'enableTagIsland', Checkbox, {
        label: '启用非标题标签孤岛交叉识别（游戏/品牌软广增强）',
        margin: { marginTop: Margin.XS },
      }),
      view.bind(config, 'showProgressMarkers', Checkbox, {
        label: '在进度条高亮标记恰饭区间',
        margin: { marginTop: Margin.XS },
      }),
      view.bind(config, 'showSkipToast', Checkbox, {
        label: '跳过时在右下角显示「撤销」提示',
        margin: { marginTop: Margin.XS },
      }),
      view.bind(config, 'showInspectorPill', Checkbox, {
        label: '在播放器底栏显示「跳恰饭」观测面板入口',
        margin: { marginTop: Margin.XS },
      }),
      new FlexRow({
        children: [
          Vue.h({
            render: () =>
              Vue.h(
                'p',
                { class: 'b_text text2 fs_4', style: 'margin: 0 12px 0 0;' },
                formatStatsLine(state.stats),
              ),
          }),
          new Button({
            text: '清空统计',
            onClick: async () => {
              state.stats = await ipc.invoke('resetUsageStats');
              if (!signal.aborted) Toast.show({ content: 'BiliSkip 本地统计已清零' });
            },
          }),
        ],
        margin: { marginTop: Margin.MD },
      }),
    ],
  });
}
