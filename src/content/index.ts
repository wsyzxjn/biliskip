import { analyzeVideoOnDevice, runFastLocalPass } from '../ai/engine.ts';
import {
  fetchDanmaku,
  fetchSubtitles,
  fetchTopComments,
  fetchVideoContext,
  parseBvidFromUrl,
} from '../bilibili/api.ts';
import { SkipController } from '../bilibili/skip-controller.ts';
import {
  formatFastBadgeText,
  formatReadyBadgeText,
  partitionSegments,
} from '../shared/meta.ts';
import {
  DEFAULT_CONFIG,
  type DetectionResult,
  type DetectorConfig,
  type RuntimeMessage,
  type TabVideoState,
  type VideoContext,
} from '../types/index.ts';
import { PlayerOverlay } from './overlay.ts';

class BiliSkipContentApp {
  private config: DetectorConfig = { ...DEFAULT_CONFIG };
  private controller = new SkipController();
  private overlay = new PlayerOverlay();

  private currentKey = '';
  private currentVideo: VideoContext | null = null;
  private currentResult: DetectionResult | null = null;
  private currentState: TabVideoState = { status: 'idle' };
  private videoEl: HTMLVideoElement | null = null;
  private runToken = 0;

  async init(): Promise<void> {
    await this.loadConfig();
    this.listenRuntimeMessages();
    this.listenStorageChanges();
    this.startRouteWatcher();
    await this.checkAndAnalyzeCurrentUrl();
  }

  private async loadConfig(): Promise<void> {
    try {
      const res = (await chrome.runtime.sendMessage({
        type: 'GET_CONFIG',
      } satisfies RuntimeMessage)) as DetectorConfig | undefined;
      if (res) {
        this.config = { ...DEFAULT_CONFIG, ...res };
      }
    } catch {
      // Fallback to default config
    }
  }

  private listenStorageChanges(): void {
    chrome.storage.onChanged.addListener((changes, area) => {
      if (area !== 'local' || !changes.config?.newValue) return;
      this.config = { ...DEFAULT_CONFIG, ...(changes.config.newValue as Partial<DetectorConfig>) };
      this.refreshOverlay();
    });
  }

  private listenRuntimeMessages(): void {
    chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
      if (msg.type === 'JUMP_TO_TIME') {
        const video = this.findVideoElement();
        if (video) {
          video.currentTime = msg.time;
        }
        sendResponse({ ok: true });
        return true;
      }

      if (msg.type === 'TOGGLE_SEGMENT_IGNORE') {
        this.controller.setSegmentIgnored(msg.segmentId, msg.ignored);
        if (msg.ignored) {
          this.recordUsage({ kind: 'skip_undone' });
        }
        if (this.currentResult) {
          this.currentResult = {
            ...this.currentResult,
            segments: this.controller.getSegments(),
          };
          this.publishTabState({
            status: 'ready',
            video: this.currentVideo ?? undefined,
            result: this.currentResult,
          });
        }
        this.refreshOverlay();
        sendResponse({ ok: true });
        return true;
      }

      if (msg.type === 'GET_LOCAL_STATE') {
        sendResponse(this.currentState);
        return true;
      }

      if (msg.type === 'REANALYZE_ACTIVE') {
        this.currentKey = '';
        void this.checkAndAnalyzeCurrentUrl(true);
        sendResponse({ ok: true });
        return true;
      }

      return false;
    });
  }

  private startRouteWatcher(): void {
    let lastHref = location.href;
    const onPotentialChange = () => {
      if (location.href !== lastHref) {
        lastHref = location.href;
        void this.checkAndAnalyzeCurrentUrl();
      }
    };

    window.addEventListener('popstate', onPotentialChange);
    window.addEventListener('hashchange', onPotentialChange);
    window.addEventListener('pagehide', () => {
      this.cancelActiveAnalysis();
    });
    // Lightweight poll catches Bilibili's SPA history.pushState without monkey-patching window.history.
    window.setInterval(onPotentialChange, 900);
  }

  private findVideoElement(): HTMLVideoElement | null {
    const direct =
      document.querySelector<HTMLVideoElement>('.bpx-player-video-wrap video') ??
      document.querySelector<HTMLVideoElement>('video');
    if (direct) return direct;

    // Fallback for Bilibili WebAssembly player (<bwp-video>)
    const bwp = document.querySelector<HTMLVideoElement>('bwp-video');
    return bwp;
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

  private onMetadataLoaded = (): void => {
    this.refreshOverlay();
  };

  private onTimeUpdate = (): void => {
    if (!this.config.enabled || !this.videoEl) return;
    const duration =
      Number.isFinite(this.videoEl.duration) && this.videoEl.duration > 0
        ? this.videoEl.duration
        : this.currentVideo?.duration;
    const decision = this.controller.evaluate(this.videoEl.currentTime, this.config.autoSkip, {
      duration,
    });
    if (!decision.shouldSkip || !decision.segment || decision.targetTime === undefined) return;

    const beforeTime = this.videoEl.currentTime;
    const target = Math.min(
      duration && duration > 0
        ? duration - 0.5
        : decision.targetTime,
      decision.targetTime,
    );
    this.videoEl.currentTime = target;
    this.recordUsage({ kind: 'segment_skipped', seconds: Math.max(0, target - beforeTime) });

    if (this.config.showSkipToast) {
      this.overlay.showSkipToast(decision.segment, () => {
        const undo = this.controller.undoLastSkip();
        if (undo && this.videoEl) {
          this.recordUsage({ kind: 'skip_undone' });
          this.videoEl.currentTime = undo.returnTime;
          if (this.currentResult) {
            this.currentResult = {
              ...this.currentResult,
              segments: this.controller.getSegments(),
            };
            this.publishTabState({
              status: 'ready',
              video: this.currentVideo ?? undefined,
              result: this.currentResult,
            });
          }
          this.refreshOverlay();
        }
      });
    }
  };

  private refreshOverlay(): void {
    if (!this.config.enabled || !this.currentResult) {
      this.overlay.clear();
      return;
    }
    const duration =
      (this.videoEl && Number.isFinite(this.videoEl.duration) && this.videoEl.duration > 0
        ? this.videoEl.duration
        : this.currentVideo?.duration) ?? 0;

    this.overlay.renderProgressMarkers(
      this.controller.getSegments(),
      duration,
      this.config.showProgressMarkers,
    );
  }

  private recordUsage(event: import('../types/index.ts').UsageEvent): void {
    chrome.runtime
      .sendMessage({
        type: 'RECORD_USAGE_EVENT',
        event,
      } satisfies RuntimeMessage)
      .catch(() => {
        // Ignore transient worker wake errors
      });
  }

  private publishTabState(state: TabVideoState): void {
    this.currentState = state;
    chrome.runtime
      .sendMessage({
        type: 'UPDATE_TAB_STATE',
        payload: state,
      } satisfies RuntimeMessage)
      .catch(() => {
        // Ignore if service worker is waking up
      });
  }

  private cancelActiveAnalysis(): void {
    chrome.runtime
      .sendMessage({ type: 'CANCEL_ANALYSIS' } satisfies RuntimeMessage)
      .catch(() => {
        // Ignore transient worker errors
      });
  }

  private async checkAndAnalyzeCurrentUrl(force = false): Promise<void> {
    const parsed = parseBvidFromUrl(location.href);
    if (!parsed) {
      this.cancelActiveAnalysis();
      this.overlay.clear();
      return;
    }

    const key = `${parsed.bvid}#p${parsed.page}`;
    if (!force && key === this.currentKey) {
      this.attachVideoListener();
      return;
    }

    this.currentKey = key;
    const token = ++this.runToken;
    this.cancelActiveAnalysis();

    this.controller.reset();
    this.overlay.clear();
    this.currentResult = null;
    this.currentVideo = null;

    if (!this.config.enabled) {
      this.publishTabState({ status: 'idle' });
      return;
    }

    this.publishTabState({ status: 'fetching' });
    this.overlay.showStatusBadge('B站跳恰饭 · 读取字幕中...', 0);

    try {
      const video = await fetchVideoContext(parsed.bvid, parsed.page);
      if (token !== this.runToken) return;
      this.currentVideo = video;
      this.attachVideoListener();

      const [subtitles, danmaku, comments] = await Promise.all([
        fetchSubtitles(video.bvid, video.cid),
        this.config.enableDanmakuFusion ? fetchDanmaku(video.cid) : Promise.resolve([]),
        this.config.enableCommentAirdrop ? fetchTopComments(video.aid) : Promise.resolve([]),
      ]);
      if (token !== this.runToken) return;

      // Phase 1 (<10ms): Instant local signal pass (danmaku timestamp-echo, comments, strong CTAs)
      // renders progress markers & arms skip controller immediately while mmBERT runs asynchronously.
      const payload = {
        video,
        subtitles,
        danmaku,
        comments,
        config: this.config,
      };
      const fastSegments = runFastLocalPass(payload);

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
        this.publishTabState({ status: 'analyzing', video, result: this.currentResult });
        this.overlay.showStatusBadge(formatFastBadgeText(fastSegments), 0);
      } else {
        this.publishTabState({ status: 'analyzing', video });
        this.overlay.showStatusBadge('B站跳恰饭 · 端侧分析中...', 0);
      }

      // Prefer running AI inference inside the isolated MV3 Offscreen Document + Worker,
      // with seamless local fallback so detection never fails.
      let result: DetectionResult | null = null;
      let cancelled = false;
      try {
        const response = (await chrome.runtime.sendMessage({
          type: 'ANALYZE_VIDEO',
          payload,
          force,
        } satisfies RuntimeMessage)) as
          | { ok: boolean; result?: DetectionResult; cancelled?: boolean }
          | undefined;
        if (response?.cancelled) {
          cancelled = true;
        } else if (response?.ok && response.result) {
          result = response.result;
        }
      } catch {
        // Fallback below
      }

      if (cancelled || token !== this.runToken) return;

      if (!result) {
        result = await analyzeVideoOnDevice(payload);
      }

      if (token !== this.runToken) return;

      this.currentResult = result;
      this.controller.setSegments(result.segments);
      this.attachVideoListener();
      this.refreshOverlay();

      this.publishTabState({
        status: 'ready',
        video,
        result,
      });
      const { skipSegments } = partitionSegments(result.segments);
      this.recordUsage({ kind: 'video_scanned', hasAd: skipSegments.length > 0 });
      this.overlay.showStatusBadge(
        formatReadyBadgeText(result.segments),
        result.segments.length > 0 ? 4500 : 2800,
      );

      // Re-attach once player UI finishes hydrating (Bilibili sometimes rebuilds progress bar DOM).
      window.setTimeout(() => {
        if (token === this.runToken) {
          this.attachVideoListener();
          this.refreshOverlay();
        }
      }, 1500);
    } catch (err) {
      if (token !== this.runToken) return;
      const message = err instanceof Error ? err.message : String(err);
      console.warn('[BiliSkip] 分析失败:', err);
      this.publishTabState({
        status: 'error',
        video: this.currentVideo ?? undefined,
        error: message,
      });
      this.overlay.showStatusBadge('B站跳恰饭 · 信号获取失败', 3500);
    }
  }
}

const app = new BiliSkipContentApp();
void app.init();
