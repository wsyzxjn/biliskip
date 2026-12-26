import { formatTime } from '../bilibili/skip-controller.ts';
import {
  formatDurationCompact,
  onnxBackendLabel,
  partitionSegments,
  SENSITIVITY_MODES,
  SENSITIVITY_PRESETS,
  sourceLabelOf,
  thresholdToMode,
  type SensitivityMode,
} from '../shared/meta.ts';
import type {
  AdSegment,
  DetectionResult,
  DetectorConfig,
  VideoContext,
} from '../types/index.ts';

export interface InspectorState {
  status: 'idle' | 'fetching' | 'analyzing' | 'ready' | 'error';
  video?: VideoContext | null;
  result?: DetectionResult | null;
  segments: AdSegment[];
  signalCounts?: {
    subtitles: number;
    danmaku: number;
    comments: number;
    tags: number;
  };
  error?: string;
  config: DetectorConfig;
  visible: boolean;
}

export interface InspectorCallbacks {
  onJump: (time: number) => void;
  onToggleIgnore: (segmentId: string, ignored: boolean) => void;
  onReanalyze: () => void;
  onToggleAutoSkip: (next: boolean) => void;
  onSelectMode: (mode: SensitivityMode) => void;
}

const CTRL_BTN_ID = 'biliskip-ctrl-btn';
const PANEL_ID = 'biliskip-inspector-panel';

export class PlayerInspector {
  private callbacks: InspectorCallbacks;
  private isOpen = false;
  private lastState: InspectorState | null = null;
  private outsideClickBound = false;

  constructor(callbacks: InspectorCallbacks) {
    this.callbacks = callbacks;
  }

  private getContainer(): HTMLElement | null {
    return (
      document.querySelector<HTMLElement>('.bpx-player-video-area') ??
      document.querySelector<HTMLElement>('.bilibili-player-video-wrap') ??
      document.querySelector<HTMLElement>('#bilibili-player')
    );
  }

  private getControlBarRight(): HTMLElement | null {
    return (
      document.querySelector<HTMLElement>('.bpx-player-control-bottom-right') ??
      document.querySelector<HTMLElement>('.bpx-player-ctrl-quality')?.parentElement ??
      document.querySelector<HTMLElement>('.bpx-player-ctrl-playbackrate')?.parentElement ??
      document.querySelector<HTMLElement>('.bpx-player-ctrl-subtitle')?.parentElement ??
      null
    );
  }

  private onDocumentClick = (e: MouseEvent): void => {
    if (!this.isOpen) return;
    const target = e.target as Node | null;
    const btn = document.getElementById(CTRL_BTN_ID);
    const panel = document.getElementById(PANEL_ID);
    if (target && (btn?.contains(target) || panel?.contains(target))) return;
    this.isOpen = false;
    if (this.lastState) this.render(this.lastState);
  };

  private bindOutsideClick(): void {
    if (this.outsideClickBound) return;
    this.outsideClickBound = true;
    document.addEventListener('click', this.onDocumentClick, true);
  }

  ensureMounted(): void {
    if (!this.lastState || !this.lastState.visible) return;
    if (!document.getElementById(CTRL_BTN_ID) || (this.isOpen && !document.getElementById(PANEL_ID))) {
      this.render(this.lastState);
    }
  }

  clear(): void {
    this.isOpen = false;
    this.lastState = null;
    if (this.outsideClickBound) {
      document.removeEventListener('click', this.onDocumentClick, true);
      this.outsideClickBound = false;
    }
    document.getElementById(CTRL_BTN_ID)?.remove();
    document.getElementById(PANEL_ID)?.remove();
  }

  render(state: InspectorState): void {
    this.lastState = state;

    if (!state.visible || !state.config.enabled) {
      document.getElementById(CTRL_BTN_ID)?.remove();
      document.getElementById(PANEL_ID)?.remove();
      return;
    }

    this.bindOutsideClick();

    const { skipSegments, markSegments } = partitionSegments(state.segments);
    const isBusy = state.status === 'fetching' || state.status === 'analyzing';

    const ctrlBar = this.getControlBarRight();
    if (ctrlBar) {
      let ctrlBtn = document.getElementById(CTRL_BTN_ID);
      if (!ctrlBtn) {
        ctrlBtn = document.createElement('div');
        ctrlBtn.id = CTRL_BTN_ID;
        ctrlBtn.setAttribute('role', 'button');
        ctrlBtn.tabIndex = 0;
        for (const evt of ['dblclick', 'mousedown']) {
          ctrlBtn.addEventListener(evt, (e) => e.stopPropagation());
        }
        ctrlBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          this.isOpen = !this.isOpen;
          if (this.lastState) this.render(this.lastState);
        });
        const anchor =
          ctrlBar.querySelector('.bpx-player-ctrl-quality') ?? ctrlBar.firstElementChild;
        if (anchor) ctrlBar.insertBefore(ctrlBtn, anchor);
        else ctrlBar.appendChild(ctrlBtn);
      }

      ctrlBtn.className = 'bpx-player-ctrl-btn biliskip-ctrl-btn';
      if (this.isOpen) ctrlBtn.classList.add('is-open');
      if (isBusy) ctrlBtn.classList.add('biliskip-ctrl-btn--busy');
      else if (state.status === 'error') ctrlBtn.classList.add('biliskip-ctrl-btn--error');
      else if (skipSegments.length > 0) ctrlBtn.classList.add('biliskip-ctrl-btn--warn');
      else if (markSegments.length > 0) ctrlBtn.classList.add('biliskip-ctrl-btn--mark');
      else if (state.status === 'ready') ctrlBtn.classList.add('biliskip-ctrl-btn--ok');
      ctrlBtn.title = this.buildButtonTitle(state, skipSegments.length, markSegments.length);

      ctrlBtn.innerHTML = '';
      const dot = document.createElement('span');
      dot.className = 'biliskip-ctrl-dot';
      const label = document.createElement('span');
      label.className = 'biliskip-ctrl-label';
      label.textContent = '跳恰饭';
      ctrlBtn.appendChild(dot);
      ctrlBtn.appendChild(label);
      if (skipSegments.length > 0) {
        const count = document.createElement('span');
        count.className = 'biliskip-ctrl-count';
        count.textContent = String(skipSegments.length);
        ctrlBtn.appendChild(count);
      } else if (markSegments.length > 0) {
        const count = document.createElement('span');
        count.className = 'biliskip-ctrl-count biliskip-ctrl-count--mark';
        count.textContent = String(markSegments.length);
        ctrlBtn.appendChild(count);
      }
    }

    const container = this.getContainer();
    if (!container) return;

    if (!this.isOpen) {
      document.getElementById(PANEL_ID)?.remove();
      return;
    }

    let panel = document.getElementById(PANEL_ID);
    if (!panel) {
      panel = document.createElement('div');
      panel.id = PANEL_ID;
      for (const evt of ['click', 'dblclick', 'mousedown', 'wheel', 'keydown']) {
        panel.addEventListener(evt, (e) => e.stopPropagation());
      }
      container.appendChild(panel);
    }
    panel.innerHTML = '';
    panel.className = this.isOpen ? 'biliskip-panel' : 'biliskip-panel biliskip-hidden';

    const head = document.createElement('div');
    head.className = 'biliskip-panel-head';
    const title = document.createElement('span');
    title.className = 'biliskip-panel-title';
    title.textContent = 'B站跳恰饭 · 观测面板';

    const actions = document.createElement('div');
    actions.className = 'biliskip-panel-actions';

    const rescanBtn = document.createElement('button');
    rescanBtn.type = 'button';
    rescanBtn.className = 'biliskip-btn-mini';
    rescanBtn.textContent = isBusy ? '扫描中...' : '重扫';
    rescanBtn.disabled = isBusy;
    rescanBtn.addEventListener('click', () => this.callbacks.onReanalyze());

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'biliskip-btn-mini';
    closeBtn.textContent = '收起';
    closeBtn.addEventListener('click', () => {
      this.isOpen = false;
      if (this.lastState) this.render(this.lastState);
    });

    actions.appendChild(rescanBtn);
    actions.appendChild(closeBtn);
    head.appendChild(title);
    head.appendChild(actions);
    panel.appendChild(head);

    const body = document.createElement('div');
    body.className = 'biliskip-panel-body';

    const videoTitle = document.createElement('div');
    videoTitle.className = 'biliskip-video-title';
    videoTitle.textContent = state.video
      ? `${state.video.title || state.video.bvid} (${state.video.bvid})`
      : '等待播放器加载视频...';
    videoTitle.title = videoTitle.textContent;
    body.appendChild(videoTitle);

    const summary = document.createElement('div');
    summary.className = 'biliskip-summary';
    summary.textContent = this.buildSummaryText(state, skipSegments, markSegments);
    body.appendChild(summary);

    const chips = document.createElement('div');
    chips.className = 'biliskip-chips';
    const addChip = (text: string, variant?: 'warn' | 'ok') => {
      const el = document.createElement('span');
      el.className = variant ? `biliskip-chip biliskip-chip--${variant}` : 'biliskip-chip';
      el.textContent = text;
      chips.appendChild(el);
    };

    const counts = state.signalCounts;
    if (counts) {
      addChip(`字幕 ${counts.subtitles} 条`, counts.subtitles === 0 ? 'warn' : undefined);
      addChip(`弹幕 ${counts.danmaku} 条`);
      addChip(`评论 ${counts.comments} 条`);
      addChip(`标签 ${counts.tags} 个`);
    }

    if (state.result) {
      const stats = state.result.stats;
      addChip(`耗时 ${stats.elapsedMs}ms`);
      if (stats.onnxModelLoaded) {
        const backendText = onnxBackendLabel(stats.onnxBackend);
        const prefix = backendText ? `ONNX(${backendText})` : 'ONNX';
        addChip(
          `${prefix}: ${stats.onnxModelName ?? '已加载'}${stats.onnxElapsedMs ? ` (${stats.onnxElapsedMs}ms)` : ''}`,
          'ok',
        );
      } else if (state.status === 'analyzing' && state.config.enableOnnxModel) {
        addChip('ONNX: 后台推理中...', 'warn');
      } else if (stats.onnxError) {
        addChip(`ONNX失败: ${stats.onnxError.slice(0, 28)}`, 'warn');
      } else if (!state.config.enableOnnxModel) {
        addChip('ONNX: 已关闭');
      }
      addChip(`引擎: ${stats.engineUsed}`);
    } else if (state.status === 'analyzing' && state.config.enableOnnxModel) {
      addChip('ONNX: 后台推理中...', 'warn');
    }
    if (chips.childElementCount > 0) {
      body.appendChild(chips);
    }

    const segList = document.createElement('div');
    segList.className = 'biliskip-seg-list';
    if (state.segments.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'biliskip-seg-empty';
      empty.textContent =
        state.status === 'fetching'
          ? '正在拉取视频字幕、弹幕、评论与标签...'
          : state.status === 'analyzing'
            ? '端侧模型正在分析全片字幕，请稍候...'
            : state.status === 'error'
              ? `分析失败：${state.error ?? '未知错误'}`
              : '未检测到超过阈值的恰饭片段';
      segList.appendChild(empty);
    } else {
      for (const seg of state.segments) {
        const isMarkOnly = seg.action === 'mark';
        const row = document.createElement('div');
        row.className = seg.ignored
          ? 'biliskip-seg-row is-ignored'
          : isMarkOnly
            ? 'biliskip-seg-row is-mark'
            : 'biliskip-seg-row';

        const info = document.createElement('div');
        info.className = 'biliskip-seg-info';

        const segHead = document.createElement('div');
        segHead.className = 'biliskip-seg-head';

        const timeBtn = document.createElement('button');
        timeBtn.type = 'button';
        timeBtn.className = 'biliskip-seg-time';
        timeBtn.textContent = `${formatTime(seg.start)} → ${formatTime(seg.end)}`;
        timeBtn.title = '点击跳转到此片段起点';
        timeBtn.addEventListener('click', () => this.callbacks.onJump(seg.start));

        const durBadge = document.createElement('span');
        durBadge.className = 'biliskip-seg-dur';
        durBadge.textContent = formatDurationCompact(seg.end - seg.start);

        segHead.appendChild(timeBtn);
        segHead.appendChild(durBadge);
        if (isMarkOnly) {
          const markTag = document.createElement('span');
          markTag.className = 'biliskip-seg-badge-mark';
          markTag.textContent = '仅标记';
          segHead.appendChild(markTag);
        }

        const meta = document.createElement('div');
        meta.className = 'biliskip-seg-meta';
        meta.textContent = `${sourceLabelOf(seg.source)} · 置信 ${Math.round(seg.confidence * 100)}%`;

        const reason = document.createElement('div');
        reason.className = 'biliskip-seg-reason';
        reason.textContent = seg.reason;

        info.appendChild(segHead);
        info.appendChild(meta);
        info.appendChild(reason);

        const toggleBtn = document.createElement('button');
        toggleBtn.type = 'button';
        toggleBtn.className = 'biliskip-btn-mini';
        if (isMarkOnly) {
          toggleBtn.textContent = '手动跳过';
          toggleBtn.title = '跳转到此片段结尾';
          toggleBtn.addEventListener('click', () => this.callbacks.onJump(seg.end));
        } else {
          toggleBtn.textContent = seg.ignored ? '恢复' : '不跳过';
          toggleBtn.addEventListener('click', () =>
            this.callbacks.onToggleIgnore(seg.id, !seg.ignored),
          );
        }

        row.appendChild(info);
        row.appendChild(toggleBtn);
        segList.appendChild(row);
      }
    }
    body.appendChild(segList);
    panel.appendChild(body);

    const foot = document.createElement('div');
    foot.className = 'biliskip-panel-foot';

    const autoRow = document.createElement('div');
    autoRow.className = 'biliskip-foot-row';
    const autoLabel = document.createElement('span');
    autoLabel.className = 'biliskip-foot-label';
    autoLabel.textContent = '自动跳过恰饭';
    const autoBtn = document.createElement('button');
    autoBtn.type = 'button';
    autoBtn.className = state.config.autoSkip
      ? 'biliskip-toggle-btn is-on'
      : 'biliskip-toggle-btn';
    autoBtn.textContent = state.config.autoSkip ? '已开启' : '仅标记';
    autoBtn.addEventListener('click', () =>
      this.callbacks.onToggleAutoSkip(!state.config.autoSkip),
    );
    autoRow.appendChild(autoLabel);
    autoRow.appendChild(autoBtn);
    foot.appendChild(autoRow);

    const modeRow = document.createElement('div');
    modeRow.className = 'biliskip-foot-row';
    const modeLabel = document.createElement('span');
    modeLabel.className = 'biliskip-foot-label';
    modeLabel.textContent = `灵敏度 (${state.config.minConfidence.toFixed(2)})`;
    const modeGroup = document.createElement('div');
    modeGroup.className = 'biliskip-mode-group';
    const currentMode = thresholdToMode(state.config.minConfidence);
    for (const mode of SENSITIVITY_MODES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className =
        mode === currentMode ? 'biliskip-mode-btn is-active' : 'biliskip-mode-btn';
      btn.textContent = SENSITIVITY_PRESETS[mode].label;
      btn.addEventListener('click', () => this.callbacks.onSelectMode(mode));
      modeGroup.appendChild(btn);
    }
    modeRow.appendChild(modeLabel);
    modeRow.appendChild(modeGroup);
    foot.appendChild(modeRow);

    panel.appendChild(foot);
  }

  private buildButtonTitle(
    state: InspectorState,
    skipCount: number,
    markCount: number,
  ): string {
    if (state.status === 'fetching') return 'BiliSkip · 读取信号中...（点击展开观测面板）';
    if (state.status === 'analyzing') {
      if (skipCount > 0) return `BiliSkip · 预标 ${skipCount} 处 · AI 精修中（点击展开观测面板）`;
      if (markCount > 0) return `BiliSkip · 预标 ${markCount} 处疑似植入 · AI 精修中（点击展开观测面板）`;
      return 'BiliSkip · AI 分析中...（点击展开观测面板）';
    }
    if (state.status === 'error') return 'BiliSkip · 分析失败（点击展开观测面板）';
    if (state.status === 'ready') {
      if (skipCount > 0 && markCount > 0) {
        return `BiliSkip · 发现 ${skipCount} 处恰饭、${markCount} 处仅标记（点击展开观测面板）`;
      }
      if (skipCount > 0) return `BiliSkip · 发现 ${skipCount} 处恰饭（点击展开观测面板）`;
      if (markCount > 0) return `BiliSkip · 标记 ${markCount} 处疑似植入，不自动跳过（点击展开观测面板）`;
      if (state.segments.length > 0) return 'BiliSkip · 已忽略全部片段（点击展开观测面板）';
      return 'BiliSkip · 未检测到恰饭（点击展开观测面板）';
    }
    return 'B站跳恰饭 · 点击展开观测面板';
  }

  private buildSummaryText(
    state: InspectorState,
    skipSegs: AdSegment[],
    markSegs: AdSegment[],
  ): string {
    if (state.status === 'fetching') return '正在拉取字幕、弹幕、热评与视频标签...';
    if (state.status === 'analyzing') {
      if (skipSegs.length > 0) {
        return `已秒级预标 ${skipSegs.length} 处并生效，后台 ONNX 模型正在精修边界...`;
      }
      if (markSegs.length > 0) {
        return `已预标 ${markSegs.length} 处疑似植入（仅浅色提示），后台 ONNX 模型正在精修...`;
      }
      return '端侧 ONNX 深度模型正在后台扫描全片字幕...';
    }
    if (state.status === 'error') return state.error ?? '信号获取或分析失败，请点击重扫。';
    if (state.status === 'ready') {
      if (skipSegs.length > 0) {
        const total = skipSegs.reduce((sum, s) => sum + Math.max(0, s.end - s.start), 0);
        const markHint = markSegs.length > 0 ? `，另有 ${markSegs.length} 处仅浅色标记` : '';
        return `发现 ${skipSegs.length} 处恰饭，共可跳过 ${formatDurationCompact(total)}${markHint} · 点击时间跳转`;
      }
      if (markSegs.length > 0) {
        return `标记 ${markSegs.length} 处疑似植入（仅进度条浅色提示，不自动跳过；可按需手动跳过）`;
      }
      if (state.segments.length > 0) {
        return '已忽略当前视频的全部片段，可随时点击下方「恢复」。';
      }
      if (state.signalCounts && state.signalCounts.subtitles === 0) {
        return '当前视频没有可用字幕，仅通过弹幕/评论未检测到恰饭。';
      }
      return '全片扫描完成，未检测到超过当前阈值的恰饭片段。';
    }
    return '打开任意视频后自动开始离线识别。';
  }
}
