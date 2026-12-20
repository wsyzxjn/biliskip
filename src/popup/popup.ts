import { formatTime } from '../bilibili/skip-controller.ts';
import {
  DEFAULT_CONFIG,
  DEFAULT_USAGE_STATS,
  type DetectorConfig,
  type RuntimeMessage,
  type TabVideoState,
  type UsageStats,
} from '../types/index.ts';

type SensitivityMode = 'conservative' | 'balanced' | 'aggressive';

const SENSITIVITY_PRESETS: Record<
  SensitivityMode,
  { label: string; threshold: number; hint: string }
> = {
  conservative: {
    label: '保守',
    threshold: 0.82,
    hint: '仅跳过高确定性广告，最大程度避免误切正片',
  },
  balanced: {
    label: '均衡',
    threshold: 0.75,
    hint: '兼顾召回与极低误切，适合大多数视频（推荐）',
  },
  aggressive: {
    label: '激进',
    threshold: 0.65,
    hint: '尽量捕获软植入与全片广告，偶有误切可一键撤销',
  },
};

function thresholdToMode(minConfidence: number): SensitivityMode {
  if (minConfidence >= 0.8) return 'conservative';
  if (minConfidence <= 0.69) return 'aggressive';
  return 'balanced';
}

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
}

async function getActiveTabId(): Promise<number | undefined> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab?.id;
}

async function sendToActiveTab(msg: RuntimeMessage): Promise<void> {
  const tabId = await getActiveTabId();
  if (tabId === undefined) return;
  try {
    await chrome.tabs.sendMessage(tabId, msg);
  } catch {
    // Active tab may not be a Bilibili video page
  }
}

async function updateConfig(patch: Partial<DetectorConfig>): Promise<void> {
  await chrome.runtime.sendMessage({
    type: 'SET_CONFIG',
    payload: patch,
  } satisfies RuntimeMessage);
}

function formatDurationCompact(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return rem > 0 ? `${m}分${rem}秒` : `${m}分`;
  const h = Math.floor(m / 60);
  return `${h}时${m % 60}分`;
}

function renderSensitivityUI(mode: SensitivityMode): void {
  const preset = SENSITIVITY_PRESETS[mode];
  $<HTMLElement>('mode-badge').textContent = preset.label;
  $<HTMLElement>('mode-hint').textContent = preset.hint;

  const buttons = document.querySelectorAll<HTMLButtonElement>('#sensitivity-group .seg-btn');
  for (const btn of buttons) {
    btn.classList.toggle('is-active', btn.dataset.mode === mode);
  }
}

function renderState(state: TabVideoState): void {
  const pill = $<HTMLSpanElement>('status-pill');
  const statusText = $<HTMLSpanElement>('status-text');
  const titleEl = $<HTMLDivElement>('video-title');
  const summaryEl = $<HTMLDivElement>('video-summary');
  const metaGrid = $<HTMLDivElement>('meta-grid');
  const listEl = $<HTMLDivElement>('segments-list');

  pill.className = 'status-pill';
  metaGrid.innerHTML = '';
  listEl.innerHTML = '';
  summaryEl.textContent = '';

  if (state.status === 'idle') {
    statusText.textContent = '未在视频页';
    titleEl.textContent = '打开任意 B 站视频即可自动识别';
    return;
  }

  if (state.status === 'error') {
    statusText.textContent = '分析失败';
    titleEl.textContent = state.video?.title ?? '暂时无法获取视频信息';
    summaryEl.textContent = state.error ?? '请点击右上角重扫或刷新页面';
    return;
  }

  if (state.status === 'fetching' || state.status === 'analyzing') {
    const preCount = state.result?.segments.length ?? 0;
    pill.classList.add('status-pill--busy');
    statusText.textContent =
      state.status === 'fetching'
        ? '读取字幕中...'
        : preCount > 0
          ? `已预标记 ${preCount} 处 · 精修中`
          : '端侧分析中...';
    titleEl.textContent = state.video?.title ?? '正在读取当前视频...';
    summaryEl.textContent =
      preCount > 0 ? '已启用快速跳过，端侧深度模型正在后台精修边界' : '端侧离线分析字幕与弹幕信号中...';
    if (!state.result || preCount === 0) return;
  }

  const result = state.result;
  if (!result) return;

  if (state.status === 'ready') {
    const activeSegs = result.segments.filter((s) => !s.ignored);
    const totalSkipSec = activeSegs.reduce((sum, s) => sum + Math.max(0, s.end - s.start), 0);
    if (activeSegs.length > 0) {
      pill.classList.add('status-pill--warn');
      statusText.textContent = `发现 ${activeSegs.length} 处恰饭`;
      summaryEl.textContent = `共可跳过 ${formatDurationCompact(totalSkipSec)} · 点击时间可跳转`;
    } else if (result.segments.length > 0) {
      pill.classList.add('status-pill--ok');
      statusText.textContent = '已忽略全部片段';
      summaryEl.textContent = '可随时点击下方「恢复」重新开启自动跳过';
    } else {
      pill.classList.add('status-pill--ok');
      statusText.textContent = '无恰饭广告';
      summaryEl.textContent = '端侧离线扫描完成，本视频未发现商业植入';
    }
    titleEl.textContent = state.video?.title ?? result.bvid;
  }

  // Developer diagnostics live neatly inside the collapsed Advanced drawer.
  const onnxLabel = result.stats.onnxModelLoaded
    ? `ONNX: ${result.stats.onnxModelName ?? '已加载'}${result.stats.onnxElapsedMs ? ` (${result.stats.onnxElapsedMs}ms)` : ''}`
    : result.stats.onnxError
      ? `ONNX失败: ${result.stats.onnxError.slice(0, 26)}`
      : 'ONNX: 未启用';

  const chips = [
    `耗时 ${result.stats.elapsedMs}ms`,
    `字幕 ${result.stats.subtitleCount}条`,
    `弹幕 ${result.stats.danmakuCount}条`,
    onnxLabel,
    `引擎 ${result.stats.engineUsed}`,
  ];
  for (const text of chips) {
    const chip = document.createElement('span');
    chip.className = 'meta-chip';
    chip.textContent = text;
    metaGrid.appendChild(chip);
  }

  for (const seg of result.segments) {
    const row = document.createElement('div');
    row.className = seg.ignored ? 'segment-item segment-item--ignored' : 'segment-item';

    const info = document.createElement('div');
    info.className = 'segment-info';

    const head = document.createElement('div');
    head.className = 'segment-head';

    const timeBtn = document.createElement('button');
    timeBtn.type = 'button';
    timeBtn.className = 'segment-time';
    timeBtn.textContent = `${formatTime(seg.start)} → ${formatTime(seg.end)}`;
    timeBtn.title = '点击跳转到此片段起点';
    timeBtn.addEventListener('click', () => {
      void sendToActiveTab({ type: 'JUMP_TO_TIME', time: seg.start });
    });

    const durBadge = document.createElement('span');
    durBadge.className = 'segment-dur';
    durBadge.textContent = formatDurationCompact(seg.end - seg.start);

    head.appendChild(timeBtn);
    head.appendChild(durBadge);

    const sub = document.createElement('div');
    sub.className = 'segment-sub';
    const pct = Math.round(seg.confidence * 100);
    const sourceLabel =
      seg.source === 'onnx-local'
        ? '端侧 AI 识别'
        : seg.source === 'danmaku-spike'
          ? '弹幕坐标回声校验'
          : seg.source === 'chrome-ai'
            ? 'Chrome AI 识别'
            : '多信号融合识别';
    sub.textContent = `${sourceLabel} · 置信 ${pct}%`;
    sub.title = seg.reason;

    info.appendChild(head);
    info.appendChild(sub);

    const toggleBtn = document.createElement('button');
    toggleBtn.type = 'button';
    toggleBtn.className = 'btn-ghost';
    toggleBtn.textContent = seg.ignored ? '恢复' : '不跳过';
    toggleBtn.addEventListener('click', async () => {
      await sendToActiveTab({
        type: 'TOGGLE_SEGMENT_IGNORE',
        segmentId: seg.id,
        ignored: !seg.ignored,
      });
      await refreshState();
    });

    row.appendChild(info);
    row.appendChild(toggleBtn);
    listEl.appendChild(row);
  }
}

let currentTabId: number | undefined;
let pollTimer: number | null = null;

function syncLoadingPoller(state: TabVideoState): void {
  const isBusy = state.status === 'fetching' || state.status === 'analyzing';
  if (isBusy && pollTimer === null) {
    pollTimer = window.setInterval(() => {
      void refreshState();
    }, 1000);
  } else if (!isBusy && pollTimer !== null) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

function renderUsageStats(stats: UsageStats): void {
  $<HTMLElement>('stat-scanned').textContent = String(stats.videosScanned);
  $<HTMLElement>('stat-skipped').textContent = String(stats.segmentsSkipped);
  const denom = Math.max(stats.segmentsSkipped, stats.skipsUndone);
  const undoRate = denom > 0 ? Math.round((stats.skipsUndone / denom) * 100) : 0;
  $<HTMLElement>('stat-undo').textContent = `${undoRate}%`;
  $<HTMLElement>('stat-undo').title = `撤销/忽略 ${stats.skipsUndone} 次`;
  $<HTMLElement>('stat-saved').textContent = formatDurationCompact(stats.secondsSaved);
}

async function refreshUsageStats(): Promise<void> {
  try {
    const stats =
      ((await chrome.runtime.sendMessage({ type: 'GET_USAGE_STATS' } satisfies RuntimeMessage)) as
        | UsageStats
        | undefined) ?? DEFAULT_USAGE_STATS;
    renderUsageStats(stats);
  } catch {
    renderUsageStats(DEFAULT_USAGE_STATS);
  }
}

async function refreshState(): Promise<void> {
  currentTabId = await getActiveTabId();
  const state = (await chrome.runtime.sendMessage({
    type: 'GET_TAB_STATE',
    tabId: currentTabId,
  } satisfies RuntimeMessage)) as TabVideoState;
  renderState(state);
  syncLoadingPoller(state);
  await refreshUsageStats();
}

async function initPopup(): Promise<void> {
  const cfg =
    ((await chrome.runtime.sendMessage({ type: 'GET_CONFIG' } satisfies RuntimeMessage)) as
      | DetectorConfig
      | undefined) ?? DEFAULT_CONFIG;

  const toggleEnabled = $<HTMLInputElement>('toggle-enabled');
  const toggleAutoSkip = $<HTMLInputElement>('toggle-autoskip');
  const toggleOnnx = $<HTMLInputElement>('toggle-onnx');
  const toggleChromeAi = $<HTMLInputElement>('toggle-chromeai');
  const toggleDanmaku = $<HTMLInputElement>('toggle-danmaku');
  const toggleComment = $<HTMLInputElement>('toggle-comment');
  const btnReanalyze = $<HTMLButtonElement>('btn-reanalyze');

  toggleEnabled.checked = cfg.enabled;
  toggleAutoSkip.checked = cfg.autoSkip;
  toggleOnnx.checked = cfg.enableOnnxModel;
  toggleChromeAi.checked = cfg.enableChromeAI;
  toggleDanmaku.checked = cfg.enableDanmakuFusion;
  toggleComment.checked = cfg.enableCommentAirdrop;
  renderSensitivityUI(thresholdToMode(cfg.minConfidence));

  toggleEnabled.addEventListener('change', () => updateConfig({ enabled: toggleEnabled.checked }));
  toggleAutoSkip.addEventListener('change', () =>
    updateConfig({ autoSkip: toggleAutoSkip.checked }),
  );
  toggleOnnx.addEventListener('change', () =>
    updateConfig({ enableOnnxModel: toggleOnnx.checked }),
  );
  toggleChromeAi.addEventListener('change', () =>
    updateConfig({ enableChromeAI: toggleChromeAi.checked }),
  );
  toggleDanmaku.addEventListener('change', () =>
    updateConfig({ enableDanmakuFusion: toggleDanmaku.checked }),
  );
  toggleComment.addEventListener('change', () =>
    updateConfig({ enableCommentAirdrop: toggleComment.checked }),
  );

  const segButtons = document.querySelectorAll<HTMLButtonElement>('#sensitivity-group .seg-btn');
  for (const btn of segButtons) {
    btn.addEventListener('click', async () => {
      const mode = btn.dataset.mode as SensitivityMode;
      const preset = SENSITIVITY_PRESETS[mode];
      if (!preset) return;
      renderSensitivityUI(mode);
      await updateConfig({ minConfidence: preset.threshold });
      await sendToActiveTab({ type: 'REANALYZE_ACTIVE' });
      window.setTimeout(() => void refreshState(), 400);
    });
  }

  btnReanalyze.addEventListener('click', async () => {
    await sendToActiveTab({ type: 'REANALYZE_ACTIVE' });
    window.setTimeout(() => void refreshState(), 400);
  });

  const collectorBtn = document.getElementById('btn-open-collector');
  if (collectorBtn) {
    collectorBtn.addEventListener('click', () => {
      void chrome.tabs.create({ url: chrome.runtime.getURL('collector.html') });
    });
  }

  $<HTMLButtonElement>('btn-reset-stats').addEventListener('click', async () => {
    const fresh = (await chrome.runtime.sendMessage({
      type: 'RESET_USAGE_STATS',
    } satisfies RuntimeMessage)) as UsageStats;
    renderUsageStats(fresh);
  });

  chrome.runtime.onMessage.addListener((msg: RuntimeMessage) => {
    if (msg.type === 'TAB_STATE_CHANGED' && msg.tabId === currentTabId) {
      renderState(msg.payload);
      syncLoadingPoller(msg.payload);
    }
  });

  window.addEventListener('unload', () => {
    if (pollTimer !== null) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
  });

  await refreshState();
}

void initPopup();
