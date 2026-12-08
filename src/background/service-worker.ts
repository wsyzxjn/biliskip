import {
  DEFAULT_CONFIG,
  DEFAULT_USAGE_STATS,
  type DetectionResult,
  type DetectorConfig,
  type RuntimeMessage,
  type TabVideoState,
  type UsageEvent,
  type UsageStats,
} from '../types/index.ts';

const OFFSCREEN_URL = 'offscreen.html';
const tabStates = new Map<number, TabVideoState>();
let creatingOffscreen: Promise<void> | null = null;

function tabStateStorageKey(tabId: number): string {
  return `tabState:${tabId}`;
}

async function persistTabState(tabId: number, state: TabVideoState): Promise<void> {
  tabStates.set(tabId, state);
  try {
    await chrome.storage.session?.set({ [tabStateStorageKey(tabId)]: state });
  } catch {
    // Ignore storage quota/unavailable errors
  }
}

async function clearPersistedTabState(tabId: number): Promise<void> {
  tabStates.delete(tabId);
  try {
    await chrome.storage.session?.remove(tabStateStorageKey(tabId));
  } catch {
    // Ignore
  }
}

async function loadTabState(tabId: number): Promise<TabVideoState> {
  const cached = tabStates.get(tabId);
  if (cached && cached.status !== 'idle') return cached;

  // Survive MV3 Service Worker sleep/wake cycles via chrome.storage.session.
  try {
    const key = tabStateStorageKey(tabId);
    const stored = await chrome.storage.session?.get(key);
    const fromSession = stored?.[key] as TabVideoState | undefined;
    if (fromSession && fromSession.status !== 'idle') {
      tabStates.set(tabId, fromSession);
      return fromSession;
    }
  } catch {
    // Fall through to live content-script pull
  }

  // Final authoritative fallback: ask the live content script in the tab directly.
  try {
    const live = (await chrome.tabs.sendMessage(tabId, {
      type: 'GET_LOCAL_STATE',
    } satisfies RuntimeMessage)) as TabVideoState | undefined;
    if (live && live.status !== 'idle') {
      void persistTabState(tabId, live);
      updateBadge(tabId, live);
      return live;
    }
  } catch {
    // Active tab may not be a Bilibili video page
  }

  return cached ?? ({ status: 'idle' } satisfies TabVideoState);
}

async function ensureOffscreenDocument(): Promise<void> {
  if (!chrome.offscreen) return;

  const existing = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  if (existing.length > 0) return;

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = chrome.offscreen
    .createDocument({
      url: OFFSCREEN_URL,
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: 'Run on-device AI sponsor detection in an isolated worker',
    })
    .finally(() => {
      creatingOffscreen = null;
    });

  await creatingOffscreen;
}

async function getConfig(): Promise<DetectorConfig> {
  const stored = await chrome.storage.local.get('config');
  return { ...DEFAULT_CONFIG, ...(stored.config as Partial<DetectorConfig> | undefined) };
}

async function setConfig(patch: Partial<DetectorConfig>): Promise<DetectorConfig> {
  const current = await getConfig();
  const next = { ...current, ...patch };
  await chrome.storage.local.set({ config: next });
  return next;
}

let statsWriteChain: Promise<void> = Promise.resolve();

async function getUsageStats(): Promise<UsageStats> {
  const stored = await chrome.storage.local.get('usageStats');
  return {
    ...DEFAULT_USAGE_STATS,
    ...(stored.usageStats as Partial<UsageStats> | undefined),
  };
}

function recordUsageEvent(event: UsageEvent): Promise<UsageStats> {
  let latest: UsageStats = { ...DEFAULT_USAGE_STATS };
  statsWriteChain = statsWriteChain
    .then(async () => {
      const cur = await getUsageStats();
      if (event.kind === 'video_scanned') {
        cur.videosScanned += 1;
        if (event.hasAd) cur.videosWithAds += 1;
      } else if (event.kind === 'segment_skipped') {
        cur.segmentsSkipped += 1;
        cur.secondsSaved += Math.max(0, Math.round(event.seconds));
      } else if (event.kind === 'skip_undone') {
        cur.skipsUndone += 1;
      }
      latest = cur;
      await chrome.storage.local.set({ usageStats: cur });
    })
    .catch(() => {
      // Ignore transient storage errors
    });
  return statsWriteChain.then(() => latest);
}

async function resetUsageStats(): Promise<UsageStats> {
  const fresh = { ...DEFAULT_USAGE_STATS };
  await chrome.storage.local.set({ usageStats: fresh });
  return fresh;
}

function updateBadge(tabId: number, state: TabVideoState): void {
  if (state.status === 'ready' && state.result) {
    const activeCount = state.result.segments.filter((s) => !s.ignored).length;
    if (activeCount > 0) {
      void chrome.action.setBadgeText({ tabId, text: String(activeCount) });
      void chrome.action.setBadgeBackgroundColor({ tabId, color: '#f59e0b' });
      return;
    }
  }
  if (state.status === 'analyzing' || state.status === 'fetching') {
    void chrome.action.setBadgeText({ tabId, text: '...' });
    void chrome.action.setBadgeBackgroundColor({ tabId, color: '#64748b' });
    return;
  }
  void chrome.action.setBadgeText({ tabId, text: '' });
}

chrome.tabs.onRemoved.addListener((tabId) => {
  void clearPersistedTabState(tabId);
});

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, sender, sendResponse) => {
  if (msg.type === 'GET_CONFIG') {
    getConfig().then(sendResponse);
    return true;
  }

  if (msg.type === 'SET_CONFIG') {
    setConfig(msg.payload).then(sendResponse);
    return true;
  }

  if (msg.type === 'GET_USAGE_STATS') {
    getUsageStats().then(sendResponse);
    return true;
  }

  if (msg.type === 'RECORD_USAGE_EVENT') {
    recordUsageEvent(msg.event).then(sendResponse);
    return true;
  }

  if (msg.type === 'RESET_USAGE_STATS') {
    resetUsageStats().then(sendResponse);
    return true;
  }

  if (msg.type === 'UPDATE_TAB_STATE') {
    const tabId = sender.tab?.id;
    if (tabId !== undefined) {
      void persistTabState(tabId, msg.payload);
      updateBadge(tabId, msg.payload);
      // Push live state update to any open Popup window so it refreshes immediately.
      chrome.runtime
        .sendMessage({
          type: 'TAB_STATE_CHANGED',
          tabId,
          payload: msg.payload,
        } satisfies RuntimeMessage)
        .catch(() => {
          // Popup may not be open
        });
    }
    sendResponse({ ok: true });
    return true;
  }

  if (msg.type === 'GET_TAB_STATE') {
    const resolveTabState = async () => {
      let tabId = msg.tabId;
      if (tabId === undefined) {
        const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
        tabId = activeTab?.id;
      }
      if (tabId === undefined) return { status: 'idle' } satisfies TabVideoState;
      return loadTabState(tabId);
    };
    resolveTabState().then(sendResponse);
    return true;
  }

  if (msg.type === 'ANALYZE_VIDEO') {
    (async () => {
      // Keep the MV3 Service Worker alive during long-video (>30s) WASM inference.
      const keepAlive = setInterval(() => {
        chrome.runtime.getPlatformInfo(() => {
          // No-op heartbeat resets Chrome's 30s SW idle timer.
        });
      }, 15000);
      try {
        await ensureOffscreenDocument();
        let response: { ok: boolean; result?: DetectionResult; error?: string };
        try {
          response = (await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_ANALYZE',
            payload: msg.payload,
          } satisfies RuntimeMessage)) as { ok: boolean; result?: DetectionResult; error?: string };
        } catch {
          // Offscreen ES module listener may still be hydrating right after creation; retry once.
          await new Promise((r) => setTimeout(r, 180));
          response = (await chrome.runtime.sendMessage({
            type: 'OFFSCREEN_ANALYZE',
            payload: msg.payload,
          } satisfies RuntimeMessage)) as { ok: boolean; result?: DetectionResult; error?: string };
        }
        sendResponse(response);
      } catch (err) {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      } finally {
        clearInterval(keepAlive);
      }
    })();
    return true;
  }

  return false;
});
