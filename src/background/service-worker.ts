import {
  AnalysisResultCache,
  buildAnalysisCacheKey,
  isCacheableResult,
  type SerializedCacheEntry,
} from '../shared/cache.ts';
import { applyUsageEvent, partitionSegments } from '../shared/meta.ts';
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
const analysisCache = new AnalysisResultCache();
let cacheInitPromise: Promise<void> | null = null;
const inFlightAnalyses = new Map<
  string,
  Promise<{ ok: boolean; result?: DetectionResult; cancelled?: boolean; error?: string }>
>();

async function ensureAnalysisCacheLoaded(): Promise<void> {
  if (!cacheInitPromise) {
    cacheInitPromise = chrome.storage.local
      .get('analysisCache')
      .then((stored) => {
        analysisCache.load(stored.analysisCache as SerializedCacheEntry[] | undefined);
      })
      .catch(() => {
        // Ignore storage read errors
      });
  }
  await cacheInitPromise;
}

async function persistAnalysisCache(): Promise<void> {
  try {
    await chrome.storage.local.set({ analysisCache: analysisCache.serialize() });
  } catch {
    // Ignore quota errors
  }
}

function cancelOffscreenOwner(ownerKey: string): void {
  chrome.runtime
    .sendMessage({
      type: 'OFFSCREEN_CANCEL',
      ownerKey,
    } satisfies RuntimeMessage)
    .catch(() => {
      // Offscreen document may not be running
    });
}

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
      latest = applyUsageEvent(await getUsageStats(), event);
      await chrome.storage.local.set({ usageStats: latest });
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
    const { skipSegments, markSegments } = partitionSegments(state.result.segments);
    if (skipSegments.length > 0) {
      void chrome.action.setBadgeText({ tabId, text: String(skipSegments.length) });
      void chrome.action.setBadgeBackgroundColor({ tabId, color: '#f59e0b' });
      return;
    }
    if (markSegments.length > 0) {
      void chrome.action.setBadgeText({ tabId, text: String(markSegments.length) });
      void chrome.action.setBadgeBackgroundColor({ tabId, color: '#94a3b8' });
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
  cancelOffscreenOwner(`tab:${tabId}`);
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

  if (msg.type === 'CANCEL_ANALYSIS') {
    const tabId = sender.tab?.id;
    if (tabId !== undefined) {
      cancelOffscreenOwner(`tab:${tabId}`);
    }
    sendResponse({ ok: true });
    return true;
  }

  if (msg.type === 'ANALYZE_VIDEO') {
    (async () => {
      await ensureAnalysisCacheLoaded();
      const tabId = sender.tab?.id;
      const ownerKey = tabId !== undefined ? `tab:${tabId}` : 'tab:unknown';
      const cacheKey = buildAnalysisCacheKey(msg.payload);
      const flightKey = `${ownerKey}:${cacheKey}`;

      if (!msg.force) {
        const cached = analysisCache.get(cacheKey);
        if (cached) {
          cancelOffscreenOwner(ownerKey);
          sendResponse({ ok: true, result: cached });
          return;
        }
        const existing = inFlightAnalyses.get(flightKey);
        if (existing) {
          sendResponse(await existing);
          return;
        }
      }

      // Keep the MV3 Service Worker alive during long-video (>30s) WASM inference.
      const keepAlive = setInterval(() => {
        chrome.runtime.getPlatformInfo(() => {
          // No-op heartbeat resets Chrome's 30s SW idle timer.
        });
      }, 15000);
      const job = (async () => {
        try {
          await ensureOffscreenDocument();
          let response: {
            ok: boolean;
            result?: DetectionResult;
            cancelled?: boolean;
            error?: string;
          };
          const analyzeMsg = {
            type: 'OFFSCREEN_ANALYZE',
            payload: msg.payload,
            ownerKey,
          } satisfies RuntimeMessage;
          try {
            response = (await chrome.runtime.sendMessage(analyzeMsg)) as typeof response;
          } catch {
            // Offscreen ES module listener may still be hydrating right after creation; retry once.
            await new Promise((r) => setTimeout(r, 180));
            response = (await chrome.runtime.sendMessage(analyzeMsg)) as typeof response;
          }
          if (response?.ok && response.result && isCacheableResult(msg.payload, response.result)) {
            analysisCache.set(cacheKey, response.result);
            void persistAnalysisCache();
          }
          return response;
        } catch (err) {
          return {
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          };
        } finally {
          clearInterval(keepAlive);
        }
      })().finally(() => {
        if (inFlightAnalyses.get(flightKey) === job) {
          inFlightAnalyses.delete(flightKey);
        }
      });

      inFlightAnalyses.set(flightKey, job);
      sendResponse(await job);
    })();
    return true;
  }

  return false;
});
