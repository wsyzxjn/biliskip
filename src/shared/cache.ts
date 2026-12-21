import type { AnalyzePayload, DetectionResult } from '../types/index.ts';

export const ANALYSIS_CACHE_SCHEMA = 'v1';
const DEFAULT_MAX_ENTRIES = 150;
const DEFAULT_TTL_MS = 7 * 24 * 60 * 60 * 1000;

export interface SerializedCacheEntry {
  key: string;
  savedAt: number;
  result: DetectionResult;
}

export function buildAnalysisCacheKey(payload: AnalyzePayload): string {
  const { video, config } = payload;
  return [
    ANALYSIS_CACHE_SCHEMA,
    video.bvid,
    video.cid,
    config.minConfidence.toFixed(2),
    config.enableOnnxModel ? 1 : 0,
    config.enableDanmakuFusion ? 1 : 0,
    config.enableCommentAirdrop ? 1 : 0,
    config.enableTagIsland ? 1 : 0,
    config.enableChromeAI ? 1 : 0,
  ].join(':');
}

export function isCacheableResult(payload: AnalyzePayload, result: DetectionResult): boolean {
  if (payload.config.enableOnnxModel && payload.subtitles.length > 0 && !result.stats.onnxModelLoaded) {
    return false;
  }
  return true;
}

export class AnalysisResultCache {
  private entries = new Map<string, { savedAt: number; result: DetectionResult }>();
  private maxEntries: number;
  private ttlMs: number;

  constructor(options?: { maxEntries?: number; ttlMs?: number }) {
    this.maxEntries = options?.maxEntries ?? DEFAULT_MAX_ENTRIES;
    this.ttlMs = options?.ttlMs ?? DEFAULT_TTL_MS;
  }

  load(items: SerializedCacheEntry[] | undefined | null, now = Date.now()): void {
    this.entries.clear();
    if (!Array.isArray(items)) return;
    for (const item of items) {
      if (!item || typeof item.key !== 'string' || !item.result) continue;
      if (typeof item.savedAt !== 'number' || now - item.savedAt > this.ttlMs) continue;
      this.entries.set(item.key, { savedAt: item.savedAt, result: item.result });
    }
    this.trim();
  }

  serialize(now = Date.now()): SerializedCacheEntry[] {
    const out: SerializedCacheEntry[] = [];
    for (const [key, entry] of this.entries.entries()) {
      if (now - entry.savedAt > this.ttlMs) continue;
      out.push({ key, savedAt: entry.savedAt, result: entry.result });
    }
    return out;
  }

  get(key: string, now = Date.now()): DetectionResult | null {
    const entry = this.entries.get(key);
    if (!entry) return null;
    if (now - entry.savedAt > this.ttlMs) {
      this.entries.delete(key);
      return null;
    }
    // Refresh LRU order
    this.entries.delete(key);
    this.entries.set(key, entry);
    return entry.result;
  }

  set(key: string, result: DetectionResult, now = Date.now()): void {
    this.entries.delete(key);
    this.entries.set(key, { savedAt: now, result });
    this.trim();
  }

  get size(): number {
    return this.entries.size;
  }

  private trim(): void {
    while (this.entries.size > this.maxEntries) {
      const oldestKey = this.entries.keys().next().value;
      if (!oldestKey) break;
      this.entries.delete(oldestKey);
    }
  }
}
