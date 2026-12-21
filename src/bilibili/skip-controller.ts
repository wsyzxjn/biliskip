import type { AdSegment } from '../types/index.ts';

export interface SkipDecision {
  shouldSkip: boolean;
  segment?: AdSegment;
  targetTime?: number;
}

export interface LastSkipRecord {
  segment: AdSegment;
  fromTime: number;
}

export interface EvaluateOptions {
  duration?: number;
  now?: number;
}

const SKIP_COOLDOWN_MS = 1500;
const SEGMENT_END_MARGIN_SEC = 1.2;

/**
 * Pure state machine managing auto-skip decisions, seek-jitter cooldown, and undo/ignore behavior.
 * Always skips enabled segments (including on replay or seeking back) unless explicitly ignored.
 */
export class SkipController {
  private segments: AdSegment[] = [];
  private lastSkipAt = new Map<string, number>();
  private ignoredIds = new Set<string>();
  private lastSkip: LastSkipRecord | null = null;

  setSegments(segments: AdSegment[]): void {
    this.segments = segments.map((s) => ({
      ...s,
      ignored: this.ignoredIds.has(s.id) || Boolean(s.ignored),
    }));
    for (const s of this.segments) {
      if (s.ignored) this.ignoredIds.add(s.id);
    }
  }

  reset(): void {
    this.segments = [];
    this.lastSkipAt.clear();
    this.ignoredIds.clear();
    this.lastSkip = null;
  }

  getSegments(): AdSegment[] {
    return this.segments.map((s) => ({
      ...s,
      ignored: this.ignoredIds.has(s.id),
    }));
  }

  setSegmentIgnored(segmentId: string, ignored: boolean): void {
    if (ignored) {
      this.ignoredIds.add(segmentId);
      this.lastSkipAt.delete(segmentId);
    } else {
      this.ignoredIds.delete(segmentId);
      this.lastSkipAt.delete(segmentId);
    }
    this.segments = this.segments.map((s) =>
      s.id === segmentId ? { ...s, ignored } : s,
    );
  }

  evaluate(
    currentTime: number,
    autoSkip: boolean,
    options?: EvaluateOptions,
  ): SkipDecision {
    if (!autoSkip || this.segments.length === 0) {
      return { shouldSkip: false };
    }

    const now = options?.now ?? Date.now();
    const duration = options?.duration;

    for (const seg of this.segments) {
      if (seg.action === 'mark' || this.ignoredIds.has(seg.id)) {
        continue;
      }

      const effectiveEnd =
        typeof duration === 'number' && Number.isFinite(duration) && duration > 0
          ? Math.min(duration, seg.end)
          : seg.end;
      const triggerEnd = effectiveEnd - SEGMENT_END_MARGIN_SEC;
      const inTriggerZone = currentTime >= seg.start && currentTime < triggerEnd;

      if (!inTriggerZone) {
        // Playback is outside this segment (e.g. seek completed or replayed from start):
        // clear cooldown immediately so re-entering will always skip.
        this.lastSkipAt.delete(seg.id);
        continue;
      }

      const lastAt = this.lastSkipAt.get(seg.id);
      if (lastAt !== undefined && now - lastAt < SKIP_COOLDOWN_MS) {
        // Brief cooldown absorbs stale timeupdate events while an async seek is still settling.
        continue;
      }

      this.lastSkipAt.set(seg.id, now);
      this.lastSkip = { segment: seg, fromTime: Math.max(seg.start, currentTime) };
      return {
        shouldSkip: true,
        segment: seg,
        targetTime: effectiveEnd,
      };
    }

    return { shouldSkip: false };
  }

  undoLastSkip(): { segmentId: string; returnTime: number } | null {
    if (!this.lastSkip) return null;
    const { segment, fromTime } = this.lastSkip;
    this.ignoredIds.add(segment.id);
    this.lastSkipAt.delete(segment.id);
    this.segments = this.segments.map((s) =>
      s.id === segment.id ? { ...s, ignored: true } : s,
    );
    this.lastSkip = null;
    return {
      segmentId: segment.id,
      returnTime: Math.max(0, fromTime - 0.5),
    };
  }
}

export function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const mm = String(m).padStart(2, '0');
  const ss = String(rem).padStart(2, '0');
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}
