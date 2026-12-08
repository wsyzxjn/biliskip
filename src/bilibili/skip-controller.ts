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

/**
 * Pure state machine managing auto-skip decisions, anti-loop protection, and undo behavior.
 */
export class SkipController {
  private segments: AdSegment[] = [];
  private skippedIds = new Set<string>();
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
    this.skippedIds.clear();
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
    } else {
      this.ignoredIds.delete(segmentId);
      this.skippedIds.delete(segmentId);
    }
    this.segments = this.segments.map((s) =>
      s.id === segmentId ? { ...s, ignored } : s,
    );
  }

  evaluate(currentTime: number, autoSkip: boolean): SkipDecision {
    if (!autoSkip || this.segments.length === 0) {
      return { shouldSkip: false };
    }

    for (const seg of this.segments) {
      if (this.ignoredIds.has(seg.id) || this.skippedIds.has(seg.id)) {
        continue;
      }
      // Trigger when playback enters [start, end - 1.2s]
      if (currentTime >= seg.start && currentTime < seg.end - 1.2) {
        this.skippedIds.add(seg.id);
        this.lastSkip = { segment: seg, fromTime: Math.max(seg.start, currentTime) };
        return {
          shouldSkip: true,
          segment: seg,
          targetTime: seg.end,
        };
      }
    }

    return { shouldSkip: false };
  }

  undoLastSkip(): { segmentId: string; returnTime: number } | null {
    if (!this.lastSkip) return null;
    const { segment, fromTime } = this.lastSkip;
    this.ignoredIds.add(segment.id);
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
