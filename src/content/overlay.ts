import type { AdSegment } from '../types/index.ts';
import { formatTime } from '../bilibili/skip-controller.ts';

const MARKER_LAYER_ID = 'biliskip-progress-layer';
const TOAST_ID = 'biliskip-toast';
const BADGE_ID = 'biliskip-status-badge';

export class PlayerOverlay {
  private toastTimer: number | null = null;
  private badgeTimer: number | null = null;

  private getPlayerContainer(): HTMLElement | null {
    return (
      document.querySelector<HTMLElement>('.bpx-player-video-area') ??
      document.querySelector<HTMLElement>('.bilibili-player-video-wrap') ??
      document.querySelector<HTMLElement>('#bilibili-player')
    );
  }

  private getProgressContainer(): HTMLElement | null {
    return (
      document.querySelector<HTMLElement>('.bpx-player-progress-schedule') ??
      document.querySelector<HTMLElement>('.bpx-player-progress') ??
      document.querySelector<HTMLElement>('.bilibili-player-video-progress')
    );
  }

  renderProgressMarkers(segments: AdSegment[], duration: number, visible: boolean): void {
    const existing = document.getElementById(MARKER_LAYER_ID);
    if (existing) existing.remove();

    if (!visible || segments.length === 0 || duration <= 0) return;

    const progressEl = this.getProgressContainer();
    if (!progressEl) return;

    const layer = document.createElement('div');
    layer.id = MARKER_LAYER_ID;
    layer.className = 'biliskip-progress-layer';

    for (const seg of segments) {
      const leftPct = Math.max(0, Math.min(100, (seg.start / duration) * 100));
      const widthPct = Math.max(0.4, Math.min(100 - leftPct, ((seg.end - seg.start) / duration) * 100));

      const bar = document.createElement('div');
      bar.className = seg.ignored
        ? 'biliskip-progress-segment biliskip-progress-segment--ignored'
        : seg.action === 'mark'
          ? 'biliskip-progress-segment biliskip-progress-segment--mark'
        : 'biliskip-progress-segment';
      bar.style.left = `${leftPct}%`;
      bar.style.width = `${widthPct}%`;
      const prefix = seg.action === 'mark' ? '疑似植入（仅标记，不自动跳过）' : '恰饭片段';
      bar.title = `${prefix} ${formatTime(seg.start)}-${formatTime(seg.end)} (${Math.round(seg.confidence * 100)}%) · ${seg.reason}`;
      layer.appendChild(bar);
    }

    progressEl.appendChild(layer);
  }

  showSkipToast(segment: AdSegment, onUndo: () => void): void {
    const container = this.getPlayerContainer();
    if (!container) return;

    this.hideToast();

    const toast = document.createElement('div');
    toast.id = TOAST_ID;
    toast.className = 'biliskip-toast';

    const text = document.createElement('span');
    text.className = 'biliskip-toast-text';
    text.textContent = `已跳过恰饭 ${formatTime(segment.start)} → ${formatTime(segment.end)}`;

    const undoBtn = document.createElement('button');
    undoBtn.type = 'button';
    undoBtn.className = 'biliskip-toast-btn';
    undoBtn.textContent = '撤销';
    undoBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.hideToast();
      onUndo();
    });

    toast.appendChild(text);
    toast.appendChild(undoBtn);
    container.appendChild(toast);

    this.toastTimer = window.setTimeout(() => {
      this.hideToast();
    }, 5500);
  }

  hideToast(): void {
    if (this.toastTimer !== null) {
      clearTimeout(this.toastTimer);
      this.toastTimer = null;
    }
    document.getElementById(TOAST_ID)?.remove();
  }

  showStatusBadge(message: string, autoHideMs = 4000): void {
    const container = this.getPlayerContainer();
    if (!container) return;

    if (this.badgeTimer !== null) {
      clearTimeout(this.badgeTimer);
      this.badgeTimer = null;
    }

    let badge = document.getElementById(BADGE_ID);
    if (!badge) {
      badge = document.createElement('div');
      badge.id = BADGE_ID;
      badge.className = 'biliskip-status-badge';
      container.appendChild(badge);
    }
    badge.textContent = message;
    badge.classList.remove('biliskip-hidden');

    if (autoHideMs > 0) {
      this.badgeTimer = window.setTimeout(() => {
        badge?.classList.add('biliskip-hidden');
      }, autoHideMs);
    }
  }

  clear(): void {
    document.getElementById(MARKER_LAYER_ID)?.remove();
    this.hideToast();
    document.getElementById(BADGE_ID)?.remove();
  }
}
