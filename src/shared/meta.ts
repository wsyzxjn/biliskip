import type {
  AdSegment,
  DetectionSource,
  OnnxBackend,
  UsageEvent,
  UsageStats,
} from '../types/index.ts';

export type SensitivityMode = 'conservative' | 'balanced' | 'aggressive';

export const SENSITIVITY_PRESETS: Record<
  SensitivityMode,
  { label: string; selectLabel: string; threshold: number; hint: string }
> = {
  conservative: {
    label: '保守',
    selectLabel: '保守（尽量零误切）',
    threshold: 0.82,
    hint: '仅跳过高确定性广告，最大程度避免误切正片',
  },
  balanced: {
    label: '均衡',
    selectLabel: '均衡（推荐）',
    threshold: 0.75,
    hint: '兼顾召回与极低误切，适合大多数视频（推荐）',
  },
  aggressive: {
    label: '激进',
    selectLabel: '激进（覆盖软植入）',
    threshold: 0.65,
    hint: '尽量捕获软植入与全片广告，偶有误切可一键撤销',
  },
};

export const SENSITIVITY_MODES: SensitivityMode[] = ['conservative', 'balanced', 'aggressive'];

export function thresholdToMode(minConfidence: number): SensitivityMode {
  if (minConfidence >= 0.8) return 'conservative';
  if (minConfidence <= 0.69) return 'aggressive';
  return 'balanced';
}

export function modeToThreshold(mode: SensitivityMode): number {
  return SENSITIVITY_PRESETS[mode]?.threshold ?? 0.75;
}

export function formatDurationCompact(sec: number): string {
  const total = Math.max(0, Math.round(sec));
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  const rem = total % 60;
  if (minutes < 60) return rem > 0 ? `${minutes}分${rem}秒` : `${minutes}分`;
  const hours = Math.floor(minutes / 60);
  return `${hours}时${minutes % 60}分`;
}

export function sourceLabelOf(source: DetectionSource): string {
  switch (source) {
    case 'onnx-local':
      return '端侧 AI 识别';
    case 'tag-island':
      return '标签孤岛交叉识别';
    case 'danmaku-spike':
      return '弹幕坐标回声校验';
    case 'comment-airdrop':
      return '评论空降锚点';
    case 'chrome-ai':
      return 'Chrome AI 识别';
    default:
      return '多信号融合识别';
  }
}

export function onnxBackendLabel(backend?: OnnxBackend): string {
  switch (backend) {
    case 'native':
      return '原生';
    case 'webgpu':
      return 'WebGPU';
    case 'wasm':
      return 'WASM';
    default:
      return '';
  }
}

export function applyUsageEvent(current: UsageStats, event: UsageEvent): UsageStats {
  const next: UsageStats = { ...current };
  if (event.kind === 'video_scanned') {
    next.videosScanned += 1;
    if (event.hasAd) next.videosWithAds += 1;
  } else if (event.kind === 'segment_skipped') {
    next.segmentsSkipped += 1;
    next.secondsSaved += Math.max(0, Math.round(event.seconds));
  } else if (event.kind === 'skip_undone') {
    next.skipsUndone += 1;
  }
  return next;
}

export function partitionSegments(segments: AdSegment[]): {
  skipSegments: AdSegment[];
  markSegments: AdSegment[];
  ignoredSegments: AdSegment[];
} {
  const skipSegments: AdSegment[] = [];
  const markSegments: AdSegment[] = [];
  const ignoredSegments: AdSegment[] = [];

  for (const seg of segments) {
    if (seg.ignored) {
      ignoredSegments.push(seg);
    } else if (seg.action === 'mark') {
      markSegments.push(seg);
    } else {
      skipSegments.push(seg);
    }
  }

  return { skipSegments, markSegments, ignoredSegments };
}

export function formatReadyBadgeText(segments: AdSegment[]): string {
  const { skipSegments, markSegments } = partitionSegments(segments);
  if (skipSegments.length > 0 && markSegments.length > 0) {
    return `B站跳恰饭 · 识别到 ${skipSegments.length} 处恰饭，${markSegments.length} 处疑似植入(仅标记)`;
  }
  if (skipSegments.length > 0) {
    return `B站跳恰饭 · 识别到 ${skipSegments.length} 处恰饭`;
  }
  if (markSegments.length > 0) {
    return `B站跳恰饭 · 标记 ${markSegments.length} 处疑似植入（不自动跳过）`;
  }
  return 'B站跳恰饭 · 未检测到恰饭';
}

export function formatFastBadgeText(segments: AdSegment[]): string {
  const { skipSegments, markSegments } = partitionSegments(segments);
  if (skipSegments.length > 0) {
    return `B站跳恰饭 · 秒级预标记 ${skipSegments.length} 处，精修中...`;
  }
  if (markSegments.length > 0) {
    return `B站跳恰饭 · 预标 ${markSegments.length} 处疑似植入(仅标记)，精修中...`;
  }
  return 'B站跳恰饭 · 端侧分析中...';
}
