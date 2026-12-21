export interface SubtitleCue {
  from: number;
  to: number;
  content: string;
}

export interface DanmakuItem {
  time: number;
  text: string;
}

export interface CommentItem {
  rpid: string;
  content: string;
  like: number;
}

export interface VideoTag {
  name: string;
  type?: string;
}

export interface VideoContext {
  bvid: string;
  aid: number;
  cid: number;
  title: string;
  desc?: string;
  tags?: VideoTag[];
  duration: number;
  page: number;
}

export type DetectionSource =
  | 'local-fusion'
  | 'chrome-ai'
  | 'onnx-local'
  | 'comment-airdrop'
  | 'danmaku-spike'
  | 'tag-island';

export type OnnxBackend = 'native' | 'webgpu' | 'wasm' | 'none';

export interface AdSegment {
  id: string;
  start: number;
  end: number;
  confidence: number; // 0.0 - 1.0
  source: DetectionSource;
  reason: string;
  category: 'sponsor' | 'selfpromo' | 'interaction';
  /** 'skip' (default) auto-skips when enabled; 'mark' highlights softly on timeline without auto-skipping */
  action?: 'skip' | 'mark';
  /** If true, user clicked Undo or disabled skipping for this segment */
  ignored?: boolean;
}

export interface DetectorConfig {
  enabled: boolean;
  autoSkip: boolean;
  minConfidence: number; // Default 0.62
  enableChromeAI: boolean;
  enableOnnxModel: boolean;
  enableDanmakuFusion: boolean;
  enableCommentAirdrop: boolean;
  enableTagIsland: boolean;
  showProgressMarkers: boolean;
  showSkipToast: boolean;
}

export const DEFAULT_CONFIG: DetectorConfig = {
  enabled: true,
  autoSkip: true,
  minConfidence: 0.75,
  enableChromeAI: true,
  enableOnnxModel: true,
  enableDanmakuFusion: true,
  enableCommentAirdrop: true,
  enableTagIsland: true,
  showProgressMarkers: true,
  showSkipToast: true,
};

export interface DetectionStats {
  engineUsed: string;
  subtitleCount: number;
  danmakuCount: number;
  commentCount: number;
  elapsedMs: number;
  chromeAiAvailable: boolean;
  onnxModelLoaded: boolean;
  onnxBackend?: OnnxBackend;
  onnxModelName?: string;
  onnxElapsedMs?: number;
  onnxError?: string;
}

export interface DetectionResult {
  bvid: string;
  cid: number;
  segments: AdSegment[];
  stats: DetectionStats;
  analyzedAt: number;
}

export interface TabVideoState {
  status: 'idle' | 'fetching' | 'analyzing' | 'ready' | 'error';
  video?: VideoContext;
  result?: DetectionResult;
  error?: string;
}

export interface AnalyzePayload {
  video: VideoContext;
  subtitles: SubtitleCue[];
  danmaku: DanmakuItem[];
  comments: CommentItem[];
  config: DetectorConfig;
}

export interface UsageStats {
  videosScanned: number;
  videosWithAds: number;
  segmentsSkipped: number;
  skipsUndone: number;
  secondsSaved: number;
}

export const DEFAULT_USAGE_STATS: UsageStats = {
  videosScanned: 0,
  videosWithAds: 0,
  segmentsSkipped: 0,
  skipsUndone: 0,
  secondsSaved: 0,
};

export type UsageEvent =
  | { kind: 'video_scanned'; hasAd: boolean }
  | { kind: 'segment_skipped'; seconds: number }
  | { kind: 'skip_undone' };

export type RuntimeMessage =
  | { type: 'ANALYZE_VIDEO'; payload: AnalyzePayload; force?: boolean }
  | { type: 'CANCEL_ANALYSIS' }
  | { type: 'OFFSCREEN_ANALYZE'; payload: AnalyzePayload; ownerKey?: string }
  | { type: 'OFFSCREEN_CANCEL'; ownerKey: string }
  | { type: 'UPDATE_TAB_STATE'; payload: TabVideoState }
  | { type: 'TAB_STATE_CHANGED'; tabId: number; payload: TabVideoState }
  | { type: 'GET_TAB_STATE'; tabId?: number }
  | { type: 'GET_LOCAL_STATE' }
  | { type: 'GET_CONFIG' }
  | { type: 'SET_CONFIG'; payload: Partial<DetectorConfig> }
  | { type: 'GET_USAGE_STATS' }
  | { type: 'RECORD_USAGE_EVENT'; event: UsageEvent }
  | { type: 'RESET_USAGE_STATS' }
  | { type: 'JUMP_TO_TIME'; time: number }
  | { type: 'TOGGLE_SEGMENT_IGNORE'; segmentId: string; ignored: boolean }
  | { type: 'REANALYZE_ACTIVE' };
