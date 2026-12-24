import type { VideoSignalsRequest, VideoSignalsResponse } from '../bilibili/api.ts';
import type {
  AnalyzePayload,
  DetectionResult,
  DetectorConfig,
  UsageEvent,
  UsageStats,
} from '../types/index.ts';

export const BILILOADER_PLUGIN_ID = 'biliskip';

export interface BiliLoaderPluginConfig extends DetectorConfig {
  showInspectorPill: boolean;
  autoDownloadNativeRuntime: boolean;
}

export const BILILOADER_DEFAULT_CONFIG: BiliLoaderPluginConfig = {
  enabled: true,
  autoSkip: true,
  minConfidence: 0.75,
  enableChromeAI: false,
  enableOnnxModel: true,
  enableDanmakuFusion: true,
  enableCommentAirdrop: true,
  enableTagIsland: true,
  showProgressMarkers: true,
  showSkipToast: true,
  showInspectorPill: true,
  autoDownloadNativeRuntime: true,
};

export type NativeRuntimeSource = 'bundled' | 'downloaded' | 'none';
export type NativeRuntimePhase =
  | 'ready'
  | 'idle'
  | 'downloading'
  | 'extracting'
  | 'error'
  | 'unsupported';

export interface NativeRuntimeStatus {
  target: string;
  phase: NativeRuntimePhase;
  source: NativeRuntimeSource;
  ortVersion?: string;
  installedVersion?: string;
  downloadSize?: number;
  downloadedBytes?: number;
  totalBytes?: number;
  autoDownloadEnabled: boolean;
  canDownload: boolean;
  error?: string;
}

export type FetchSignalsRequest = VideoSignalsRequest;
export type FetchSignalsResponse = VideoSignalsResponse;

export interface AnalyzeVideoRequest {
  payload: AnalyzePayload;
  force?: boolean;
}

export interface AnalyzeVideoResponse {
  result?: DetectionResult;
  cancelled?: boolean;
}

export interface BiliSkipBridge {
  standalonePlayer?: boolean;
  readConfig(): Promise<Partial<BiliLoaderPluginConfig>>;
  writeConfig(patch: Partial<BiliLoaderPluginConfig>): Promise<BiliLoaderPluginConfig>;
  fetchSignals(req: FetchSignalsRequest): Promise<FetchSignalsResponse>;
  analyzeVideo(req: AnalyzeVideoRequest): Promise<AnalyzeVideoResponse>;
  cancelAnalysis(): Promise<void>;
  getUsageStats(): Promise<UsageStats>;
  recordUsageEvent(event: UsageEvent): Promise<UsageStats>;
  resetUsageStats(): Promise<UsageStats>;
  getNativeRuntimeStatus(): Promise<NativeRuntimeStatus>;
  installNativeRuntime(): Promise<NativeRuntimeStatus>;
  removeNativeRuntime(): Promise<NativeRuntimeStatus>;
  log(level: 'info' | 'warn' | 'error', message: string): void;
  onConfigChanged(listener: (config: Partial<BiliLoaderPluginConfig>) => void): () => void;
  onNativeRuntimeStatusChanged?(listener: (status: NativeRuntimeStatus) => void): () => void;
}
