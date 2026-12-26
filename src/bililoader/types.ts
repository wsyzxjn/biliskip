import type { VideoSignalsRequest, VideoSignalsResponse } from '../bilibili/api.ts';
import type { AnalyzePayload, DetectionResult, UsageEvent, UsageStats } from '../types/index.ts';
import type defaults from './defaults.json';

export type BiliLoaderPluginConfig = typeof defaults;

export type NativeRuntimeSource = 'bundled' | 'downloaded' | 'none';
export type NativeRuntimePhase =
  | 'ready'
  | 'idle'
  | 'scheduled'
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

// BiliLoader passes only method arguments. Each player page owns its queue key.
export interface PluginMethods {
  fetchSignals(req: FetchSignalsRequest): Promise<FetchSignalsResponse>;
  analyzeVideo(ownerKey: string, req: AnalyzeVideoRequest): Promise<AnalyzeVideoResponse>;
  cancelAnalysis(ownerKey: string): void;
  getUsageStats(): UsageStats;
  recordUsageEvent(event: UsageEvent): UsageStats;
  resetUsageStats(): UsageStats;
  getNativeRuntimeStatus(): NativeRuntimeStatus;
  installNativeRuntime(): Promise<NativeRuntimeStatus>;
  removeNativeRuntime(): NativeRuntimeStatus;
  log(level: 'info' | 'warn' | 'error', message: string): void;
}
