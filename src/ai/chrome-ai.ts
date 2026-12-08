import type { AdSegment, SubtitleCue } from '../types/index.ts';

/**
 * Chrome Built-in On-Device AI (Gemini Nano / Prompt API) adapter.
 * Zero external API calls, zero model bundle inside the extension.
 * Supports both the modern global `LanguageModel` API and legacy `window.ai.languageModel`.
 */

interface ChromeAiSession {
  prompt(input: string): Promise<string>;
  destroy(): void;
}

interface ChromeLanguageModelFactory {
  availability?: () => Promise<string>;
  capabilities?: () => Promise<{ available: string }>;
  create: (options?: {
    systemPrompt?: string;
    initialPrompts?: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>;
    temperature?: number;
    topK?: number;
  }) => Promise<ChromeAiSession>;
}

function getLanguageModelFactory(): ChromeLanguageModelFactory | null {
  const g = globalThis as unknown as {
    LanguageModel?: ChromeLanguageModelFactory;
    ai?: { languageModel?: ChromeLanguageModelFactory };
  };
  return g.LanguageModel ?? g.ai?.languageModel ?? null;
}

export async function isChromeAiAvailable(): Promise<boolean> {
  const factory = getLanguageModelFactory();
  if (!factory) return false;
  try {
    if (typeof factory.availability === 'function') {
      const state = await factory.availability();
      return state === 'available' || state === 'readily';
    }
    if (typeof factory.capabilities === 'function') {
      const caps = await factory.capabilities();
      return caps?.available === 'readily' || caps?.available === 'available';
    }
    return false;
  } catch {
    return false;
  }
}

function formatCompactTranscript(cues: SubtitleCue[], maxChars = 6500): string {
  const lines: string[] = [];
  let total = 0;
  for (const cue of cues) {
    const line = `[${Math.floor(cue.from)}] ${cue.content}`;
    if (total + line.length + 1 > maxChars) break;
    lines.push(line);
    total += line.length + 1;
  }
  return lines.join('\n');
}

interface RawAiSegment {
  start: number;
  end: number;
  confidence?: number;
  reason?: string;
}

export function parseAiSegmentsJson(rawOutput: string, duration: number): AdSegment[] {
  const match = rawOutput.match(/\[[\s\S]*\]/);
  if (!match) return [];
  try {
    const parsed = JSON.parse(match[0]) as RawAiSegment[];
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item) =>
          typeof item.start === 'number' &&
          typeof item.end === 'number' &&
          Number.isFinite(item.start) &&
          Number.isFinite(item.end) &&
          item.end - item.start >= 8 &&
          (duration <= 0 || item.start < duration),
      )
      .map((item, idx) => ({
        id: `chrome-ai-${idx}-${Math.round(item.start)}`,
        start: Math.max(0, Number(item.start.toFixed(1))),
        end: Math.min(duration > 0 ? duration : item.end, Number(item.end.toFixed(1))),
        confidence:
          typeof item.confidence === 'number'
            ? Math.min(0.99, Math.max(0.5, Number(item.confidence.toFixed(2))))
            : 0.82,
        source: 'chrome-ai' as const,
        reason: item.reason ? `端侧AI: ${String(item.reason).slice(0, 40)}` : '端侧 Chrome AI 语义识别',
        category: 'sponsor' as const,
      }));
  } catch {
    return [];
  }
}

export async function detectWithChromeAi(
  cues: SubtitleCue[],
  videoTitle: string,
  duration: number,
): Promise<AdSegment[]> {
  const factory = getLanguageModelFactory();
  if (!factory || cues.length === 0) return [];

  const available = await isChromeAiAvailable();
  if (!available) return [];

  let session: ChromeAiSession | null = null;
  try {
    const systemPrompt = [
      '你是B站视频恰饭/植入广告检测器。',
      '根据带秒级时间戳 [秒] 的字幕，找出商业赞助、带货口播、产品植入广告片段。',
      '注意：不要把视频本身评测的主角内容误判为广告，只标记赞助商推广、引导点击蓝链/领券/下载的片段。',
      '严格只输出 JSON 数组，例如 [{"start": 120, "end": 185, "confidence": 0.9, "reason": "推广某商品并引导领券"}]。若无广告，输出 []。',
    ].join('');

    session = await factory.create({
      systemPrompt,
      temperature: 0.1,
      topK: 3,
    });

    const transcript = formatCompactTranscript(cues);
    const prompt = `视频标题：${videoTitle}\n总时长：${Math.round(duration)}秒\n字幕如下：\n${transcript}\n\n请输出广告片段 JSON 数组：`;
    const response = await session.prompt(prompt);
    return parseAiSegmentsJson(response, duration);
  } catch (err) {
    console.warn('[BiliSkip] Chrome 内置 AI 推理失败，自动回退:', err);
    return [];
  } finally {
    try {
      session?.destroy();
    } catch {
      // ignore cleanup error
    }
  }
}
