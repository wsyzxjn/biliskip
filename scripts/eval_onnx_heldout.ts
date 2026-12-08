import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  createLocalOnnxAdapter,
  type OnnxModelManifest,
} from '../src/ai/onnx-adapter.ts';
import type { DanmakuItem, SubtitleCue } from '../src/types/index.ts';

interface DatasetRow {
  id: string;
  title: string;
  duration: number;
  sponsor_ranges: Array<[number, number]>;
  cues: SubtitleCue[];
  labels: number[];
}

const ROOT = resolve(import.meta.dirname, '..');
const MODELS_DIR = resolve(ROOT, 'models');
const DATA_PATH = resolve(ROOT, 'training/data/bsb_dataset.jsonl');
const DANMAKU_PATH = resolve(ROOT, 'training/data/bsb_danmaku.jsonl');
const VAL_IDS_PATH = resolve(ROOT, 'training/data/val_video_ids.json');

function intervalIoU(a: [number, number], b: [number, number]): number {
  const inter = Math.max(0, Math.min(a[1], b[1]) - Math.max(a[0], b[0]));
  const union = Math.max(a[1], b[1]) - Math.min(a[0], b[0]);
  return union > 0 ? inter / union : 0;
}

async function main() {
  const useDanmaku = process.argv.includes('--danmaku');
  const dmMap = new Map<string, DanmakuItem[]>();
  if (useDanmaku && existsSync(DANMAKU_PATH)) {
    for (const line of readFileSync(DANMAKU_PATH, 'utf-8').split('\n')) {
      if (!line.trim()) continue;
      const obj = JSON.parse(line) as { id: string; danmaku: Array<[number, string]> };
      dmMap.set(
        obj.id,
        obj.danmaku.map(([time, text]) => ({ time, text })),
      );
    }
  }

  const manifest = JSON.parse(
    readFileSync(resolve(MODELS_DIR, 'model-manifest.json'), 'utf-8'),
  ) as OnnxModelManifest;
  const modelBytes = new Uint8Array(readFileSync(resolve(MODELS_DIR, manifest.onnxFile)));
  const vocabText = manifest.vocabFile
    ? readFileSync(resolve(MODELS_DIR, manifest.vocabFile), 'utf-8')
    : undefined;
  const tokenizerJsonText = manifest.tokenizerFile
    ? readFileSync(resolve(MODELS_DIR, manifest.tokenizerFile), 'utf-8')
    : undefined;

  const engine = createLocalOnnxAdapter();
  await engine.initFromBuffers({ manifest, modelBytes, vocabText, tokenizerJsonText });
  console.log(
    `[Eval] Loaded ONNX model in WASM: ${manifest.name} (${manifest.onnxFile}) mode=${useDanmaku ? 'MULTIMODAL(Sub+Danmaku)' : 'SUBTITLE-ONLY'}`,
  );

  const valIds = new Set<string>(JSON.parse(readFileSync(VAL_IDS_PATH, 'utf-8')) as string[]);
  const rows: DatasetRow[] = readFileSync(DATA_PATH, 'utf-8')
    .split('\n')
    .filter((l) => l.trim().length > 0)
    .map((l) => JSON.parse(l) as DatasetRow)
    .filter((r) => valIds.has(r.id));

  let posVideos = 0;
  let posCaught = 0;
  let iouSum = 0;
  let cleanVideos = 0;
  let cleanFpVideos = 0;
  let totalMs = 0;

  for (const row of rows) {
    const t0 = performance.now();
    const dm = useDanmaku ? dmMap.get(row.id) : undefined;
    const preds = await engine.detect(row.cues, row.duration, dm);
    const ms = Math.round(performance.now() - t0);
    totalMs += ms;

    const isPos = row.sponsor_ranges.length > 0;
    if (isPos) {
      posVideos++;
      let bestIou = 0;
      for (const gt of row.sponsor_ranges) {
        for (const p of preds) {
          bestIou = Math.max(bestIou, intervalIoU([p.start, p.end], gt));
        }
      }
      if (bestIou >= 0.35) {
        posCaught++;
      }
      iouSum += bestIou;
      const gtStr = row.sponsor_ranges.map((g) => `[${g[0]}-${g[1]}]`).join(',');
      const predStr = preds.map((p) => `[${p.start}-${p.end} (${Math.round(p.confidence * 100)}%)]`).join(', ') || 'NONE';
      console.log(
        `  [POS IoU=${bestIou.toFixed(2)} ${ms}ms] ${row.id} GT=${gtStr} PRED=${predStr} | ${row.title.slice(0, 26)}`,
      );
    } else {
      cleanVideos++;
      if (preds.length > 0) {
        cleanFpVideos++;
        const predStr = preds.map((p) => `[${p.start}-${p.end} (${Math.round(p.confidence * 100)}%)]`).join(', ');
        console.log(
          `  [CLEAN FP! ${ms}ms] ${row.id} PRED=${predStr} | ${row.title.slice(0, 26)}`,
        );
      } else {
        console.log(`  [CLEAN OK ${ms}ms] ${row.id} | ${row.title.slice(0, 26)}`);
      }
    }
  }

  const label = useDanmaku
    ? 'MULTIMODAL (SUBTITLE + BURSTY DANMAKU, 0 COMMENTS)'
    : 'SUBTITLE-ONLY (0 DANMAKU, 0 COMMENTS)';
  console.log(`\n=== HELD-OUT REAL BILIBILI VIDEO EVALUATION (${label}) ===`);
  console.log(`Sponsor Videos Caught (IoU>=0.35): ${posCaught}/${posVideos} (${((posCaught / Math.max(1, posVideos)) * 100).toFixed(1)}%)`);
  console.log(`Mean Segment IoU on Sponsor Videos: ${(iouSum / Math.max(1, posVideos)).toFixed(3)}`);
  console.log(`Clean Videos Zero-False-Positive Rate: ${cleanVideos - cleanFpVideos}/${cleanVideos} (${(((cleanVideos - cleanFpVideos) / Math.max(1, cleanVideos)) * 100).toFixed(1)}%)`);
  console.log(`Avg WASM Inference Latency / Video: ${Math.round(totalMs / Math.max(1, rows.length))} ms`);
}

void main();
