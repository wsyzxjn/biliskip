import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { analyzeVideoOnDevice } from '../src/ai/engine.ts';
import {
  createLocalOnnxAdapter,
  type LocalOnnxEngine,
  type OnnxModelManifest,
} from '../src/ai/onnx-adapter.ts';
import {
  DEFAULT_CONFIG,
  type AdSegment,
  type DanmakuItem,
  type SubtitleCue,
} from '../src/types/index.ts';

interface DatasetRow {
  id: string;
  title: string;
  duration: number;
  sponsor_ranges: Array<[number, number]>;
  label_source?: string;
  cues: SubtitleCue[];
  labels: number[];
}

interface ScenarioMetrics {
  posTotal: number;
  posCaught: number;
  posAnyHit: number;
  iouAllSum: number;
  iouCaughtSum: number;
  startAbsErrs: number[];
  startSignedErrs: number[];
  endAbsErrs: number[];
  overSkipSecs: number[];
  underSkipSecs: number[];
  cleanTotal: number;
  cleanFp: number;
  cleanFpSecs: number;
  latenciesMs: number[];
  details: string[];
}

const ROOT = resolve(import.meta.dirname, '..');
const MODELS_DIR = resolve(ROOT, 'models');
const DATA_PATH = resolve(ROOT, 'training/data/bsb_dataset.jsonl');
const DANMAKU_PATH = resolve(ROOT, 'training/data/bsb_danmaku.jsonl');
const CREATORS_PATH = resolve(ROOT, 'training/data/bsb_creators.json');
const VAL_IDS_PATH = resolve(ROOT, 'training/data/val_video_ids.json');

function intervalIoU(a: [number, number], b: [number, number]): number {
  const inter = Math.max(0, Math.min(a[1], b[1]) - Math.max(a[0], b[0]));
  const union = Math.max(a[1], b[1]) - Math.min(a[0], b[0]);
  return union > 0 ? inter / union : 0;
}

function median(arr: number[]): number {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function mean(arr: number[]): number {
  return arr.length === 0 ? 0 : arr.reduce((a, b) => a + b, 0) / arr.length;
}

function createEmptyMetrics(): ScenarioMetrics {
  return {
    posTotal: 0,
    posCaught: 0,
    posAnyHit: 0,
    iouAllSum: 0,
    iouCaughtSum: 0,
    startAbsErrs: [],
    startSignedErrs: [],
    endAbsErrs: [],
    overSkipSecs: [],
    underSkipSecs: [],
    cleanTotal: 0,
    cleanFp: 0,
    cleanFpSecs: 0,
    latenciesMs: [],
    details: [],
  };
}

function recordRowResult(
  m: ScenarioMetrics,
  row: DatasetRow,
  preds: AdSegment[],
  ms: number,
  tag: string,
): void {
  m.latenciesMs.push(ms);
  const isPos = row.sponsor_ranges.length > 0;

  if (isPos) {
    m.posTotal++;
    let bestIou = 0;
    let bestGt = row.sponsor_ranges[0];
    let bestPred: AdSegment | null = null;
    for (const gt of row.sponsor_ranges) {
      for (const p of preds) {
        const iou = intervalIoU([p.start, p.end], gt);
        if (iou > bestIou) {
          bestIou = iou;
          bestGt = gt;
          bestPred = p;
        }
      }
    }

    // Compute total over-skip (predicted seconds outside any GT range) and under-skip on primary GT
    let totalPredSec = 0;
    let totalInterSec = 0;
    for (const p of preds) {
      totalPredSec += Math.max(0, p.end - p.start);
      for (const gt of row.sponsor_ranges) {
        totalInterSec += Math.max(0, Math.min(p.end, gt[1]) - Math.max(p.start, gt[0]));
      }
    }
    const overSkip = Math.max(0, totalPredSec - totalInterSec);
    const gtDur = Math.max(0, bestGt[1] - bestGt[0]);
    const bestInter = bestPred
      ? Math.max(0, Math.min(bestPred.end, bestGt[1]) - Math.max(bestPred.start, bestGt[0]))
      : 0;
    const underSkip = Math.max(0, gtDur - bestInter);

    m.iouAllSum += bestIou;
    if (bestIou >= 0.15) m.posAnyHit++;
    if (bestIou >= 0.35 && bestPred) {
      m.posCaught++;
      m.iouCaughtSum += bestIou;
      m.startAbsErrs.push(Math.abs(bestPred.start - bestGt[0]));
      m.startSignedErrs.push(bestPred.start - bestGt[0]);
      m.endAbsErrs.push(Math.abs(bestPred.end - bestGt[1]));
      m.overSkipSecs.push(overSkip);
      m.underSkipSecs.push(underSkip);
    }

    const gtStr = row.sponsor_ranges.map((g) => `[${g[0]}-${g[1]}]`).join(',');
    const predStr =
      preds.map((p) => `[${p.start}-${p.end} ${Math.round(p.confidence * 100)}% ${p.source}]`).join(', ') ||
      'NONE';
    m.details.push(
      `  [${tag} POS IoU=${bestIou.toFixed(2)} over=${overSkip.toFixed(1)}s ${ms}ms] ${row.id} GT=${gtStr} PRED=${predStr} | ${row.title.slice(0, 24)}`,
    );
  } else {
    m.cleanTotal++;
    if (preds.length > 0) {
      m.cleanFp++;
      const fpSec = preds.reduce((acc, p) => acc + Math.max(0, p.end - p.start), 0);
      m.cleanFpSecs += fpSec;
      const predStr = preds
        .map((p) => `[${p.start}-${p.end} ${Math.round(p.confidence * 100)}% ${p.source}]`)
        .join(', ');
      m.details.push(
        `  [${tag} CLEAN-FP ${fpSec.toFixed(1)}s ${ms}ms] ${row.id} PRED=${predStr} | ${row.title.slice(0, 24)}`,
      );
    } else {
      m.details.push(`  [${tag} CLEAN-OK ${ms}ms] ${row.id} | ${row.title.slice(0, 24)}`);
    }
  }
}

function summarize(name: string, m: ScenarioMetrics): string {
  const recall = (m.posCaught / Math.max(1, m.posTotal)) * 100;
  const anyRecall = (m.posAnyHit / Math.max(1, m.posTotal)) * 100;
  const cleanRate = ((m.cleanTotal - m.cleanFp) / Math.max(1, m.cleanTotal)) * 100;
  return [
    `### ${name}`,
    `- **Sponsor Recall (IoU >= 0.35)**: ${m.posCaught}/${m.posTotal} (${recall.toFixed(1)}%) | Any-overlap (>=0.15): ${m.posAnyHit}/${m.posTotal} (${anyRecall.toFixed(1)}%)`,
    `- **Mean IoU**: ${(m.iouAllSum / Math.max(1, m.posTotal)).toFixed(3)} (all) | **${(m.iouCaughtSum / Math.max(1, m.posCaught)).toFixed(3)}** (caught)`,
    `- **Boundary Error (Caught)**: Median Start Err = **${median(m.startAbsErrs).toFixed(1)}s** (signed median ${median(m.startSignedErrs) >= 0 ? '+' : ''}${median(m.startSignedErrs).toFixed(1)}s), Median End Err = **${median(m.endAbsErrs).toFixed(1)}s**`,
    `- **User-Experience Cut Precision (Caught)**: Mean Over-skip (误切正片) = **${mean(m.overSkipSecs).toFixed(1)}s**, Mean Under-skip (漏切广告) = **${mean(m.underSkipSecs).toFixed(1)}s**`,
    `- **Clean Video Zero-FP Rate**: ${m.cleanTotal - m.cleanFp}/${m.cleanTotal} (${cleanRate.toFixed(1)}%) | Total FP secs: ${m.cleanFpSecs.toFixed(1)}s`,
    `- **Latency**: Mean ${Math.round(mean(m.latenciesMs))}ms | Median ${Math.round(median(m.latenciesMs))}ms`,
  ].join('\n');
}

async function main() {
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

  const baseEngine = createLocalOnnxAdapter();
  await baseEngine.initFromBuffers({ manifest, modelBytes, vocabText, tokenizerJsonText });
  console.log(`[E2E Eval] Loaded ${manifest.name} (${manifest.onnxFile}, multimodalDanmaku=${Boolean(manifest.multimodalDanmaku)})`);

  const dmMap = new Map<string, DanmakuItem[]>();
  if (existsSync(DANMAKU_PATH)) {
    for (const line of readFileSync(DANMAKU_PATH, 'utf-8').split('\n')) {
      if (!line.trim()) continue;
      const obj = JSON.parse(line) as { id: string; danmaku: Array<[number, string]> };
      dmMap.set(
        obj.id,
        obj.danmaku.map(([time, text]) => ({ time, text })),
      );
    }
  }

  const valIds = new Set<string>(JSON.parse(readFileSync(VAL_IDS_PATH, 'utf-8')) as string[]);
  const allRows: DatasetRow[] = readFileSync(DATA_PATH, 'utf-8')
    .split('\n')
    .filter((l) => l.trim().length > 0)
    .map((l) => JSON.parse(l) as DatasetRow);
  const rows = allRows.filter((r) => valIds.has(r.id));

  const creatorsMap: Record<string, { mid: number; name: string; tname: string }> = existsSync(
    CREATORS_PATH,
  )
    ? (JSON.parse(readFileSync(CREATORS_PATH, 'utf-8')) as Record<
        string,
        { mid: number; name: string; tname: string }
      >)
    : {};
  const trainCreatorMids = new Set<number>();
  for (const r of allRows) {
    if (!valIds.has(r.id) && creatorsMap[r.id]?.mid) {
      trainCreatorMids.add(creatorsMap[r.id].mid);
    }
  }

  const fullMetrics = createEmptyMetrics();
  const coldMetrics = createEmptyMetrics();
  const creatorSplit: Record<string, ScenarioMetrics> = {
    'Unseen Creator (Zero-Shot Blind)': createEmptyMetrics(),
    'Seen Creator (Same UP, Unseen Video)': createEmptyMetrics(),
  };
  const buckets: Record<string, ScenarioMetrics> = {
    'Short (<5 min)': createEmptyMetrics(),
    'Medium (5-15 min)': createEmptyMetrics(),
    'Long (>15 min)': createEmptyMetrics(),
  };

  for (let idx = 0; idx < rows.length; idx++) {
    const row = rows[idx];
    const dm = dmMap.get(row.id) ?? [];

    // Run ONNX once per video (pure-subtitle model produces identical ONNX segments in both scenarios)
    // and wrap it so analyzeVideoOnDevice runs the EXACT production fusion logic for both scenarios!
    const t0 = performance.now();
    const cachedOnnxSegs = await baseEngine.detect(row.cues, row.duration);
    const onnxMs = Math.round(performance.now() - t0);

    const cachedEngine: LocalOnnxEngine = {
      getStatus: () => baseEngine.getStatus(),
      init: async () => true,
      initFromBuffers: async () => true,
      scoreCues: async () => new Float32Array(row.cues.length),
      detect: async () => cachedOnnxSegs.map((s) => ({ ...s })),
    };

    const videoCtx = {
      bvid: row.id,
      aid: idx + 1,
      cid: idx + 1,
      title: row.title,
      duration: row.duration,
      page: 1,
    };

    // Scenario A: Full Extension (Subtitles + Danmaku + ONNX + Late Fusion)
    const tFull = performance.now();
    const resFull = await analyzeVideoOnDevice(
      {
        video: videoCtx,
        subtitles: row.cues,
        danmaku: dm,
        comments: [],
        config: { ...DEFAULT_CONFIG, enableChromeAI: false },
      },
      cachedEngine,
    );
    const fullMs = onnxMs + Math.round(performance.now() - tFull);
    recordRowResult(fullMetrics, row, resFull.segments, fullMs, 'FULL');

    const bKey =
      row.duration < 300
        ? 'Short (<5 min)'
        : row.duration <= 900
          ? 'Medium (5-15 min)'
          : 'Long (>15 min)';
    recordRowResult(buckets[bKey], row, resFull.segments, fullMs, bKey);

    const mid = creatorsMap[row.id]?.mid;
    const cKey =
      mid && trainCreatorMids.has(mid)
        ? 'Seen Creator (Same UP, Unseen Video)'
        : 'Unseen Creator (Zero-Shot Blind)';
    recordRowResult(creatorSplit[cKey], row, resFull.segments, fullMs, cKey.startsWith('Unseen') ? 'UNSEEN-UP' : 'SEEN-UP');

    // Scenario B: Cold-Start Brand-New Video (Subtitles Only, 0 Danmaku, 0 Comments)
    const tCold = performance.now();
    const resCold = await analyzeVideoOnDevice(
      {
        video: videoCtx,
        subtitles: row.cues,
        danmaku: [],
        comments: [],
        config: { ...DEFAULT_CONFIG, enableChromeAI: false },
      },
      cachedEngine,
    );
    const coldMs = onnxMs + Math.round(performance.now() - tCold);
    recordRowResult(coldMetrics, row, resCold.segments, coldMs, 'COLD');

    console.log(fullMetrics.details[fullMetrics.details.length - 1]);
  }

  const report = [
    '# BiliSkip AI 端到端全管线基准评测报告（51 条留出真实 B 站视频）',
    '',
    `- **被测模型**：\`${manifest.name}\` (\`${manifest.onnxFile}\`, \`enter=${manifest.enterThreshold} / stay=${manifest.stayThreshold}\`)`,
    `- **被测管线**：生产环境完整 \`analyzeVideoOnDevice\`（\`mmBERT\` + 自适应边界重居中 + 零关键词弹幕时间回声 + 字幕启发式 + 晚融合，置信阈值 \`${Math.round(DEFAULT_CONFIG.minConfidence * 100)}%\`）`,
    `- **评测集**：${rows.length} 条严格视频级隔离留出集（30 条 BSB 恰饭视频 + 21 条 BSB 无标视频）`,
    '',
    summarize('场景 A：完整管线（真实字幕 + 真实弹幕 + 晚融合）', fullMetrics),
    '',
    summarize('场景 B：冷启动新视频（仅字幕，0 弹幕 0 评论）', coldMetrics),
    '',
    '## 跨 UP 主泛化拆解（场景 A：全新未见过 UP 主 vs 同 UP 未见过视频）',
    '',
    ...Object.entries(creatorSplit).map(([k, v]) => summarize(k, v)),
    '',
    '## 按视频时长分桶表现（场景 A：完整管线）',
    '',
    ...Object.entries(buckets).map(([k, v]) => summarize(k, v)),
    '',
    '## 逐条明细（场景 A）',
    '```text',
    ...fullMetrics.details,
    '```',
  ].join('\n');

  console.log('\n' + report);

  const outPath = process.argv[2];
  if (outPath) {
    writeFileSync(outPath, report + '\n', 'utf-8');
    console.log(`\n[E2E Eval] Report written -> ${outPath}`);
  }
}

void main();
