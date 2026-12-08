import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import test from 'node:test';
import { analyzeVideoOnDevice } from '../src/ai/engine.ts';
import { extractCueFeatures, FEATURE_DIM, fnv1a32 } from '../src/ai/features.ts';
import { enrichCuesWithDanmaku } from '../src/ai/multimodal.ts';
import {
  createLocalOnnxAdapter,
  poolTokenLogitsToCueProbs,
  type OnnxModelManifest,
} from '../src/ai/onnx-adapter.ts';
import { HfJsonTokenizer, WordPieceTokenizer } from '../src/ai/tokenizer.ts';
import { DEFAULT_CONFIG, type SubtitleCue } from '../src/types/index.ts';

const MODELS_DIR = resolve(import.meta.dirname, '../models');

test('fnv1a32 and extractCueFeatures produce deterministic normalized tensors', () => {
  assert.equal(fnv1a32(''), 0x811c9dc5);
  assert.equal(fnv1a32('2:恰饭'), fnv1a32('2:恰饭'));

  const cues: SubtitleCue[] = [
    { from: 0, to: 8, content: '欢迎来到本期技术分享' },
    { from: 9, to: 18, content: '点击下方蓝链领券立减五十元' },
  ];
  const feats = extractCueFeatures(cues, 100);
  assert.equal(feats.length, 2 * FEATURE_DIM);
  // Check structural flags on cue 1 (price + discount + platform + CTA)
  const sOffset = FEATURE_DIM + 1024;
  assert.equal(feats[sOffset + 3], 1); // price
  assert.equal(feats[sOffset + 4], 1); // discount
  assert.equal(feats[sOffset + 5], 1); // platform
  assert.equal(feats[sOffset + 6], 1); // CTA
});

test('WordPieceTokenizer encodes Chinese characters and subwords properly', () => {
  const vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '恰', '饭', 'bili', '##skip'].join('\n');
  const tok = new WordPieceTokenizer(vocab);
  const res = tok.encodeBatch(['恰饭 BiliSkip'], 8);
  assert.deepEqual(Array.from(res.inputIds), [2n, 4n, 5n, 6n, 7n, 3n, 0n, 0n]);
  assert.deepEqual(Array.from(res.attentionMask), [1n, 1n, 1n, 1n, 1n, 1n, 0n, 0n]);
});

test('ONNX Runtime Web loads bundled model and detects unseen sponsor block with zero danmaku/comments', async () => {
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
  const ok = await engine.initFromBuffers({ manifest, modelBytes, vocabText, tokenizerJsonText });
  assert.equal(ok, true);
  assert.equal(engine.getStatus().available, true);
  assert.equal(engine.getStatus().modelName, manifest.name);

  // Unseen video transcript with brand-new product & mid-ad narrative, 0 danmaku, 0 comments!
  const unseenCues: SubtitleCue[] = [
    { from: 2, to: 14, content: '各位同学大家好今天我们来拆解古代罗马引水渠的工程奇迹' },
    { from: 15, to: 32, content: '当时没有现代水泥工匠们如何把火山灰混合石灰做成防水砂浆' },
    { from: 33, to: 52, content: '整条水渠跨越山谷长达八十公里坡度误差控制在千分之一以内' },
    { from: 53, to: 74, content: '这也解释了为什么两千年后的今天部分石拱桥依然屹立不倒' },
    // Unseen sponsor block (80s - 142s)
    { from: 80, to: 90, content: '聊到持久耐用就不得不提今天赞助我们的晨曦咖啡机了' },
    { from: 91, to: 103, content: '前阵子我每天写稿犯困自己上手用了两周早上三分钟就能出一杯浓缩' },
    { from: 104, to: 116, content: '油脂特别绵密摆在桌面也不占空间清洗起来比手冲省事太多' },
    { from: 117, to: 129, content: '而且这次品牌方给了我粉丝专属福利原价八百九十九今天领券只要五百出头' },
    { from: 130, to: 142, content: '想提升效率的朋友直接点下方评论区置顶蓝链下单还送两袋咖啡豆' },
    // Return to normal content
    { from: 145, to: 162, content: '好了回归正题我们接着看罗马帝国后期水渠的维护制度' },
    { from: 163, to: 185, content: '元老院专门设立了水务总管一职负责巡查盗水行为和修缮管道' },
    { from: 186, to: 215, content: '这期硬核历史就聊到这里我们下期继续探索古代建筑黑科技' },
  ];

  const probs = await engine.scoreCues(unseenCues, 220);
  assert.equal(probs.length, unseenCues.length);
  // Normal cues should score low, unseen sponsor body/promo cues should score high, post-ad returns low
  assert.ok(probs[1] < 0.25, `expected normal cue prob < 0.25, got ${probs[1]}`);
  assert.ok(probs[5] > 0.5 || probs[4] > 0.5, `expected sponsor intro/body prob > 0.5, got ${probs[4]}/${probs[5]}`);
  assert.ok(probs[7] > 0.65, `expected sponsor promo prob > 0.65, got ${probs[7]}`);
  assert.ok(probs[10] < 0.3, `expected post-ad normal cue prob < 0.3, got ${probs[10]}`);

  const result = await analyzeVideoOnDevice(
    {
      video: {
        bvid: 'BV1newvideo00',
        aid: 1,
        cid: 2,
        title: '罗马引水渠工程解析',
        duration: 220,
        page: 1,
      },
      subtitles: unseenCues,
      danmaku: [],
      comments: [],
      config: { ...DEFAULT_CONFIG, enableChromeAI: false },
    },
    engine,
  );

  assert.equal(result.stats.onnxModelLoaded, true);
  assert.equal(result.stats.onnxModelName, manifest.name);
  assert.equal(result.segments.length, 1);
  assert.ok(result.segments[0].start >= 70 && result.segments[0].start <= 92, `start=${result.segments[0].start}`);
  assert.ok(result.segments[0].end >= 135 && result.segments[0].end <= 165, `end=${result.segments[0].end}`);

  // Clean video with zero ads (realistic Bilibili subtitle pacing) -> 0 false positives
  const cleanCues: SubtitleCue[] = [
    { from: 0, to: 3, content: '今天带大家复习操作系统里的进程调度机制' },
    { from: 4, to: 8, content: '以及虚拟内存里的多级页表设计思路' },
    { from: 9, to: 13, content: '多级页表可以显著减少连续内存占用' },
    { from: 14, to: 18, content: '但会增加一次额外的地址翻译访存开销' },
    { from: 19, to: 23, content: '因此现代处理器都会在芯片内部集成快表缓存' },
    { from: 24, to: 28, content: '用来加速虚拟地址到物理地址的映射查询' },
    { from: 29, to: 34, content: '下一节我们会结合源码分析 Linux 内核调度器' },
    { from: 35, to: 40, content: '看看红黑树是如何维护进程虚拟运行时间的' },
  ];
  const cleanSegs = await engine.detect(cleanCues, 60);
  assert.equal(cleanSegs.length, 0, `expected 0 false positives, got ${JSON.stringify(cleanSegs)}`);
});

test('HfJsonTokenizer handles Unigram SentencePiece, BPE, and 8K long-video cue spans', () => {
  // 1. Unigram SentencePiece (like mmBERT-small / Gemma2)
  const unigramJson = JSON.stringify({
    added_tokens: [
      { id: 0, content: '<pad>', special: true },
      { id: 1, content: '<eos>', special: true },
      { id: 2, content: '<bos>', special: true },
      { id: 3, content: '<unk>', special: true },
    ],
    model: {
      type: 'Unigram',
      unk_id: 3,
      vocab: [
        ['<pad>', 0],
        ['<eos>', 0],
        ['<bos>', 0],
        ['<unk>', 0],
        ['▁', -2.0],
        ['▁恰饭', -1.0],
        ['恰', -4.0],
        ['饭', -4.0],
        ['时间', -1.5],
        ['▁正片', -1.0],
      ],
    },
  });
  const uniTok = new HfJsonTokenizer(unigramJson);
  const encodedLong = uniTok.encodeLongVideoCues(
    [{ content: '恰饭时间' }, { content: '正片' }],
    32,
  );
  // Expect: [<bos>(2), ▁恰饭(5), 时间(8), <eos>(1), ▁正片(9), <eos>(1)]
  assert.deepEqual(Array.from(encodedLong.inputIds), [2n, 5n, 8n, 1n, 9n, 1n]);
  assert.equal(encodedLong.cueSpans.length, 2);
  assert.deepEqual(encodedLong.cueSpans[0], { cueIndex: 0, startTok: 1, endTok: 3 });
  assert.deepEqual(encodedLong.cueSpans[1], { cueIndex: 1, startTok: 4, endTok: 5 });

  // Verify token logit pooling back to cue probabilities
  const fakeLogits = new Float32Array([
    0, 0,       // tok 0 (<bos>)
    -2.5, 2.5,  // tok 1 (cue 0 -> high sponsor)
    -2.5, 2.5,  // tok 2 (cue 0 -> high sponsor)
    0, 0,       // tok 3 (<eos>)
    3.0, -3.0,  // tok 4 (cue 1 -> normal)
    0, 0,       // tok 5 (<eos>)
  ]);
  const pooled = poolTokenLogitsToCueProbs(fakeLogits, encodedLong.cueSpans, 2);
  assert.ok(pooled[0] > 0.95);
  assert.ok(pooled[1] < 0.05);

  // 2. BPE (like Chinese-ModernBERT / Qwen2 tokenizer)
  const bpeJson = JSON.stringify({
    added_tokens: [
      { id: 0, content: '[PAD]', special: true },
      { id: 1, content: '[CLS]', special: true },
      { id: 2, content: '[SEP]', special: true },
      { id: 3, content: '[UNK]', special: true },
    ],
    model: {
      type: 'BPE',
      vocab: { '[PAD]': 0, '[CLS]': 1, '[SEP]': 2, '[UNK]': 3, '蓝': 4, '链': 5, '蓝链': 6 },
      merges: ['蓝 链'],
    },
  });
  const bpeTok = new HfJsonTokenizer(bpeJson);
  assert.deepEqual(bpeTok.encodeText('蓝链'), [6]);
});

test('enrichCuesWithDanmaku surfaces localized bursty reactions without hardcoded keywords', () => {
  const cues: SubtitleCue[] = [
    { from: 10, to: 14, content: '历史背景介绍' },
    { from: 1030, to: 1034, content: '战场上突如其来的季风雨' },
    { from: 1106, to: 1110, content: '回到太平洋海战' },
  ];

  // Spread generic spam across the entire 1800s video + localized reactions around 1030s & 1106s.
  const danmaku = [
    ...Array.from({ length: 18 }, (_, i) => ({ time: i * 95 + 5, text: '哈哈哈真的太离谱了' })),
    { time: 1031, text: '冰岛人给了你多少' },
    { time: 1032, text: '冰岛人给了你多少？' },
    { time: 1033, text: '冰岛人给你多少了' },
    { time: 1106.5, text: '感谢1824君' },
    { time: 1107.2, text: '感谢1824君' },
    { time: 1108.0, text: '感谢1824君' },
  ];

  const enriched = enrichCuesWithDanmaku(cues, danmaku, 1800);
  assert.equal(enriched.length, 3);
  assert.ok(enriched[1].content.includes('[弹幕:冰岛人给'), `got: ${enriched[1].content}`);
  assert.ok(enriched[2].content.includes('[弹幕:感谢1824君]'), `got: ${enriched[2].content}`);
});
