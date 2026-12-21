import assert from 'node:assert/strict';
import test from 'node:test';
import { mergeSegments } from '../src/ai/fast-pass.ts';
import {
  detectTagIslandSegments,
  extractOffTitleTagClusters,
} from '../src/ai/tag-island.ts';
import type { DanmakuItem, SubtitleCue, VideoContext } from '../src/types/index.ts';

test('extractOffTitleTagClusters groups shared off-title stems and ignores title/desc topics', () => {
  const clusters = extractOffTitleTagClusters(
    '近代侦探小说是如何诞生的？',
    '本期聊一聊经典推理文学史',
    [
      { name: '星尘物语全球公测', type: 'topic' },
      { name: '星尘物语公测', type: 'old_channel' },
      { name: '星尘物语', type: 'old_channel' },
      { name: '侦探小说', type: 'old_channel' },
      { name: '历史', type: 'old_channel' },
      { name: '知识', type: 'old_channel' },
      { name: '维多利亚时代', type: 'old_channel' },
    ],
  );

  assert.equal(clusters.length, 1);
  assert.equal(clusters[0].stem, '星尘物语');
  assert.equal(clusters[0].hasTopicTag, true);
  assert.equal(clusters[0].hasCampaignSuffix, true);
  assert.equal(clusters[0].tags.length, 3);
});

test('detectTagIslandSegments detects CTA-free game integration with danmaku + ONNX resonance', () => {
  const video: VideoContext = {
    bvid: 'BV1synthetic01',
    aid: 1001,
    cid: 2001,
    title: '古代航海图背后的秘密',
    desc: '本篇讲述大航海时代的地图学历史',
    duration: 1800,
    page: 1,
    tags: [
      { name: '苍穹之海全球公测', type: 'topic' },
      { name: '苍穹之海公测', type: 'old_channel' },
      { name: '苍穹之海', type: 'old_channel' },
      { name: '历史', type: 'old_channel' },
      { name: '大航海', type: 'old_channel' },
    ],
  };

  const subtitles: SubtitleCue[] = [
    { from: 10, to: 40, content: '十六世纪的航海家如何依靠星盘确定纬度' },
    { from: 300, to: 340, content: '葡萄牙王室将海图列为国家机密' },
    // Mid-roll soft integration (900s - 1015s) using Chinese "之" elision too
    { from: 900, to: 912, content: '说到远洋探险，在苍穹之海的世界里玩家也能化身船长' },
    { from: 913, to: 930, content: '故事发生在名为苍穹海的群岛之上' },
    { from: 931, to: 960, content: '你需要招募水手、勘测航线、在暴风雨中做出抉择' },
    { from: 961, to: 990, content: '在苍穹海航行不仅考验航海术更考验随机应变' },
    { from: 991, to: 1010, content: '那么在苍穹之海这款开放世界航海RPG之中' },
    { from: 1011, to: 1020, content: '你也能亲自开启属于自己的探索之旅' },
    { from: 1021, to: 1030, content: '总之当时的海图绘制技术彻底改变了世界格局' },
    // Tail soft integration (1650s - 1690s) with weak ONNX resonance
    { from: 1650, to: 1660, content: '而苍穹之海正是把这种探索精神交到了玩家手里' },
    { from: 1661, to: 1670, content: '公测时游戏内还有全新航海联动活动' },
    { from: 1671, to: 1682, content: '进入苍穹之海解锁全新体验吧' },
    { from: 1685, to: 1710, content: '1588年无敌舰队覆灭后海上霸权易主' },
  ];

  const danmaku: DanmakuItem[] = [
    { time: 895, text: '苍穹之海商单来了' },
    { time: 902, text: '这波苍穹之海金主给了多少' },
    { time: 910, text: '苍穹之海是吧' },
    { time: 920, text: '感谢金主催更' },
  ];

  const onnxProbs = new Float32Array(subtitles.length);
  onnxProbs[6] = 0.11;
  onnxProbs[9] = 0.28;
  onnxProbs[10] = 0.35;
  onnxProbs[11] = 0.44;

  const segs = detectTagIslandSegments({
    video,
    subtitles,
    danmaku,
    onnxProbs,
    enableDanmaku: true,
  });

  assert.equal(segs.length, 2);
  assert.equal(segs[0].source, 'tag-island');
  assert.equal(segs[0].action, 'skip');
  assert.ok(segs[0].start >= 899 && segs[0].start <= 901);
  assert.ok(segs[0].end >= 1010 && segs[0].end <= 1021);
  assert.ok(segs[0].confidence >= 0.85);

  assert.equal(segs[1].action, 'skip');
  assert.ok(segs[1].start >= 1649 && segs[1].start <= 1651);
  assert.ok(segs[1].end >= 1681 && segs[1].end <= 1685);
  assert.ok(segs[1].confidence >= 0.85);

  // Even with ZERO danmaku (brand-new upload), ONNX resonance + campaign tag still catches both!
  const zeroDmSegs = detectTagIslandSegments({
    video,
    subtitles,
    danmaku: [],
    onnxProbs,
    enableDanmaku: true,
  });
  assert.equal(zeroDmSegs.length, 2);
});

test('detectTagIslandSegments rejects game reviews where entity is in title', () => {
  const video: VideoContext = {
    bvid: 'BV1review0001',
    aid: 1002,
    cid: 2002,
    title: '《苍穹之海》公测深度评测：值得入坑吗？',
    desc: '开服实机体验报告',
    duration: 900,
    page: 1,
    tags: [
      { name: '苍穹之海全球公测', type: 'topic' },
      { name: '苍穹之海', type: 'old_channel' },
    ],
  };

  const subtitles: SubtitleCue[] = [
    { from: 10, to: 30, content: '今天我们实机评测苍穹之海公测版本' },
    { from: 40, to: 70, content: '在苍穹之海游戏内画面表现还不错' },
    { from: 80, to: 110, content: '但是苍穹之海的战斗手感仍有优化空间' },
    { from: 120, to: 150, content: '总体来说苍穹之海适合喜欢慢节奏的玩家' },
  ];

  const segs = detectTagIslandSegments({ video, subtitles, danmaku: [] });
  assert.equal(segs.length, 0);
});

test('detectTagIslandSegments rejects normal history sub-topic chapter tags without commercial corroboration', () => {
  const video: VideoContext = {
    bvid: 'BV1history001',
    aid: 1003,
    cid: 2003,
    title: '太平洋海战全史解说',
    desc: '二战海军战史合集',
    duration: 2400,
    page: 1,
    tags: [
      { name: '中途岛海战', type: 'old_channel' },
      { name: '中途岛战役', type: 'old_channel' },
      { name: '知识分享官', type: 'topic' },
      { name: '历史', type: 'old_channel' },
    ],
  };

  const subtitles: SubtitleCue[] = [
    { from: 10, to: 30, content: '珍珠港事件之后太平洋战局迅速扩大' },
    { from: 900, to: 920, content: '接下来我们进入中途岛海战的关键节点' },
    { from: 921, to: 945, content: '美军破译密码提前在中途岛设下埋伏' },
    { from: 946, to: 970, content: '中途岛一役彻底扭转了太平洋战场态势' },
    { from: 971, to: 995, content: '日军主力航母在中途岛附近接连沉没' },
    { from: 1500, to: 1530, content: '随后盟军展开了漫长的跳岛战术' },
  ];

  const segs = detectTagIslandSegments({
    video,
    subtitles,
    danmaku: [
      { time: 910, text: '中途岛名场面来了' },
      { time: 930, text: '中途岛太经典了' },
    ],
    onnxProbs: new Float32Array(subtitles.length).fill(0.001),
  });
  assert.equal(segs.length, 0);
});

test('detectTagIslandSegments marks commercial-link-only 2-char brand cluster as hint-only (no auto-skip)', () => {
  const video: VideoContext = {
    bvid: 'BV1brand00001',
    aid: 1004,
    cid: 2004,
    title: '百元成本手搓一台复古随身听',
    desc: '在家 DIY 硬件项目的完整过程',
    duration: 520,
    page: 1,
    tags: [
      { name: '科技猎手', type: 'topic' },
      { name: '复古', type: 'old_channel' },
      { name: '星工P3C', type: 'old_channel' },
      { name: '星工', type: 'old_channel' },
    ],
  };

  const subtitles: SubtitleCue[] = [
    { from: 5, to: 40, content: '今天我们从零设计一块主控板来还原随身听体验' },
    { from: 60, to: 120, content: '焊接完音频解码芯片之后我们来测试音质输出' },
    // Localized sponsor hardware segment (240s - 310s)
    { from: 240, to: 255, content: '外壳部分这次用的是星工P3C多头打印机直接成型' },
    { from: 256, to: 275, content: '星工这台机器换色几乎不浪费耗材精度也很稳' },
    { from: 276, to: 295, content: '用星工P3C一口气打印出三种不同纹理的磁带壳' },
    { from: 320, to: 380, content: '外壳装好后我们来刷入自定义固件并测试按键' },
  ];

  const comments = [
    {
      rpid: '1',
      like: 25,
      content: '你会想用星工P3C做什么样的个性化硬件呢？ https://b23.tv/mall-abc123XYZ',
    },
  ];

  const segs = detectTagIslandSegments({
    video,
    subtitles,
    danmaku: [],
    comments,
    enableDanmaku: true,
    enableComments: true,
  });

  assert.equal(segs.length, 1);
  assert.equal(segs[0].source, 'tag-island');
  assert.equal(segs[0].action, 'mark');
  assert.ok(segs[0].start >= 239 && segs[0].start <= 241);
  assert.ok(segs[0].end >= 295 && segs[0].end <= 305);
  assert.ok(segs[0].confidence >= 0.65 && segs[0].confidence <= 0.74);

  // When corroborated by a strong skip engine (e.g. ONNX), mergeSegments upgrades mark -> skip.
  const upgraded = mergeSegments(segs, [
    {
      id: 'onnx-1',
      start: 245,
      end: 300,
      confidence: 0.88,
      source: 'onnx-local',
      reason: '端侧AI识别',
      category: 'sponsor',
    },
  ]);
  assert.equal(upgraded.length, 1);
  assert.notEqual(upgraded[0].action, 'mark');

  // If the brand is already in the video title (dedicated review), still 0 false positives!
  const reviewSegs = detectTagIslandSegments({
    video: { ...video, title: '星工P3C深度体验：值得买吗？' },
    subtitles,
    danmaku: [],
    comments,
  });
  assert.equal(reviewSegs.length, 0);
});
