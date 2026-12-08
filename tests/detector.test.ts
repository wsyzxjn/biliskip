import assert from 'node:assert/strict';
import test from 'node:test';
import { parseAiSegmentsJson } from '../src/ai/chrome-ai.ts';
import { analyzeVideoOnDevice } from '../src/ai/engine.ts';
import {
  detectSubtitleSegments,
  extractCommentAnchors,
  extractDanmakuAirdrops,
  fuseLocalSignals,
} from '../src/ai/heuristics.ts';
import { DEFAULT_CONFIG, type CommentItem, type DanmakuItem, type SubtitleCue } from '../src/types/index.ts';

test('detects mid-roll sponsor segment accurately from Chinese subtitles', () => {
  const cues: SubtitleCue[] = [
    { from: 5, to: 15, content: '大家好欢迎来到本期科技评测视频' },
    { from: 16, to: 35, content: '今天我们来深度拆解一下这颗芯片的底层架构和功耗曲线' },
    { from: 36, to: 65, content: '在实测中我们可以看到多核跑分相比上一代提升了百分之二十' },
    { from: 66, to: 115, content: '接下来看看散热模组的表现以及高负载下的降频情况' },
    // Sponsor starts around 120s
    { from: 120, to: 128, content: '说到这里，非常感谢本期视频由蓝鲸云服务器大力支持' },
    { from: 129, to: 142, content: '我最近一直在用他们家的轻量应用服务器，部署非常方便' },
    { from: 143, to: 156, content: '现在正好赶上年中大促，原价五百多一年现在只要九十九到手' },
    { from: 157, to: 170, content: '有需要的小伙伴可以点击下方评论区置顶蓝链领券，享受粉丝专属优惠' },
    { from: 171, to: 180, content: '输入兑换码还可额外立减，千万别错过' },
    // Return to content at 184s
    { from: 184, to: 192, content: '好了回归正题，我们继续看游戏帧率实测部分' },
    { from: 193, to: 230, content: '在原神须弥城跑图半小时后机身最高温度为四十二度' },
    { from: 231, to: 290, content: '总结一下这台设备的优缺点，适合经常剪辑视频的创作者' },
  ];

  const segments = detectSubtitleSegments(cues, 300);
  assert.equal(segments.length, 1);
  assert.ok(segments[0].start >= 115 && segments[0].start <= 125, `unexpected start ${segments[0].start}`);
  assert.ok(segments[0].end >= 175 && segments[0].end <= 185, `unexpected end ${segments[0].end}`);
  assert.ok(segments[0].confidence >= 0.7, `unexpected confidence ${segments[0].confidence}`);
});

test('avoids false positives on normal video with isolated product mention', () => {
  const cues: SubtitleCue[] = [
    { from: 0, to: 30, content: '今天分享我这一年做全栈开发的踩坑经验' },
    { from: 31, to: 60, content: '前端构建工具从 webpack 迁移过来节省了很多时间' },
    { from: 61, to: 75, content: '我上周在官方旗舰店买了一把普通键盘用来写代码' },
    { from: 76, to: 140, content: '数据库索引设计最重要的是避免回表查询和慢日志堆积' },
    { from: 141, to: 220, content: '以上就是本期的全部内容，下期我们继续聊架构演进' },
  ];

  const segments = detectSubtitleSegments(cues, 240);
  assert.equal(segments.length, 0);
});

test('fuses subtitle, danmaku spike, and comment airdrop landing point', () => {
  const cues: SubtitleCue[] = [
    { from: 0, to: 100, content: '正片内容讲解中' },
    { from: 120, to: 135, content: '感谢金主爸爸对本期视频的赞助支持' },
    { from: 136, to: 165, content: '点击下方蓝链即可领取粉丝专属优惠券' },
    { from: 185, to: 260, content: '好了言归正传我们接着聊历史背景' },
  ];

  const danmaku: DanmakuItem[] = [
    { time: 10, text: '前排' },
    { time: 20, text: '来了来了' },
    { time: 121, text: '防不胜防' },
    { time: 122, text: '丝滑恰饭' },
    { time: 123, text: '指挥部在哪里' },
    { time: 124, text: '右滑跳过' },
    { time: 124.5, text: '熟悉的味道 恰饭了' },
    { time: 130, text: '跳过跳过' },
    { time: 200, text: '正片回来' },
    { time: 210, text: '讲得好' },
    { time: 220, text: '学到了' },
    { time: 230, text: '三连支持' },
    { time: 235, text: '不错' },
    { time: 240, text: '哈哈哈哈' },
    { time: 250, text: '完结撒花' },
  ];

  const comments: CommentItem[] = [
    { rpid: '1', like: 128, content: '空降坐标 03:02 感谢指路' },
  ];

  const fused = fuseLocalSignals({
    subtitles: cues,
    danmaku,
    comments,
    duration: 300,
    enableDanmaku: true,
    enableComments: true,
  });

  assert.equal(fused.length, 1);
  assert.equal(fused[0].end, 182); // Snapped to 03:02 = 182s!
  assert.ok(fused[0].confidence >= 0.9);
  assert.match(fused[0].reason, /弹幕/);
  assert.match(fused[0].reason, /空降/);
});

test('extractCommentAnchors parses explicit ranges and Chinese minute-second format', () => {
  const comments: CommentItem[] = [
    { rpid: '1', like: 55, content: '恰饭区间 02:10-03:25 省流' },
    { rpid: '2', like: 12, content: '空降 4分15秒 广告结束' },
    { rpid: '3', like: 99, content: '今天讲得太棒了 01:20 那里笑死我了' },
  ];

  const anchors = extractCommentAnchors(comments, 400);
  assert.equal(anchors.length, 2);
  assert.equal(anchors[0].start, 130);
  assert.equal(anchors[0].end, 205);
  assert.equal(anchors[1].start, undefined);
  assert.equal(anchors[1].end, 255);
});

test('parseAiSegmentsJson handles fenced JSON output safely', () => {
  const raw = '```json\n[{"start": 95, "end": 160, "confidence": 0.91, "reason": "耳机推广"}]\n```';
  const segs = parseAiSegmentsJson(raw, 300);
  assert.equal(segs.length, 1);
  assert.equal(segs[0].start, 95);
  assert.equal(segs[0].end, 160);
  assert.equal(segs[0].source, 'chrome-ai');
});

test('analyzeVideoOnDevice returns complete telemetry and filtered segments', async () => {
  const result = await analyzeVideoOnDevice({
    video: {
      bvid: 'BV1test123456',
      aid: 123,
      cid: 456,
      title: '测试视频',
      duration: 300,
      page: 1,
    },
    subtitles: [],
    danmaku: [],
    comments: [{ rpid: '1', like: 40, content: '恰饭跳过 01:30-02:30 感谢指路' }],
    config: DEFAULT_CONFIG,
  });

  assert.equal(result.segments.length, 1);
  assert.equal(result.segments[0].start, 90);
  assert.equal(result.segments[0].end, 150);
  assert.ok(result.stats.elapsedMs >= 1);
});

test('extractDanmakuAirdrops handles full-width colons, synonyms, landing confirmations, and rejects intro highlight jumps', () => {
  const danmaku: DanmakuItem[] = [
    // Intro viewers jumping TO the ad at 05:41 -> should NOT be flagged as an ad at 00:05!
    { time: 5, text: '空降05:41' },
    { time: 6, text: '空降05:41' },
    { time: 7, text: '空降05:41' },
    { time: 8, text: '空降05:41' },
    // Early spoiler
    { time: 332.8, text: '空降07:00' },
    // Real ad burst at 05:41 -> 07:01
    { time: 341.7, text: '广告时间到' },
    { time: 341.7, text: '空投:7:01' },
    { time: 341.9, text: '空投07:01' },
    { time: 342.3, text: '空降7:00' },
    { time: 342.6, text: '跳伞07：01' },
    { time: 343.3, text: '7:01' },
    { time: 344.7, text: '跳伞07:01' },
    { time: 345.2, text: '空降7:01' },
    { time: 347.7, text: '跳楼07：01' },
    // Landing confirmations around 07:01 (421s)
    { time: 419.2, text: '感谢指挥官！' },
    { time: 421.1, text: '感谢空降' },
    { time: 422.3, text: '谢谢你，右按十五郎' },
  ];

  const airdrops = extractDanmakuAirdrops(danmaku, 1558);
  assert.equal(airdrops.length, 1);
  assert.ok(airdrops[0].start >= 340 && airdrops[0].start <= 342.5, `unexpected start ${airdrops[0].start}`);
  assert.ok(airdrops[0].end >= 420 && airdrops[0].end <= 421, `unexpected end ${airdrops[0].end}`);
  assert.ok(airdrops[0].confidence >= 0.95);
});

test('fuseLocalSignals extends partial subtitle segment using danmaku airdrop landing point', () => {
  const cues: SubtitleCue[] = [
    { from: 0, to: 330, content: '正片历史故事讲解' },
    { from: 341, to: 350, content: '感谢金主爸爸拼多多百亿补贴大力支持' },
    { from: 351, to: 365, content: '点击下方评论区置顶蓝链即可领券立减' },
    // Product story with no CTA keywords from 366..420
    { from: 366, to: 420, content: '前两天我买了一箱苹果味道还不错挺甜的' },
    { from: 422, to: 500, content: '接着说温伯格接下来的故事' },
  ];
  const danmaku: DanmakuItem[] = [
    { time: 341.7, text: '空降07:01' },
    { time: 342.5, text: '跳伞7：01' },
    { time: 343.1, text: '空投07:01' },
    { time: 344.0, text: '7:01' },
    { time: 421.0, text: '感谢空降' },
  ];

  const fused = fuseLocalSignals({
    subtitles: cues,
    danmaku,
    comments: [],
    duration: 1558,
    enableDanmaku: true,
    enableComments: true,
  });

  assert.equal(fused.length, 1);
  assert.ok(fused[0].start >= 340 && fused[0].start <= 342);
  assert.equal(fused[0].end, 421);
});

test('extractDanmakuAirdrops detects colon-free disguised timestamps via arrival echo invariant', () => {
  // Real-world pattern from BV1iTj66mEKp: viewers disguise "18:24" as "1824" with military slang,
  // then echo "1824" upon landing around 1104s. Zero slang keywords required!
  const danmaku: DanmakuItem[] = [
    { time: 1030.2, text: '预计1824后接敌' },
    { time: 1032.1, text: '攀登新高峰1824' },
    { time: 1106.7, text: '感谢1824君' },
    { time: 1108.3, text: '感谢1824君' },
    { time: 1111.9, text: '1824收到' },
    { time: 1114.0, text: '已占领1824高地' },
    // Unrelated historical years should NEVER false-trigger without arrival echoes
    { time: 400.0, text: '1942年瓜岛战役太惨烈了' },
    { time: 405.0, text: '1942年美军反攻' },
  ];

  const segs = extractDanmakuAirdrops(danmaku, 1809);
  assert.equal(segs.length, 1);
  assert.ok(segs[0].start >= 1029 && segs[0].start <= 1032, `start=${segs[0].start}`);
  assert.ok(segs[0].end >= 1103 && segs[0].end <= 1106, `end=${segs[0].end}`);
  assert.ok(segs[0].confidence >= 0.85, `conf=${segs[0].confidence}`);
});
