import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildLabeledRow,
  evaluateTrainingLabel,
  parseBsbApiSegments,
  parseCollectorInputs,
  parseSponsorTimesCsv,
  serializeDatasetJsonl,
} from '../src/collector/dataset-helper.ts';
import type { DanmakuItem, SubtitleCue } from '../src/types/index.ts';

test('evaluateTrainingLabel identifies danmaku-teacher sponsors, clean videos, and rejects ambiguous negatives', () => {
  const cleanCues: SubtitleCue[] = Array.from({ length: 10 }, (_, i) => ({
    from: i * 20,
    to: i * 20 + 18,
    content: `这是第${i}段普通科普讲解内容`,
  }));

  // 1. Clean video -> kind = clean
  const cleanEval = evaluateTrainingLabel({
    subtitles: cleanCues,
    danmaku: [{ time: 10, text: '前排' }],
    comments: [],
    duration: 240,
  });
  assert.equal(cleanEval.kind, 'clean');

  // 2. Ambiguous video (no danmaku airdrop, but subtitles clearly have sponsor CTA) -> must NOT become clean negative!
  const ambiguousCues: SubtitleCue[] = [
    ...cleanCues.slice(0, 4),
    { from: 90, to: 102, content: '感谢本期视频由某品牌大力赞助支持' },
    { from: 103, to: 118, content: '点击下方评论区置顶蓝链领券立减五十元' },
    ...cleanCues.slice(6),
  ];
  const ambigEval = evaluateTrainingLabel({
    subtitles: ambiguousCues,
    danmaku: [],
    comments: [],
    duration: 240,
  });
  assert.equal(ambigEval.kind, 'ambiguous');

  // 3. Strong Danmaku Airdrop Consensus -> kind = sponsor
  const airdropDm: DanmakuItem[] = [
    { time: 91, text: '空降02:00' },
    { time: 92, text: '跳伞02：00' },
    { time: 93, text: '空投2:00' },
    { time: 94, text: '空降2:00' },
    { time: 120, text: '感谢空降' },
  ];
  const sponsorEval = evaluateTrainingLabel({
    subtitles: ambiguousCues,
    danmaku: airdropDm,
    comments: [],
    duration: 240,
  });
  assert.equal(sponsorEval.kind, 'sponsor');
  assert.equal(sponsorEval.source, 'danmaku-teacher');
  assert.equal(sponsorEval.ranges[0][1], 120);
});

test('buildLabeledRow aligns binary cue labels and serializes JSONL', () => {
  const cues: SubtitleCue[] = Array.from({ length: 10 }, (_, i) => ({
    from: i * 10,
    to: i * 10 + 9,
    content: `字幕句${i}`,
  }));

  const row = buildLabeledRow({
    bvid: 'BV1sc411g7gK',
    title: '测试视频',
    duration: 120,
    cues,
    ranges: [[30, 60]],
    source: 'danmaku-teacher',
  });
  assert.ok(row);
  assert.deepEqual(row.labels, [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]);

  const jsonl = serializeDatasetJsonl([row]);
  const reparsed = JSON.parse(jsonl.trim());
  assert.equal(reparsed.id, 'BV1sc411g7gK');
  assert.equal(reparsed.labels.length, 10);
});

test('parseCollectorInputs extracts BV IDs, video URLs, space URLs, and UIDs', () => {
  const parsed = parseCollectorInputs(
    'https://www.bilibili.com/video/BV1sc411g7gK/?p=1\n23947287 https://space.bilibili.com/946974 BV1sc411g7gK',
  );
  assert.deepEqual(parsed.bvids, ['BV1sc411g7gK']);
  assert.deepEqual(parsed.mids, [23947287, 946974]);
});

test('parseSponsorTimesCsv imports valid sponsor rows and filters non-sponsor/downvoted rows', () => {
  const csv = [
    'videoID,startTime,endTime,votes,category',
    'BV1sc411g7gK,341.0,421.0,15,sponsor',
    'BV1sc411g7gK,10.0,25.0,5,intro',
    'BV1bad111111,50.0,90.0,-3,sponsor',
    'BV1ok2222222,100.5,165.2,8,sponsor',
  ].join('\n');

  const map = parseSponsorTimesCsv(csv);
  assert.equal(map.size, 2);
  assert.deepEqual(map.get('BV1sc411g7gK'), [[341, 421]]);
  assert.deepEqual(map.get('BV1ok2222222'), [[100.5, 165.2]]);
});

test('parseBsbApiSegments filters cid/votes/actionType and merges overlapping community segments', () => {
  const payload = [
    { cid: '1163360620', category: 'sponsor', actionType: 'skip', segment: [339.8, 420.32], votes: 2 },
    { cid: '1163360620', category: 'sponsor', actionType: 'skip', segment: [336.7, 418.5], votes: 0 },
    { cid: '999999999', category: 'sponsor', actionType: 'skip', segment: [10, 50], votes: 5 },
    { cid: '1163360620', category: 'sponsor', actionType: 'skip', segment: [500, 540], votes: -2 },
    { cid: '1163360620', category: 'intro', actionType: 'skip', segment: [0, 20], votes: 5 },
  ];
  const merged = parseBsbApiSegments(payload, 1163360620);
  assert.deepEqual(merged, [[336.7, 420.3]]);

  const evalRes = evaluateTrainingLabel({
    subtitles: [],
    danmaku: [],
    comments: [],
    duration: 1558,
    bsbRanges: merged,
  });
  assert.equal(evalRes.kind, 'sponsor');
  assert.equal(evalRes.source, 'bsb-community');
});
