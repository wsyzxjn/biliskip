import assert from 'node:assert/strict';
import test from 'node:test';
import { formatTime, SkipController } from '../src/bilibili/skip-controller.ts';
import type { AdSegment } from '../src/types/index.ts';

const SAMPLE_SEG: AdSegment = {
  id: 'seg-1',
  start: 100,
  end: 160,
  confidence: 0.9,
  source: 'local-fusion',
  reason: '测试恰饭',
  category: 'sponsor',
};

test('SkipController skips repeatedly on replay/seek unless user disables or undoes', () => {
  const ctrl = new SkipController();
  ctrl.setSegments([SAMPLE_SEG]);

  // Before segment
  assert.equal(ctrl.evaluate(95, true, { now: 1000 }).shouldSkip, false);

  // Enters segment -> should skip to 160
  const hit = ctrl.evaluate(101.2, true, { now: 2000 });
  assert.equal(hit.shouldSkip, true);
  assert.equal(hit.targetTime, 160);

  // Stale timeupdate while async seek is still settling (<1500ms) -> absorbed by cooldown
  assert.equal(ctrl.evaluate(101.5, true, { now: 2300 }).shouldSkip, false);

  // Seek lands at segment end -> leaves segment and clears cooldown
  assert.equal(ctrl.evaluate(160.1, true, { now: 2500 }).shouldSkip, false);

  // Video replays or user scrubs back into/before segment -> should skip again!
  const replayHit = ctrl.evaluate(102.0, true, { now: 3000 });
  assert.equal(replayHit.shouldSkip, true);
  assert.equal(replayHit.targetTime, 160);

  // Undo returns user near skip point and marks segment ignored
  const undo = ctrl.undoLastSkip();
  if (!undo) assert.fail('Expected undo record');
  assert.equal(undo.segmentId, 'seg-1');
  assert.ok(undo.returnTime >= 100 && undo.returnTime <= 102.0);
  assert.equal(ctrl.getSegments()[0].ignored, true);

  // While ignored, even replaying from start will NOT skip
  assert.equal(ctrl.evaluate(0, true, { now: 4000 }).shouldSkip, false);
  assert.equal(ctrl.evaluate(105, true, { now: 8000 }).shouldSkip, false);

  // Restoring segment allows skipping again
  ctrl.setSegmentIgnored('seg-1', false);
  const hitAgain = ctrl.evaluate(105, true, { now: 9000 });
  assert.equal(hitAgain.shouldSkip, true);
});

test('SkipController clamps end-of-video segments so seeking near EOF never loops', () => {
  const ctrl = new SkipController();
  ctrl.setSegments([
    {
      ...SAMPLE_SEG,
      id: 'eof-seg',
      start: 100,
      end: 162,
    },
  ]);

  const hit = ctrl.evaluate(105, true, { duration: 160, now: 1000 });
  assert.equal(hit.shouldSkip, true);
  assert.equal(hit.targetTime, 160);

  // Landed at duration - 0.5 (159.5) -> must NOT re-trigger
  assert.equal(ctrl.evaluate(159.5, true, { duration: 160, now: 1200 }).shouldSkip, false);
  assert.equal(ctrl.evaluate(159.5, true, { duration: 160, now: 5000 }).shouldSkip, false);
});

test('SkipController never auto-skips mark-only hint segments', () => {
  const ctrl = new SkipController();
  ctrl.setSegments([
    {
      ...SAMPLE_SEG,
      id: 'mark-1',
      action: 'mark',
      confidence: 0.7,
      reason: '评论带货蓝链(仅标记，不自动跳过)',
    },
  ]);

  assert.equal(ctrl.evaluate(105, true).shouldSkip, false);
  assert.equal(ctrl.evaluate(130, true).shouldSkip, false);
  assert.equal(ctrl.getSegments()[0].action, 'mark');
});

test('formatTime formats mm:ss and h:mm:ss', () => {
  assert.equal(formatTime(65), '01:05');
  assert.equal(formatTime(3661), '1:01:01');
});
