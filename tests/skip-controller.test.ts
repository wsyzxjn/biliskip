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

test('SkipController skips once, avoids infinite loop, and supports undo', () => {
  const ctrl = new SkipController();
  ctrl.setSegments([SAMPLE_SEG]);

  // Before segment
  assert.equal(ctrl.evaluate(95, true).shouldSkip, false);

  // Enters segment -> should skip to 160
  const hit = ctrl.evaluate(101.2, true);
  assert.equal(hit.shouldSkip, true);
  assert.equal(hit.targetTime, 160);

  // User manually scrubs back inside segment -> should NOT fight user
  assert.equal(ctrl.evaluate(110, true).shouldSkip, false);

  // Undo returns user near skip point and marks segment ignored
  const undo = ctrl.undoLastSkip();
  if (!undo) assert.fail('Expected undo record');
  assert.equal(undo.segmentId, 'seg-1');
  assert.ok(undo.returnTime >= 100 && undo.returnTime <= 101.2);
  assert.equal(ctrl.getSegments()[0].ignored, true);

  // Restoring segment allows skipping again
  ctrl.setSegmentIgnored('seg-1', false);
  const hitAgain = ctrl.evaluate(105, true);
  assert.equal(hitAgain.shouldSkip, true);
});

test('formatTime formats mm:ss and h:mm:ss', () => {
  assert.equal(formatTime(65), '01:05');
  assert.equal(formatTime(3661), '1:01:01');
});
