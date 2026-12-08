import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { parseBvidFromUrl, parseDanmakuXml } from '../src/bilibili/api.ts';
import { encWbi, extractKeyFromUrl, getMixinKey, md5 } from '../src/bilibili/wbi.ts';

test('md5 matches RFC 1321 vectors and Node crypto', () => {
  assert.equal(md5(''), 'd41d8cd98f00b204e9800998ecf8427e');
  assert.equal(md5('abc'), '900150983cd24fb0d6963f7d28e17f72');
  assert.equal(md5('hello world'), '5eb63bbbe01eeed093cb22bb8f5acdc3');
  const zhExpected = createHash('md5').update('你好B站').digest('hex');
  assert.equal(md5('你好B站'), zhExpected);
});

test('WBI mixinKey and signature match Bilibili spec', () => {
  const imgUrl = 'https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png';
  const subUrl = 'https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png';
  const imgKey = extractKeyFromUrl(imgUrl);
  const subKey = extractKeyFromUrl(subUrl);

  assert.equal(imgKey, '7cd084941338484aae1ad9425b84077c');
  assert.equal(subKey, '4932caff0ff746eab6f01bf08b70ac45');
  assert.equal(getMixinKey(imgKey + subKey), 'ea1db124af3c7062474693fa704f4ff8');

  const signed = encWbi({ foo: '114', bar: '514', baz: 1919810 }, imgKey, subKey, 1702204169);
  const expectedRid = createHash('md5')
    .update('bar=514&baz=1919810&foo=114&wts=1702204169ea1db124af3c7062474693fa704f4ff8')
    .digest('hex');
  assert.equal(
    signed,
    `bar=514&baz=1919810&foo=114&wts=1702204169&w_rid=${expectedRid}`,
  );
});

test('parseBvidFromUrl extracts bvid and page number', () => {
  assert.deepEqual(
    parseBvidFromUrl('https://www.bilibili.com/video/BV1xx411c7mD/?p=3&spm_id_from=333'),
    { bvid: 'BV1xx411c7mD', page: 3 },
  );
  assert.deepEqual(
    parseBvidFromUrl('https://www.bilibili.com/list/watchlater?bvid=BV1ab411c7mD'),
    { bvid: 'BV1ab411c7mD', page: 1 },
  );
  assert.equal(parseBvidFromUrl('https://www.bilibili.com/'), null);
});

test('parseDanmakuXml decodes timestamps and XML entities', () => {
  const xml = `<i><d p="125.5,1,25,16777215,1700000000,0,abc,1">来了&amp;恰饭</d><d p="12.0,1,25">前排</d></i>`;
  const items = parseDanmakuXml(xml);
  assert.equal(items.length, 2);
  assert.deepEqual(items[0], { time: 12, text: '前排' });
  assert.deepEqual(items[1], { time: 125.5, text: '来了&恰饭' });
});
