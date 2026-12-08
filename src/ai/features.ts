import type { SubtitleCue } from '../types/index.ts';

/**
 * Deterministic cross-language (Python <-> TypeScript) contextual n-gram feature extractor
 * for the bundled `hashed-mlp-v1` ONNX neural sponsor classifier.
 *
 * Uses UTF-8 FNV-1a 32-bit signed feature hashing so Python training and browser ONNX inference
 * produce bit-identical feature tensors.
 */

export const LOCAL_HASH_DIM = 512;
export const CONTEXT_HASH_DIM = 512;
export const STRUCTURAL_DIM = 8;
export const FEATURE_DIM = LOCAL_HASH_DIM + CONTEXT_HASH_DIM + STRUCTURAL_DIM; // 1032

const encoder = new TextEncoder();

export function fnv1a32(str: string): number {
  const bytes = encoder.encode(str);
  let hash = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    hash ^= bytes[i];
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

export function normalizeChineseText(text: string): string {
  return text
    .toLowerCase()
    .replace(/[\s\u3000]+/g, '')
    .replace(/[，。！？、；：“”‘’（）()【】\[\]《》,.!?;:'"`~…—\-_/\\|]/g, '');
}

function addHashedNgrams(
  target: Float32Array,
  offset: number,
  dim: number,
  text: string,
  minN: number,
  maxN: number,
  weight = 1.0,
): void {
  const clean = normalizeChineseText(text);
  const chars = Array.from(clean);
  if (chars.length === 0) return;

  for (let n = minN; n <= maxN; n++) {
    if (chars.length < n) continue;
    for (let i = 0; i <= chars.length - n; i++) {
      let gram = '';
      for (let k = 0; k < n; k++) gram += chars[i + k];
      const h = fnv1a32(`${n}:${gram}`);
      const bucket = h % dim;
      const sign = ((h >>> 31) & 1) === 0 ? 1 : -1;
      target[offset + bucket] += sign * weight;
    }
  }
}

function l2NormalizeSlice(arr: Float32Array, offset: number, length: number): void {
  let sumSq = 0;
  for (let i = 0; i < length; i++) {
    const v = arr[offset + i];
    sumSq += v * v;
  }
  if (sumSq <= 1e-12) return;
  const inv = 1 / Math.sqrt(sumSq);
  for (let i = 0; i < length; i++) {
    arr[offset + i] *= inv;
  }
}

const PRICE_DIGIT_RE = /([零一二两三四五六七八九十百千万\d]+\s*(元|块|折|折起|元起|折优惠|出头|多块)|原价|现价|到手价|只要[零一二两三四五六七八九十百千万\d]|只需[零一二两三四五六七八九十百千万\d]|立减[零一二两三四五六七八九十百千万\d]|满\d+减)/;
const SPONSOR_EXPLICIT_RE = /(赞助|金主|恰个?饭|商单|广子|品牌方|大力支持|独家冠名|联合出品|插播一条广告|老朋友)/;
const DISCOUNT_RE = /(领券|优惠券|专属优惠|专属福利|粉丝福利|百亿补贴|大促|双十一|双11|618|年货节|限时|福利|立减|满减|包邮|性价比|划算)/;
const PLATFORM_RE = /(评论区|置顶|蓝链|下方|左下角|简介|小黄车|购物车|旗舰店|拼多多|淘宝|京东|得物|转转|夸克|扫码|下载)/;
const CTA_VERB_RE = /(点击|戳|点开|领取|下单|入手|试试|看看|搜索|输入|兑换码|礼包码|邀请码|口令|安利|推荐|不得不提)/;
const RETURN_RE = /(回归正题|回到正题|言归正传|说回正题|接着看|接着聊|继续说|回到刚才|好了我们继续)/;

/**
 * Extracts a [N, FEATURE_DIM] Float32Array matrix for all subtitle cues in a video.
 * Each row captures:
 *   - [0..511]: Local window [i-1, i, i+1] hashed char 1/2/3-grams (L2 normalized)
 *   - [512..1023]: Wider context [i-4..i+4] hashed char 2/3-grams (L2 normalized)
 *   - [1024..1031]: 8 structural & discourse signals
 */
export function extractCueFeatures(cues: SubtitleCue[], duration: number): Float32Array {
  const n = cues.length;
  const out = new Float32Array(n * FEATURE_DIM);
  const safeDuration = duration > 0 ? duration : cues[n - 1]?.to || 1;

  for (let i = 0; i < n; i++) {
    const base = i * FEATURE_DIM;
    const cur = cues[i];

    // 1. Local window: current cue weighted 1.0, immediate neighbors 0.45
    addHashedNgrams(out, base, LOCAL_HASH_DIM, cur.content, 1, 3, 1.0);
    if (i > 0 && cur.from - cues[i - 1].to <= 10) {
      addHashedNgrams(out, base, LOCAL_HASH_DIM, cues[i - 1].content, 2, 3, 0.45);
    }
    if (i + 1 < n && cues[i + 1].from - cur.to <= 10) {
      addHashedNgrams(out, base, LOCAL_HASH_DIM, cues[i + 1].content, 2, 3, 0.45);
    }
    l2NormalizeSlice(out, base, LOCAL_HASH_DIM);

    // 2. Wider context window (+/- 4 cues within +/- 32 seconds) for mid-ad story continuity
    const ctxOffset = base + LOCAL_HASH_DIM;
    for (let j = Math.max(0, i - 4); j <= Math.min(n - 1, i + 4); j++) {
      const dt = Math.abs(cues[j].from - cur.from);
      if (dt > 32) continue;
      const w = j === i ? 0.6 : Math.exp(-(dt * dt) / (2 * 16 * 16));
      addHashedNgrams(out, ctxOffset, CONTEXT_HASH_DIM, cues[j].content, 2, 3, w);
    }
    l2NormalizeSlice(out, ctxOffset, CONTEXT_HASH_DIM);

    // 3. Structural & contextual discourse signals (both local and +/- 32s surrounding context)
    const sOffset = base + LOCAL_HASH_DIM + CONTEXT_HASH_DIM;
    const localJoined = [
      i > 0 ? cues[i - 1].content : '',
      cur.content,
      i + 1 < n ? cues[i + 1].content : '',
    ].join(' ');

    // Compute surrounding +/- 32s commercial cue density (excluding cues past a return-to-content boundary)
    let ctxSponsorHits = 0;
    let ctxPromoHits = 0;
    let ctxCount = 0;
    for (let j = Math.max(0, i - 4); j <= Math.min(n - 1, i + 4); j++) {
      const dt = Math.abs(cues[j].from - cur.from);
      if (dt > 32) continue;
      // Do not bleed context across an explicit return-to-content boundary
      if (j > i && RETURN_RE.test(cues[j].content)) break;
      if (j < i && RETURN_RE.test(cur.content)) continue;
      const txt = cues[j].content;
      ctxCount++;
      if (SPONSOR_EXPLICIT_RE.test(txt)) ctxSponsorHits += j === i ? 1.5 : 1.0;
      if (
        PRICE_DIGIT_RE.test(txt) ||
        DISCOUNT_RE.test(txt) ||
        PLATFORM_RE.test(txt) ||
        CTA_VERB_RE.test(txt)
      ) {
        ctxPromoHits += j === i ? 1.5 : 1.0;
      }
    }

    const isReturn = RETURN_RE.test(cur.content);
    out[sOffset + 0] = Math.min(1, Math.max(0, cur.from / safeDuration));
    out[sOffset + 1] = isReturn ? 0 : Math.min(1, ctxSponsorHits / 1.5);
    out[sOffset + 2] = isReturn ? 0 : Math.min(1, ctxPromoHits / Math.max(2.5, ctxCount * 0.45));
    out[sOffset + 3] = PRICE_DIGIT_RE.test(localJoined) ? 1 : 0;
    out[sOffset + 4] = DISCOUNT_RE.test(localJoined) ? 1 : 0;
    out[sOffset + 5] = PLATFORM_RE.test(localJoined) ? 1 : 0;
    out[sOffset + 6] = CTA_VERB_RE.test(localJoined) ? 1 : 0;
    out[sOffset + 7] = isReturn ? 1 : 0;
  }

  return out;
}
