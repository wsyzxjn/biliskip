import type {
  AdSegment,
  CommentItem,
  DanmakuItem,
  SubtitleCue,
} from '../types/index.ts';

interface WeightedPattern {
  regex: RegExp;
  weight: number;
  label: string;
}

/**
 * High-precision sponsor / CTA patterns tailored for Bilibili Chinese transcripts.
 */
const STRONG_SPONSOR_PATTERNS: WeightedPattern[] = [
  { regex: /本期(视频)?由.{1,24}(赞助|独家冠名|联合出品|大力支持)/, weight: 1.0, label: '赞助声明' },
  { regex: /(感谢|谢谢).{0,16}(金主|爸爸|品牌方|赞助)/, weight: 0.95, label: '感谢金主' },
  { regex: /(恰个?饭|接了个?(广子|商单|推广)|插播一条广告)/, weight: 0.95, label: '恰饭口播' },
  { regex: /(点击|戳|点开).{0,12}(下方|下面|左下角|评论区|置顶|蓝链|链接|购物车|小黄车)/, weight: 0.9, label: '引导点击链接' },
  { regex: /(置顶评论|评论区置顶|简介区|下方蓝链|蓝色链接)/, weight: 0.85, label: '置顶/蓝链引导' },
  { regex: /(专属优惠|专属链接|专属福利|粉丝福利|粉丝专属|领券|优惠券|立减|满减|券后|到手价|补贴价)/, weight: 0.85, label: '促销领券' },
  { regex: /(原价|日常价|平时).{0,14}(现在|今天|只要|只需|到手|低至)/, weight: 0.85, label: '价格对比促销' },
  { regex: /(输入|填|用|搜|搜索).{0,8}(兑换码|礼包码|邀请码|口令|暗号|专属码)/, weight: 0.85, label: '口令/兑换码' },
  { regex: /(扫码下载|扫描屏幕|立即下载|免费领取|下单就送|前\d+名|不玩套路|直接补贴)/, weight: 0.8, label: '行动号召CTA' },
  { regex: /(官方旗舰店|百亿补贴|大促|双十一|双11|618活动|年中大促|年货节|官方正品|假一赔十)/, weight: 0.65, label: '电商大促词' },
];

const SOFT_TRANSITION_PATTERNS: WeightedPattern[] = [
  { regex: /(说到这里|聊到这里|话说到这|正巧|趁这个机会|说到这儿)/, weight: 0.35, label: '软广转场' },
  { regex: /(今天给大家(安利|推荐|分享|带来)|我最近一直在用|顺便给大家推荐)/, weight: 0.45, label: '产品推荐引入' },
  { regex: /(它(采用|搭载|内置|支持|配备)了|核心卖点|性价比(非常|极)高|省心又省钱|划算|便宜)/, weight: 0.35, label: '卖点介绍' },
  { regex: /(有需要的(小伙伴|朋友|同学)|感兴趣的话|千万别错过|抓紧时间|赶紧去看看)/, weight: 0.55, label: '转化收尾' },
];

const RETURN_TO_CONTENT_PATTERNS: RegExp[] = [
  /(好了|好啦|行了).{0,8}(回归正题|回到正题|言归正传|说回正题|继续|回到刚才)/,
  /(话不多说|那么接下来|说回).{0,10}(我们继续|接着看|接着聊|进入正题|刚才)/,
  /(再次感谢|最后感谢).{0,16}(支持|赞助)/,
];

const DANMAKU_AD_REGEX =
  /(恰饭|商业|商单|广子|跳过|右滑|指挥部|蓝链|金主|广告|软广|丝滑|防不胜防|这都能转|米饭|干饭|猝不及防|图穷匕见|熟悉的味道|虽迟但到|不玩套路|有奶便是娘)/;

const DANMAKU_AIRDROP_KEYWORD_REGEX =
  /(空降|空投|跳伞|跳楼|跳转|指路|跳过|右滑|坐标|正片|结束|直达)/;

const DANMAKU_LANDING_THANKS_REGEX =
  /(感谢指挥|感谢空降|感谢指路|空降成功|谢谢.*指挥|右按|感谢.*爷|感谢.*哥|感谢.*姐)/;

const COMMENT_AIRDROP_REGEX =
  /(空降|空投|跳伞|指路|跳过|恰饭|广告|广子|商单|正片|回来|坐标|课代表|省流)/;

export interface CueScore {
  index: number;
  from: number;
  to: number;
  rawScore: number;
  smoothedScore: number;
  labels: string[];
  isReturnCue: boolean;
}

export interface CommentAnchor {
  start?: number;
  end: number;
  likes: number;
  text: string;
}

export function parseTimestampToSeconds(raw: string): number | null {
  const normalized = raw.trim().replace(/：/g, ':');
  const colonMatch = normalized.match(/^(\d{1,2}):(\d{2})(?::(\d{2}))?$/);
  if (colonMatch) {
    if (colonMatch[3] !== undefined) {
      const h = Number(colonMatch[1]);
      const m = Number(colonMatch[2]);
      const s = Number(colonMatch[3]);
      if (m < 60 && s < 60) return h * 3600 + m * 60 + s;
    } else {
      const m = Number(colonMatch[1]);
      const s = Number(colonMatch[2]);
      if (s < 60) return m * 60 + s;
    }
    return null;
  }

  const zhMatch = normalized.match(/^(\d{1,2})分(\d{1,2})秒?$/);
  if (zhMatch) {
    const m = Number(zhMatch[1]);
    const s = Number(zhMatch[2]);
    if (s < 60) return m * 60 + s;
  }
  return null;
}

export function scoreSubtitleCues(cues: SubtitleCue[]): CueScore[] {
  if (cues.length === 0) return [];

  const scored: CueScore[] = cues.map((cue, index) => {
    let rawScore = 0;
    const labels: string[] = [];

    for (const p of STRONG_SPONSOR_PATTERNS) {
      if (p.regex.test(cue.content)) {
        rawScore += p.weight;
        labels.push(p.label);
      }
    }
    for (const p of SOFT_TRANSITION_PATTERNS) {
      if (p.regex.test(cue.content)) {
        rawScore += p.weight;
        labels.push(p.label);
      }
    }

    const isReturnCue = RETURN_TO_CONTENT_PATTERNS.some((r) => r.test(cue.content));
    return {
      index,
      from: cue.from,
      to: cue.to,
      rawScore: Math.min(rawScore, 1.5),
      smoothedScore: 0,
      labels,
      isReturnCue,
    };
  });

  // Time-aware Gaussian smoothing across +/- 24s so mid-ad product story gaps stay cohesive
  // while isolated mentions decay below threshold.
  const WINDOW_SEC = 24;
  for (let i = 0; i < scored.length; i++) {
    const centerTime = (scored[i].from + scored[i].to) / 2;
    let weightedSum = 0;
    let weightTotal = 0;
    let strongNeighbors = 0;

    for (let j = i; j >= 0; j--) {
      const t = (scored[j].from + scored[j].to) / 2;
      const dt = Math.abs(centerTime - t);
      if (dt > WINDOW_SEC) break;
      const w = Math.exp(-(dt * dt) / (2 * 12 * 12));
      weightedSum += scored[j].rawScore * w;
      weightTotal += w;
      if (scored[j].rawScore >= 0.75) strongNeighbors++;
    }
    for (let j = i + 1; j < scored.length; j++) {
      const t = (scored[j].from + scored[j].to) / 2;
      const dt = Math.abs(centerTime - t);
      if (dt > WINDOW_SEC) break;
      const w = Math.exp(-(dt * dt) / (2 * 12 * 12));
      weightedSum += scored[j].rawScore * w;
      weightTotal += w;
      if (scored[j].rawScore >= 0.75) strongNeighbors++;
    }

    const avg = weightTotal > 0 ? weightedSum / weightTotal : 0;
    const densityBoost = Math.min(strongNeighbors * 0.14, 0.42);
    scored[i].smoothedScore = Math.min(1, avg + densityBoost);
  }

  return scored;
}

export function detectSubtitleSegments(
  cues: SubtitleCue[],
  duration: number,
): AdSegment[] {
  if (cues.length < 3) return [];
  const scored = scoreSubtitleCues(cues);

  const ENTER_THRESHOLD = 0.46;
  const STAY_THRESHOLD = 0.24;
  const rawRanges: Array<{ startIdx: number; endIdx: number; peak: number; labels: Set<string> }> = [];

  let inSegment = false;
  let startIdx = 0;
  let peak = 0;
  let labels = new Set<string>();

  for (let i = 0; i < scored.length; i++) {
    const s = scored[i];
    if (!inSegment) {
      if (s.smoothedScore >= ENTER_THRESHOLD || s.rawScore >= 0.9) {
        inSegment = true;
        startIdx = i;
        peak = s.smoothedScore;
        labels = new Set(s.labels);
      }
    } else {
      peak = Math.max(peak, s.smoothedScore);
      for (const l of s.labels) labels.add(l);

      const shouldExit =
        (s.isReturnCue && s.rawScore < 0.7) ||
        s.smoothedScore < STAY_THRESHOLD;

      if (shouldExit) {
        const endIdx = s.isReturnCue ? Math.max(startIdx, i - 1) : i - 1;
        rawRanges.push({ startIdx, endIdx, peak, labels });
        inSegment = false;
      }
    }
  }

  if (inSegment) {
    rawRanges.push({ startIdx, endIdx: scored.length - 1, peak, labels });
  }

  // Merge adjacent sponsor blocks separated by up to 35s (common when UP主 tells a product story
  // in the middle of an ad) unless an explicit return-to-content cue appears in the gap.
  const merged: typeof rawRanges = [];
  for (const r of rawRanges) {
    const prev = merged[merged.length - 1];
    if (prev) {
      const gapSec = scored[r.startIdx].from - scored[prev.endIdx].to;
      let hasReturnInGap = false;
      for (let k = prev.endIdx + 1; k < r.startIdx; k++) {
        if (scored[k].isReturnCue) {
          hasReturnInGap = true;
          break;
        }
      }
      if (gapSec <= 35 && !hasReturnInGap) {
        prev.endIdx = r.endIdx;
        prev.peak = Math.max(prev.peak, r.peak);
        for (const l of r.labels) prev.labels.add(l);
        continue;
      }
    }
    merged.push(r);
  }

  const results: AdSegment[] = [];
  for (let idx = 0; idx < merged.length; idx++) {
    const r = merged[idx];
    let sIdx = r.startIdx;
    while (
      sIdx > 0 &&
      scored[r.startIdx].from - scored[sIdx - 1].from <= 8 &&
      scored[sIdx - 1].rawScore >= 0.3
    ) {
      sIdx--;
    }

    const start = Math.max(0, scored[sIdx].from - 0.5);
    const end = Math.min(duration > 0 ? duration : scored[r.endIdx].to, scored[r.endIdx].to + 0.5);
    const segLen = end - start;

    if (segLen < 8) continue;
    if (duration > 90 && segLen / duration > 0.65) continue;

    let strongCount = 0;
    let totalRaw = 0;
    for (let k = sIdx; k <= r.endIdx; k++) {
      totalRaw += scored[k].rawScore;
      if (scored[k].rawScore >= 0.75) strongCount++;
    }
    if (strongCount === 0 && totalRaw < 1.3) continue;

    const confidence = Math.min(
      0.95,
      Number((0.45 + Math.min(r.peak * 0.3, 0.25) + Math.min(strongCount * 0.08, 0.25)).toFixed(2)),
    );

    const topLabels = Array.from(r.labels).slice(0, 3).join('、') || '口播广告特征';
    results.push({
      id: `sub-${idx}-${Math.round(start)}`,
      start: Number(start.toFixed(1)),
      end: Number(end.toFixed(1)),
      confidence,
      source: 'local-fusion',
      reason: `字幕识别: ${topLabels}`,
      category: 'sponsor',
    });
  }

  return results;
}

interface AirdropVote {
  fromTime: number;
  targetTime: number;
  hasKeyword: boolean;
  explicitFormat: boolean;
}

interface CandidateTimestamp {
  seconds: number;
  explicitFormat: boolean;
}

/**
 * Extracts candidate MM:SS / HH:MM:SS / X分Y秒 and colon-free 3-4 digit MMSS timestamps
 * (e.g. "1824" -> 18:24, "201" -> 2:01) from a danmaku string.
 * Colon-free candidates are ONLY accepted when self-verified by arrival-time echoes at T.
 */
function extractCandidateTimestamps(text: string, duration: number): CandidateTimestamp[] {
  const out: CandidateTimestamp[] = [];
  const seen = new Set<number>();

  const explicitRe = /(?<!\d)(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?|\d{1,2}分\d{1,2}秒?)(?!\d)/g;
  let m: RegExpExecArray | null;
  while ((m = explicitRe.exec(text)) !== null) {
    const sec = parseTimestampToSeconds(m[1]);
    if (sec !== null && sec > 15 && (duration <= 0 || sec <= duration + 3)) {
      if (!seen.has(sec)) {
        seen.add(sec);
        out.push({ seconds: sec, explicitFormat: true });
      }
    }
  }

  // Colon-free 3-4 digit MMSS (common in Bilibili to avoid danmaku spam filters, e.g. "1824", "201")
  const compactRe = /(?<!\d)(\d{3,4})(?!\d)/g;
  while ((m = compactRe.exec(text)) !== null) {
    const raw = m[1];
    const min = Number(raw.slice(0, raw.length - 2));
    const sec = Number(raw.slice(raw.length - 2));
    if (sec < 60 && min <= 90) {
      const total = min * 60 + sec;
      if (total > 15 && (duration <= 0 || total <= duration + 3) && !seen.has(total)) {
        seen.add(total);
        out.push({ seconds: total, explicitFormat: false });
      }
    }
  }

  return out;
}

/**
 * Extracts precise [start, end] sponsor skip segments from Bilibili danmaku via two
 * complementary crowd signals:
 * 1. Explicit airdrop coordinates ("空降07:00", "跳伞07：01", bare "07:01").
 * 2. Zero-keyword Self-Verified Timestamp-Echo invariant (`call@t -> echo@T`):
 *    a forward timestamp (even colon-free "1824" or "201" disguised with any slang)
 *    that is echoed back by multiple viewers right upon arrival at [T-3s, T+14s].
 */
export function extractDanmakuAirdrops(
  danmaku: DanmakuItem[],
  duration: number,
): AdSegment[] {
  if (danmaku.length === 0) return [];

  const votes: AirdropVote[] = [];
  const arrivalEchoes: Array<{ time: number; targetTime: number }> = [];
  const bareTsRegex = /^\s*(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?)\s*$/;

  for (const d of danmaku) {
    const hasKeyword = DANMAKU_AIRDROP_KEYWORD_REGEX.test(d.text);
    const isBareExplicit = bareTsRegex.test(d.text);
    const cands = extractCandidateTimestamps(d.text, duration);

    for (const c of cands) {
      const delta = c.seconds - d.time;
      // Forward callout: target sits 12s..240s ahead (reject intro highlight jumps).
      if (delta >= 12 && delta <= 240 && !(d.time < 15 && delta > 120)) {
        // Explicit format requires keyword or bare timestamp unless verified by arrival echo;
        // we record all forward candidates and enforce strict verification per cluster below.
        votes.push({
          fromTime: d.time,
          targetTime: c.seconds,
          hasKeyword: hasKeyword || isBareExplicit,
          explicitFormat: c.explicitFormat,
        });
      } else if (d.time >= c.seconds - 3 && d.time <= c.seconds + 14) {
        // Viewer echoed this exact timestamp right at the landing moment T!
        arrivalEchoes.push({ time: d.time, targetTime: c.seconds });
      }
    }
  }

  if (votes.length === 0) return [];

  // Cluster votes by targetTime (within +/- 5 seconds).
  votes.sort((a, b) => a.targetTime - b.targetTime);
  const clusters: AirdropVote[][] = [];
  for (const v of votes) {
    const last = clusters[clusters.length - 1];
    if (last && v.targetTime - last[last.length - 1].targetTime <= 5) {
      last.push(v);
    } else {
      clusters.push([v]);
    }
  }

  const segments: AdSegment[] = [];
  for (let i = 0; i < clusters.length; i++) {
    const cluster = clusters[i];
    const explicitVotes = cluster.filter((v) => v.explicitFormat);
    const keywordExplicitVotes = explicitVotes.filter((v) => v.hasKeyword);

    // 1. Determine exact landing time (median of targetTime).
    const sortedTargets = cluster.map((v) => v.targetTime).sort((a, b) => a - b);
    const end = sortedTargets[Math.floor(sortedTargets.length / 2)];

    // Count arrival echoes matching this landing time AND landing thanks danmaku.
    const echoCount = arrivalEchoes.filter((e) => Math.abs(e.targetTime - end) <= 5).length;
    const landingConfirmations = danmaku.filter(
      (d) => d.time >= end - 4 && d.time <= end + 6 && DANMAKU_LANDING_THANKS_REGEX.test(d.text),
    ).length;

    // Verification gate:
    // (A) Explicit MM:SS airdrop consensus (existing high-precision path), OR
    // (B) Zero-keyword Timestamp-Echo invariant (works for colon-free "1824"/"201" & any slang!).
    const verifiedExplicit =
      explicitVotes.length >= 3 || keywordExplicitVotes.length >= 2;
    const verifiedEcho =
      (cluster.length >= 2 && echoCount >= 2) ||
      (cluster.length >= 1 && echoCount >= 3) ||
      (explicitVotes.length >= 2 && echoCount >= 1);

    if (!verifiedExplicit && !verifiedEcho) continue;

    // 2. Determine start time robustly:
    // Use explicit votes when verified via explicit path without echoes; otherwise all cluster votes.
    const activeVotes = verifiedEcho ? cluster : explicitVotes;
    const sortedFroms = activeVotes.map((v) => v.fromTime).sort((a, b) => a - b);
    const minBurstVotes = Math.max(2, Math.min(6, Math.ceil(sortedFroms.length * 0.2)));
    const BURST_WINDOW_SEC = 5;
    let start = sortedFroms[0];
    for (let k = 0; k < sortedFroms.length; k++) {
      let countInWindow = 1;
      for (let m = k + 1; m < sortedFroms.length; m++) {
        if (sortedFroms[m] - sortedFroms[k] <= BURST_WINDOW_SEC) {
          countInWindow++;
        } else {
          break;
        }
      }
      if (countInWindow >= minBurstVotes) {
        start = sortedFroms[k];
        break;
      }
    }

    // Refine start slightly using ad-transition danmaku right before burst.
    const nearbyStartDm = danmaku.find(
      (d) => d.time >= start - 2.5 && d.time <= start + 1 && DANMAKU_AD_REGEX.test(d.text),
    );
    if (nearbyStartDm) {
      start = Math.min(start, nearbyStartDm.time);
    }

    if (end - start < 12) continue;

    const totalConfirm = Math.max(echoCount, landingConfirmations);
    const voteBoost = Math.min(activeVotes.length * 0.03, 0.24);
    const landingBoost = totalConfirm >= 3 ? 0.16 : totalConfirm >= 2 ? 0.12 : totalConfirm === 1 ? 0.06 : 0;
    const confidence = Math.min(0.98, Number((0.68 + voteBoost + landingBoost).toFixed(2)));

    const confirmNote =
      echoCount >= 2
        ? ` + 落点回声校验(${echoCount}条)`
        : landingConfirmations > 0
          ? ` + 落点确认(${landingConfirmations}条)`
          : '';
    segments.push({
      id: `dm-airdrop-${i}-${Math.round(start)}`,
      start: Math.max(0, Number(start.toFixed(1))),
      end: Math.min(duration > 0 ? duration : end, Number(end.toFixed(1))),
      confidence,
      source: 'danmaku-spike',
      reason: `弹幕空降坐标 (${activeVotes.length}人指路${confirmNote})`,
      category: 'sponsor',
    });
  }

  return segments;
}

export function detectDanmakuSpikes(
  danmaku: DanmakuItem[],
  duration: number,
): AdSegment[] {
  if (danmaku.length < 15 || duration <= 0) return [];

  const BUCKET_SEC = 5;
  const bucketCount = Math.ceil(duration / BUCKET_SEC);
  const totalCounts = new Uint32Array(bucketCount);
  const adCounts = new Uint32Array(bucketCount);

  let totalAdDm = 0;
  for (const d of danmaku) {
    const b = Math.min(bucketCount - 1, Math.max(0, Math.floor(d.time / BUCKET_SEC)));
    totalCounts[b]++;
    // Only count explicit in-ad reaction danmaku, NOT generic "空降05:41" highlight jumps.
    if (DANMAKU_AD_REGEX.test(d.text)) {
      adCounts[b]++;
      totalAdDm++;
    }
  }

  if (totalAdDm < 4) return [];

  const avgAdPerBucket = totalAdDm / Math.max(1, bucketCount);
  const spikeBuckets: number[] = [];

  for (let b = 0; b < bucketCount; b++) {
    const ratio = totalCounts[b] > 0 ? adCounts[b] / totalCounts[b] : 0;
    const isSpike =
      adCounts[b] >= 3 &&
      adCounts[b] >= avgAdPerBucket * 3.0 &&
      ratio >= 0.1;
    if (isSpike) spikeBuckets.push(b);
  }

  if (spikeBuckets.length === 0) return [];

  const groups: Array<{ first: number; last: number; hits: number }> = [];
  for (const b of spikeBuckets) {
    const prev = groups[groups.length - 1];
    if (prev && (b - prev.last) * BUCKET_SEC <= 50) {
      prev.last = b;
      prev.hits += adCounts[b];
    } else {
      groups.push({ first: b, last: b, hits: adCounts[b] });
    }
  }

  const segments: AdSegment[] = [];
  for (let i = 0; i < groups.length; i++) {
    const g = groups[i];
    const start = g.first * BUCKET_SEC;
    const rawEnd =
      g.first === g.last
        ? Math.min(duration, start + 35)
        : Math.min(duration, (g.last + 1) * BUCKET_SEC);
    if (rawEnd - start < 10) continue;

    // Density-only spikes without an explicit end coordinate stay conservative (<= 0.58)
    // so they primarily corroborate subtitle/AI detections rather than causing partial skips.
    const confidence = Math.min(0.58, Number((0.4 + Math.min(g.hits * 0.02, 0.18)).toFixed(2)));
    segments.push({
      id: `dm-spike-${i}-${start}`,
      start,
      end: rawEnd,
      confidence,
      source: 'danmaku-spike',
      reason: `弹幕密集提及恰饭/转场 (${g.hits}条)`,
      category: 'sponsor',
    });
  }

  return segments;
}

export function extractCommentAnchors(
  comments: CommentItem[],
  duration: number,
): CommentAnchor[] {
  const anchors: CommentAnchor[] = [];

  for (const c of comments) {
    if (!COMMENT_AIRDROP_REGEX.test(c.content)) continue;

    // 1. Explicit range: e.g. "02:15-03:40 恰饭" or "2：15~3：40"
    const rangeRegex =
      /(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?)\s*[-~—至到]\s*(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?)/g;
    let rangeMatch: RegExpExecArray | null;
    let matchedRange = false;
    while ((rangeMatch = rangeRegex.exec(c.content)) !== null) {
      const s = parseTimestampToSeconds(rangeMatch[1]);
      const e = parseTimestampToSeconds(rangeMatch[2]);
      if (
        s !== null &&
        e !== null &&
        e > s + 8 &&
        (duration <= 0 || e <= duration + 2)
      ) {
        anchors.push({ start: s, end: e, likes: c.like, text: c.content.slice(0, 60) });
        matchedRange = true;
      }
    }
    if (matchedRange) continue;

    // 2. Single landing point: e.g. "空降 03:42" or "恰饭结束 3分42秒"
    const singleRegex = /(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?|\d{1,2}分\d{1,2}秒?)/g;
    let singleMatch: RegExpExecArray | null;
    while ((singleMatch = singleRegex.exec(c.content)) !== null) {
      const t = parseTimestampToSeconds(singleMatch[1]);
      if (t !== null && t >= 10 && (duration <= 0 || t <= duration + 2)) {
        anchors.push({ end: t, likes: c.like, text: c.content.slice(0, 60) });
        break;
      }
    }
  }

  return anchors.sort((a, b) => b.likes - a.likes);
}

/**
 * Multi-signal fusion: combines subtitle segments, danmaku airdrops, danmaku spikes,
 * and comment airdrop anchors.
 */
export function fuseLocalSignals(params: {
  subtitles: SubtitleCue[];
  danmaku: DanmakuItem[];
  comments: CommentItem[];
  duration: number;
  enableDanmaku: boolean;
  enableComments: boolean;
}): AdSegment[] {
  const { subtitles, danmaku, comments, duration, enableDanmaku, enableComments } = params;

  const subSegments = detectSubtitleSegments(subtitles, duration);
  const dmAirdrops = enableDanmaku ? extractDanmakuAirdrops(danmaku, duration) : [];
  const dmSpikes = enableDanmaku ? detectDanmakuSpikes(danmaku, duration) : [];
  const anchors = enableComments ? extractCommentAnchors(comments, duration) : [];

  const fused: AdSegment[] = subSegments.map((s) => ({ ...s }));

  // 1. Fuse precise danmaku airdrop intervals (highest boundary precision for Bilibili!).
  for (const air of dmAirdrops) {
    const overlapping = fused.find(
      (seg) => Math.min(seg.end, air.end) - Math.max(seg.start, air.start) >= -20,
    );
    if (overlapping) {
      // Danmaku airdrop gives the community-verified full ad end so we never stop in the middle!
      overlapping.start = Math.min(overlapping.start, air.start);
      overlapping.end = Math.max(overlapping.end, air.end);
      overlapping.confidence = Math.min(
        0.99,
        Number((Math.max(overlapping.confidence, air.confidence) + 0.08).toFixed(2)),
      );
      overlapping.reason += ` + ${air.reason}`;
    } else {
      fused.push({ ...air });
    }
  }

  // 2. Fuse general danmaku ad-reaction spikes as corroboration.
  for (const dm of dmSpikes) {
    const overlapping = fused.find(
      (seg) => Math.min(seg.end, dm.end) - Math.max(seg.start, dm.start) >= -15,
    );
    if (overlapping) {
      overlapping.confidence = Math.min(0.99, Number((overlapping.confidence + 0.14).toFixed(2)));
      if (!overlapping.reason.includes('弹幕')) {
        overlapping.reason += ' + 弹幕共鸣确认';
      }
    } else if (subtitles.length === 0) {
      fused.push({ ...dm });
    }
  }

  // 3. Fuse comment airdrop anchors.
  for (const anchor of anchors) {
    if (anchor.start !== undefined) {
      const overlapping = fused.find(
        (seg) => Math.min(seg.end, anchor.end) - Math.max(seg.start, anchor.start!) >= -10,
      );
      if (overlapping) {
        overlapping.start = Math.round((overlapping.start + anchor.start) / 2);
        overlapping.end = anchor.end;
        overlapping.confidence = Math.min(0.99, Number((overlapping.confidence + 0.2).toFixed(2)));
        overlapping.reason += ' + 评论区空降坐标校准';
      } else {
        const likeBoost = anchor.likes >= 20 ? 0.15 : anchor.likes >= 5 ? 0.08 : 0;
        fused.push({
          id: `cmt-${anchor.start}-${anchor.end}`,
          start: anchor.start,
          end: anchor.end,
          confidence: Math.min(0.92, Number((0.72 + likeBoost).toFixed(2))),
          source: 'comment-airdrop',
          reason: `评论区空降区间 (${anchor.likes}赞)`,
          category: 'sponsor',
        });
      }
    } else {
      const nearby = fused.find(
        (seg) =>
          anchor.end > seg.start + 8 &&
          Math.abs(seg.end - anchor.end) <= 35,
      );
      if (nearby) {
        nearby.end = anchor.end;
        nearby.confidence = Math.min(0.98, Number((nearby.confidence + 0.18).toFixed(2)));
        nearby.reason += ' + 评论区空降落点校准';
      }
    }
  }

  // Final sort & overlap merge
  fused.sort((a, b) => a.start - b.start);
  const deduped: AdSegment[] = [];
  for (const seg of fused) {
    const prev = deduped[deduped.length - 1];
    if (prev && seg.start <= prev.end + 8) {
      prev.end = Math.max(prev.end, seg.end);
      prev.confidence = Math.max(prev.confidence, seg.confidence);
      if (!prev.reason.includes(seg.reason)) {
        prev.reason = `${prev.reason} | ${seg.reason}`;
      }
    } else {
      deduped.push(seg);
    }
  }

  return deduped;
}
