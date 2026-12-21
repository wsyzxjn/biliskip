import type {
  AdSegment,
  CommentItem,
  DanmakuItem,
  SubtitleCue,
  VideoContext,
  VideoTag,
} from '../types/index.ts';

export interface OffTitleTagCluster {
  stem: string;
  tags: VideoTag[];
  matchTerms: string[];
  hasTopicTag: boolean;
  hasCampaignSuffix: boolean;
  hasCommercialCommentLink: boolean;
}

interface SubtitleIsland {
  startIdx: number;
  endIdx: number;
  start: number;
  end: number;
  hitIndices: number[];
}

const CAMPAIGN_SUFFIX_REGEX =
  /(全球|全平台|全网)?(公测|内测|一测|二测|三测|首测|终测|删档测|不删档|测试|上线|开服|定档|联动|周年庆|新版本|前瞻|预约|大促|双十一|双11|618|年货节|官方旗舰店|旗舰店|官方|礼盒|新品|评测|开箱|种草|好物|同款|福利|活动|补贴|体验|首发|回归|资料片)$/i;

const DANMAKU_SPONSOR_REACTION_REGEX =
  /(恰饭|商业|商单|广子|广告|金主|跳过|空降|指路|指挥部|蓝链|软广|推广|催更|给的.*多|给了多少|接单)/;

const SUBTITLE_PROMO_CONTEXT_REGEX =
  /(公测|内测|预约|游戏内|联动活动|联动|这款.{0,14}(游戏|产品|软件|应用|app|arpg|rpg|手游|网游|工具|平台|设备|耳机|手机|电脑)|亲自体验|全新体验|开启.{0,8}之旅|点击.{0,10}(下方|链接|蓝链|评论区|简介)|领券|优惠|福利|下载|官网|体验一下|同款|商城)/i;

const COMMERCIAL_LINK_REGEX =
  /https?:\/\/(?:b23\.tv\/(?:mall|cm)-[0-9a-zA-Z_-]+|(?:u|item)\.jd\.com\/|detail\.tmall\.com\/|(?:s\.click|uland)\.taobao\.com\/|m\.tb\.cn\/)/i;

const RETURN_TO_CONTENT_REGEX =
  /(^(好了|好啦|行了|总之|那么|回到正题|言归正传|说回|接下来)|^\d{3,4}年)/;

const GENERIC_TWO_CHAR_WORDS = new Set([
  '历史', '知识', '人文', '科学', '科普', '科技', '数码', '游戏', '动画', '动漫',
  '影视', '电影', '音乐', '生活', '搞笑', '日常', '美食', '旅行', '财经', '社会',
  '汽车', '体育', '时尚', '学习', '教程', '干货', '解说', '杂谈', '盘点', '评测',
  '故事', '悬疑', '推理', '文化', '艺术', '设计', '编程', '职场', '校园', '萌宠',
]);

function normalizeText(input: string): string {
  return input.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
}

function commonPrefix(a: string, b: string): string {
  const len = Math.min(a.length, b.length);
  let i = 0;
  while (i < len && a[i] === b[i]) i++;
  return a.slice(0, i);
}

function buildMatchTerms(stem: string): string[] {
  const terms = new Set<string>([stem]);
  // Chinese structural elision: e.g. "XX之Y" is commonly spoken as "XXY" in transcripts.
  if (stem.length >= 4 && stem.includes('之')) {
    const compact = stem.replace(/之/g, '');
    if (compact.length >= 3) {
      terms.add(compact);
    }
  }
  return Array.from(terms);
}

/**
 * Extracts off-title/off-description tag clusters that exhibit structural campaign/entity
 * properties (e.g. official `topic` tag, multi-tag shared stem, or launch/promo suffix)
 * without relying on any hardcoded brand list.
 */
export function extractOffTitleTagClusters(
  title: string,
  desc: string | undefined,
  tags: VideoTag[] | undefined,
  comments?: CommentItem[],
): OffTitleTagCluster[] {
  if (!tags || tags.length === 0) return [];

  const titleDescNorm = normalizeText(`${title} ${desc ?? ''}`);
  const commercialCommentTexts = (comments ?? [])
    .filter((c) => COMMERCIAL_LINK_REGEX.test(c.content))
    .map((c) => normalizeText(c.content));

  const cleaned: Array<{
    raw: VideoTag;
    norm: string;
    stripped: string;
    hasCampaignSuffix: boolean;
    inCommercialComment: boolean;
  }> = [];

  for (const tag of tags) {
    const norm = normalizeText(tag.name);
    if (norm.length < 2) continue;
    if (titleDescNorm.includes(norm)) continue;

    const stripped = normalizeText(tag.name.replace(CAMPAIGN_SUFFIX_REGEX, ''));
    const hasCampaignSuffix = stripped.length >= 2 && stripped !== norm;
    if (hasCampaignSuffix && titleDescNorm.includes(stripped)) continue;

    const stemForCheck = hasCampaignSuffix ? stripped : norm;
    const inCommercialComment =
      !GENERIC_TWO_CHAR_WORDS.has(stemForCheck) &&
      commercialCommentTexts.some((txt) => txt.includes(norm) || (stemForCheck.length >= 2 && txt.includes(stemForCheck)));

    cleaned.push({
      raw: tag,
      norm,
      stripped: stemForCheck,
      hasCampaignSuffix,
      inCommercialComment,
    });
  }

  if (cleaned.length === 0) return [];

  // Discover shared root stems among off-title tags (length >= 3, or length === 2 when one tag extends it with a model/variant).
  const sharedPrefixes = new Set<string>();
  for (let i = 0; i < cleaned.length; i++) {
    for (let j = i + 1; j < cleaned.length; j++) {
      const cp = commonPrefix(cleaned[i].stripped, cleaned[j].stripped);
      const hasLongerVariant =
        cleaned[i].stripped.length > cp.length || cleaned[j].stripped.length > cp.length;
      if (
        cp.length >= 2 &&
        !GENERIC_TWO_CHAR_WORDS.has(cp) &&
        !titleDescNorm.includes(cp) &&
        (cp.length >= 3 || hasLongerVariant)
      ) {
        sharedPrefixes.add(cp);
      }
    }
  }
  const sortedPrefixes = Array.from(sharedPrefixes).sort((a, b) => a.length - b.length);

  const clusterMap = new Map<string, OffTitleTagCluster>();
  for (const item of cleaned) {
    // Prefer shortest shared prefix that matches this tag so brand + model variants collapse into one cluster.
    let stem =
      sortedPrefixes.find((p) => item.stripped.startsWith(p) || item.norm.startsWith(p)) ??
      item.stripped;

    if (stem.length < 2 || GENERIC_TWO_CHAR_WORDS.has(stem)) continue;
    const isSharedTwoChar = stem.length === 2 && sharedPrefixes.has(stem);
    if (
      stem.length === 2 &&
      !isSharedTwoChar &&
      !item.hasCampaignSuffix &&
      !item.inCommercialComment &&
      item.raw.type !== 'topic'
    ) {
      continue;
    }
    if (titleDescNorm.includes(stem)) continue;

    const existing = clusterMap.get(stem);
    if (existing) {
      existing.tags.push(item.raw);
      existing.hasTopicTag = existing.hasTopicTag || item.raw.type === 'topic';
      existing.hasCampaignSuffix = existing.hasCampaignSuffix || item.hasCampaignSuffix;
      existing.hasCommercialCommentLink =
        existing.hasCommercialCommentLink || item.inCommercialComment;
      if (item.norm.length >= 3 && !existing.matchTerms.includes(item.norm)) {
        existing.matchTerms.push(item.norm);
      }
    } else {
      const matchTerms = buildMatchTerms(stem);
      if (item.norm.length >= 3 && !matchTerms.includes(item.norm)) {
        matchTerms.push(item.norm);
      }
      clusterMap.set(stem, {
        stem,
        tags: [item.raw],
        matchTerms,
        hasTopicTag: item.raw.type === 'topic',
        hasCampaignSuffix: item.hasCampaignSuffix,
        hasCommercialCommentLink: item.inCommercialComment,
      });
    }
  }

  // Filter out single plain chapter tags that carry neither topic/campaign structure, commercial comment links, nor multi-tag clustering.
  return Array.from(clusterMap.values()).filter(
    (cluster) =>
      cluster.hasTopicTag ||
      cluster.hasCampaignSuffix ||
      cluster.hasCommercialCommentLink ||
      cluster.tags.length >= 2,
  );
}

function findClusterIslands(
  cluster: OffTitleTagCluster,
  subtitles: SubtitleCue[],
  duration: number,
  onnxProbs?: ArrayLike<number>,
): SubtitleIsland[] {
  if (subtitles.length < 4) return [];

  const hitIndices: number[] = [];
  for (let i = 0; i < subtitles.length; i++) {
    const normCue = normalizeText(subtitles[i].content);
    if (!normCue) continue;
    if (cluster.matchTerms.some((term) => normCue.includes(term))) {
      hitIndices.push(i);
    }
  }

  if (hitIndices.length < 2) return [];

  // Group hits into localized temporal islands (max gap 75s between hits in the same ad read).
  const rawIslands: number[][] = [];
  let currentGroup: number[] = [hitIndices[0]];
  for (let k = 1; k < hitIndices.length; k++) {
    const prevIdx = currentGroup[currentGroup.length - 1];
    const nextIdx = hitIndices[k];
    if (subtitles[nextIdx].from - subtitles[prevIdx].to <= 75) {
      currentGroup.push(nextIdx);
    } else {
      rawIslands.push(currentGroup);
      currentGroup = [nextIdx];
    }
  }
  rawIslands.push(currentGroup);

  const islands: SubtitleIsland[] = [];
  for (const group of rawIslands) {
    const startIdx = group[0];
    let endIdx = group[group.length - 1];

    // Expand tail conservatively for wrap-up sentences right after the final entity mention.
    const lastHitEnd = subtitles[endIdx].to;
    for (let j = endIdx + 1; j < subtitles.length; j++) {
      const cue = subtitles[j];
      const dt = cue.from - lastHitEnd;
      if (dt > 24) break;
      if (RETURN_TO_CONTENT_REGEX.test(cue.content.trim())) break;

      const hasOnnx = Boolean(onnxProbs && onnxProbs.length === subtitles.length);
      const prob = hasOnnx ? onnxProbs![j] : 0;
      const isPromoTail = SUBTITLE_PROMO_CONTEXT_REGEX.test(cue.content);
      const shortFastTail = !hasOnnx && dt <= 8 && cue.to - cue.from <= 6;
      if (prob >= 0.08 || isPromoTail || shortFastTail) {
        endIdx = j;
      } else {
        break;
      }
    }

    const start = Math.max(0, subtitles[startIdx].from - 0.5);
    const end = Math.min(duration > 0 ? duration : subtitles[endIdx].to, subtitles[endIdx].to + 0.5);
    const segLen = end - start;
    if (segLen < 10 || segLen > 320) continue;

    islands.push({ startIdx, endIdx, start, end, hitIndices: group });
  }

  if (islands.length === 0) return [];

  // Locality guard: reject if the entity spans > 35% of a >= 3-minute video (main topic, not an insert).
  const totalDur = islands.reduce((acc, item) => acc + (item.end - item.start), 0);
  if (duration >= 180 && totalDur / duration > 0.35) {
    return [];
  }

  return islands;
}

function computeBaselineProb(
  subtitles: SubtitleCue[],
  islands: SubtitleIsland[],
  onnxProbs?: ArrayLike<number>,
): number {
  if (!onnxProbs || onnxProbs.length !== subtitles.length || subtitles.length === 0) return 0;
  const outside: number[] = [];
  for (let i = 0; i < subtitles.length; i++) {
    const inside = islands.some((isl) => i >= isl.startIdx && i <= isl.endIdx);
    if (!inside) outside.push(onnxProbs[i]);
  }
  if (outside.length === 0) return 0;
  outside.sort((a, b) => a - b);
  return outside[Math.floor(outside.length * 0.75)] ?? 0;
}

/**
 * Detects soft sponsor segments (especially CTA-free game/brand integrations) by
 * cross-validating off-title video tag clusters against localized subtitle islands,
 * viewer danmaku reactions, and relative ONNX neural probability elevation.
 */
export function detectTagIslandSegments(params: {
  video: VideoContext;
  subtitles: SubtitleCue[];
  danmaku?: DanmakuItem[];
  comments?: CommentItem[];
  onnxProbs?: ArrayLike<number>;
  enableDanmaku?: boolean;
  enableComments?: boolean;
}): AdSegment[] {
  const {
    video,
    subtitles,
    danmaku = [],
    comments = [],
    onnxProbs,
    enableDanmaku = true,
    enableComments = true,
  } = params;
  if (!video.tags || video.tags.length === 0 || subtitles.length < 4) return [];

  const clusters = extractOffTitleTagClusters(
    video.title,
    video.desc,
    video.tags,
    enableComments ? comments : undefined,
  );
  if (clusters.length === 0) return [];

  const detected: AdSegment[] = [];

  for (const cluster of clusters) {
    const islands = findClusterIslands(cluster, subtitles, video.duration, onnxProbs);
    if (islands.length === 0) continue;

    const baselineProb = computeBaselineProb(subtitles, islands, onnxProbs);

    interface IslandEvidence {
      island: SubtitleIsland;
      dmEntityHits: number;
      dmAdHits: number;
      onnxPeak: number;
      onnxElevatedCount: number;
      promoCueCount: number;
      strongIndependent: boolean;
      commercialLinkOnly: boolean;
      weakSignalHint: boolean;
      confidence: number;
      reasons: string[];
    }

    const evaluated: IslandEvidence[] = islands.map((island) => {
      let dmEntityHits = 0;
      let dmAdHits = 0;
      if (enableDanmaku && danmaku.length > 0) {
        const dmStart = island.start - 35;
        const dmEnd = island.end + 25;
        for (const item of danmaku) {
          if (item.time < dmStart) continue;
          if (item.time > dmEnd) break;
          const normDm = normalizeText(item.text);
          if (cluster.matchTerms.some((term) => normDm.includes(term))) {
            dmEntityHits++;
          }
          if (DANMAKU_SPONSOR_REACTION_REGEX.test(item.text)) {
            dmAdHits++;
          }
        }
      }

      let onnxPeak = 0;
      let onnxElevatedCount = 0;
      if (onnxProbs && onnxProbs.length === subtitles.length) {
        const elevFloor = Math.max(0.12, baselineProb * 5);
        for (let i = island.startIdx; i <= island.endIdx; i++) {
          const p = onnxProbs[i];
          if (p > onnxPeak) onnxPeak = p;
          if (p >= elevFloor) onnxElevatedCount++;
        }
      }

      let promoCueCount = 0;
      for (let i = island.startIdx; i <= island.endIdx; i++) {
        if (SUBTITLE_PROMO_CONTEXT_REGEX.test(subtitles[i].content)) {
          promoCueCount++;
        }
      }

      const strongDanmaku = dmEntityHits >= 3 && dmAdHits >= 2;
      const strongOnnxResonance =
        onnxPeak >= 0.25 && onnxElevatedCount >= 3 && baselineProb <= 0.05;
      const strongCampaignPromo =
        (cluster.hasTopicTag || cluster.tags.length >= 2) &&
        cluster.hasCampaignSuffix &&
        (promoCueCount >= 2 || (promoCueCount >= 1 && onnxPeak >= 0.08));
      const strongIndependent = strongDanmaku || strongOnnxResonance || strongCampaignPromo;
      const hasCommercialLink = cluster.hasCommercialCommentLink && island.hitIndices.length >= 2;
      const commercialLinkOnly = !strongIndependent && hasCommercialLink;
      const weakSignalHint =
        !strongIndependent &&
        !commercialLinkOnly &&
        ((onnxPeak >= 0.12 && onnxElevatedCount >= 2 && baselineProb <= 0.05) ||
          (dmEntityHits >= 2 && dmAdHits >= 1));

      const reasons: string[] = [`非标题标签孤岛(${cluster.stem}×${island.hitIndices.length})`];
      let confidence = strongIndependent ? 0.72 : 0.64;
      if (strongIndependent) {
        if (cluster.hasTopicTag) confidence += 0.04;
        if (cluster.hasCampaignSuffix) confidence += 0.04;
        if (hasCommercialLink) {
          confidence += 0.08;
          reasons.push('评论带货蓝链印证');
        }
        if (strongDanmaku) {
          confidence += 0.1;
          reasons.push(`弹幕印证(${dmEntityHits}提及/${dmAdHits}商单反应)`);
        }
        if (strongOnnxResonance) {
          confidence += 0.1;
          reasons.push(`AI共振(峰值${Math.round(onnxPeak * 100)}%)`);
        } else if (onnxPeak >= 0.08) {
          confidence += 0.04;
        }
        if (promoCueCount >= 1) {
          confidence += 0.04;
          reasons.push(`推广语境(${promoCueCount}句)`);
        }
      } else {
        if (commercialLinkOnly) {
          confidence += 0.06;
          reasons.push('评论带货蓝链(仅标记，不自动跳过)');
        } else if (weakSignalHint) {
          confidence += 0.04;
          reasons.push(
            onnxPeak >= 0.12
              ? `弱AI共振(峰值${Math.round(onnxPeak * 100)}%，仅标记)`
              : `弱弹幕反应(${dmEntityHits}提及/${dmAdHits}商单，仅标记)`,
          );
        }
        if (promoCueCount >= 1) {
          confidence += 0.03;
          reasons.push(`推广语境(${promoCueCount}句)`);
        }
      }

      return {
        island,
        dmEntityHits,
        dmAdHits,
        onnxPeak,
        onnxElevatedCount,
        promoCueCount,
        strongIndependent,
        commercialLinkOnly,
        weakSignalHint,
        confidence: Math.min(strongIndependent ? 0.95 : 0.74, Number(confidence.toFixed(2))),
        reasons,
      };
    });

    const clusterHasStrongSkip = evaluated.some((e) => e.strongIndependent);
    const clusterHasHint = evaluated.some((e) => e.commercialLinkOnly || e.weakSignalHint);
    if (!clusterHasStrongSkip && !clusterHasHint) continue;

    for (let idx = 0; idx < evaluated.length; idx++) {
      const ev = evaluated[idx];
      // Sibling island of an already-corroborated sponsor tag cluster is accepted if it has >= 2 hits
      // and either promo context, elevated ONNX, or danmaku reaction.
      const siblingValid =
        ev.island.hitIndices.length >= 2 &&
        (ev.promoCueCount >= 1 || ev.onnxPeak >= 0.08 || ev.dmAdHits >= 1);

      let action: 'skip' | 'mark';
      let finalConfidence: number;
      if (ev.strongIndependent) {
        action = 'skip';
        finalConfidence = ev.confidence;
      } else if (clusterHasStrongSkip && siblingValid) {
        action = 'skip';
        finalConfidence = Math.min(0.86, Math.max(0.78, ev.confidence));
      } else if (ev.commercialLinkOnly || ev.weakSignalHint) {
        action = 'mark';
        finalConfidence = ev.confidence;
      } else {
        continue;
      }

      detected.push({
        id: `tag-island-${cluster.stem}-${idx}-${Math.round(ev.island.start)}`,
        start: Number(ev.island.start.toFixed(1)),
        end: Number(ev.island.end.toFixed(1)),
        confidence: Number(finalConfidence.toFixed(2)),
        source: 'tag-island',
        reason: ev.reasons.join(' + '),
        category: 'sponsor',
        action,
      });
    }
  }

  return detected.sort((a, b) => a.start - b.start);
}
