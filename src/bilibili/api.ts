import type { CommentItem, DanmakuItem, SubtitleCue, VideoContext } from '../types/index.ts';
import { encWbi, extractKeyFromUrl, type WbiKeys } from './wbi.ts';

let cachedWbiKeys: WbiKeys | null = null;
const WBI_CACHE_TTL_MS = 30 * 60 * 1000;

export function parseBvidFromUrl(urlStr: string): { bvid: string; page: number } | null {
  try {
    const url = new URL(urlStr);
    const match = url.pathname.match(/\/video\/(BV[0-9A-Za-z]+)/i);
    const queryBvid = url.searchParams.get('bvid');
    const bvid = match?.[1] ?? (queryBvid && /^BV[0-9A-Za-z]+$/i.test(queryBvid) ? queryBvid : null);
    if (!bvid) return null;
    const rawP = Number.parseInt(url.searchParams.get('p') ?? '1', 10);
    const page = Number.isFinite(rawP) && rawP >= 1 ? rawP : 1;
    return { bvid, page };
  } catch {
    return null;
  }
}

export async function getWbiKeys(): Promise<WbiKeys> {
  if (cachedWbiKeys && Date.now() - cachedWbiKeys.fetchedAt < WBI_CACHE_TTL_MS) {
    return cachedWbiKeys;
  }

  const res = await fetch('https://api.bilibili.com/x/web-interface/nav', {
    credentials: 'include',
  });
  const json = (await res.json()) as {
    data?: { wbi_img?: { img_url?: string; sub_url?: string } };
  };
  const imgUrl = json.data?.wbi_img?.img_url;
  const subUrl = json.data?.wbi_img?.sub_url;
  if (!imgUrl || !subUrl) {
    throw new Error('无法获取 B站 WBI 密钥');
  }

  cachedWbiKeys = {
    imgKey: extractKeyFromUrl(imgUrl),
    subKey: extractKeyFromUrl(subUrl),
    fetchedAt: Date.now(),
  };
  return cachedWbiKeys;
}

export async function fetchVideoContext(bvid: string, page = 1): Promise<VideoContext> {
  const res = await fetch(
    `https://api.bilibili.com/x/web-interface/view?bvid=${encodeURIComponent(bvid)}`,
    { credentials: 'include' },
  );
  const json = (await res.json()) as {
    code: number;
    message?: string;
    data?: {
      bvid: string;
      aid: number;
      cid: number;
      title: string;
      duration: number;
      pages?: Array<{ cid: number; page: number; duration: number; part: string }>;
    };
  };

  if (json.code !== 0 || !json.data) {
    throw new Error(`获取视频信息失败: ${json.message ?? json.code}`);
  }

  const pageItem = json.data.pages?.find((p) => p.page === page) ?? json.data.pages?.[0];
  return {
    bvid: json.data.bvid,
    aid: json.data.aid,
    cid: pageItem?.cid ?? json.data.cid,
    title: json.data.title,
    duration: pageItem?.duration ?? json.data.duration,
    page,
  };
}

interface PlayerSubtitleMeta {
  lan: string;
  lan_doc: string;
  subtitle_url: string;
}

export async function fetchSubtitles(bvid: string, cid: number): Promise<SubtitleCue[]> {
  try {
    const keys = await getWbiKeys();
    const signedQuery = encWbi({ bvid, cid }, keys.imgKey, keys.subKey);
    const res = await fetch(`https://api.bilibili.com/x/player/wbi/v2?${signedQuery}`, {
      credentials: 'include',
    });
    const json = (await res.json()) as {
      code: number;
      data?: {
        subtitle?: {
          subtitles?: PlayerSubtitleMeta[];
        };
      };
    };

    const list = json.data?.subtitle?.subtitles ?? [];
    if (list.length === 0) return [];

    // Prefer Chinese human subtitles, then AI Chinese subtitles, then any subtitle.
    const preferred =
      list.find((s) => s.lan === 'zh-CN' && s.subtitle_url) ??
      list.find((s) => s.lan === 'ai-zh' && s.subtitle_url) ??
      list.find((s) => s.lan.startsWith('zh') && s.subtitle_url) ??
      list.find((s) => Boolean(s.subtitle_url));

    if (!preferred?.subtitle_url) return [];

    const subUrl = preferred.subtitle_url.startsWith('//')
      ? `https:${preferred.subtitle_url}`
      : preferred.subtitle_url;

    const subRes = await fetch(subUrl);
    const subJson = (await subRes.json()) as {
      body?: Array<{ from: number; to: number; content: string }>;
    };

    return (subJson.body ?? [])
      .filter((item) => typeof item.content === 'string' && item.content.trim().length > 0)
      .map((item) => ({
        from: Number(item.from) || 0,
        to: Number(item.to) || Number(item.from) || 0,
        content: item.content.trim(),
      }))
      .sort((a, b) => a.from - b.from);
  } catch (err) {
    console.warn('[BiliSkip] 获取字幕失败:', err);
    return [];
  }
}

export function parseDanmakuXml(xmlText: string): DanmakuItem[] {
  const items: DanmakuItem[] = [];
  const regex = /<d\s+p="([^"]+)">([\s\S]*?)<\/d>/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(xmlText)) !== null) {
    const attrs = match[1].split(',');
    const time = Number.parseFloat(attrs[0]);
    if (!Number.isFinite(time) || time < 0) continue;
    const text = decodeXmlEntities(match[2]).trim();
    if (!text) continue;
    items.push({ time, text });
  }
  items.sort((a, b) => a.time - b.time);
  return items;
}

function decodeXmlEntities(str: string): string {
  return str
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
}

export async function fetchDanmaku(cid: number): Promise<DanmakuItem[]> {
  try {
    const res = await fetch(`https://comment.bilibili.com/${cid}.xml`);
    if (!res.ok) return [];
    const xml = await res.text();
    return parseDanmakuXml(xml);
  } catch (err) {
    console.warn('[BiliSkip] 获取弹幕失败:', err);
    return [];
  }
}

export async function fetchTopComments(aid: number): Promise<CommentItem[]> {
  try {
    const keys = await getWbiKeys();
    const signedQuery = encWbi(
      { oid: aid, type: 1, mode: 3, pagination_str: JSON.stringify({ offset: '' }) },
      keys.imgKey,
      keys.subKey,
    );
    const res = await fetch(`https://api.bilibili.com/x/v2/reply/wbi/main?${signedQuery}`, {
      credentials: 'include',
    });
    const json = (await res.json()) as {
      code: number;
      data?: {
        top_replies?: Array<{ rpid_str?: string; like?: number; content?: { message?: string } }>;
        replies?: Array<{ rpid_str?: string; like?: number; content?: { message?: string } }>;
      };
    };

    if (json.code !== 0 || !json.data) return [];
    const raw = [...(json.data.top_replies ?? []), ...(json.data.replies ?? [])];
    return raw
      .map((item) => ({
        rpid: String(item.rpid_str ?? ''),
        like: Number(item.like ?? 0),
        content: String(item.content?.message ?? '').trim(),
      }))
      .filter((c) => c.content.length > 0);
  } catch (err) {
    console.warn('[BiliSkip] 获取评论失败:', err);
    return [];
  }
}

export async function checkLoginStatus(): Promise<{ loggedIn: boolean; uname?: string }> {
  try {
    const res = await fetch('https://api.bilibili.com/x/web-interface/nav', {
      credentials: 'include',
    });
    const json = (await res.json()) as {
      code: number;
      data?: { isLogin?: boolean; uname?: string };
    };
    return {
      loggedIn: Boolean(json.data?.isLogin),
      uname: json.data?.uname,
    };
  } catch {
    return { loggedIn: false };
  }
}

/**
 * Discovers candidate BV IDs from Bilibili popular feed & partition rankings.
 */
export async function discoverPopularBvids(maxPages = 6): Promise<string[]> {
  const found: string[] = [];
  const seen = new Set<string>();

  for (let pn = 1; pn <= maxPages; pn++) {
    try {
      const res = await fetch(
        `https://api.bilibili.com/x/web-interface/popular?ps=40&pn=${pn}`,
        { credentials: 'include' },
      );
      const json = (await res.json()) as {
        data?: { list?: Array<{ bvid?: string; duration?: number }> };
      };
      const items = json.data?.list ?? [];
      if (items.length === 0) break;
      for (const item of items) {
        const dur = Number(item.duration ?? 0);
        if (item.bvid && !seen.has(item.bvid) && dur >= 120 && dur <= 3600) {
          seen.add(item.bvid);
          found.push(item.bvid);
        }
      }
    } catch {
      break;
    }
  }

  // Partition rankings rich in narrated content & sponsor reads
  const rids = [0, 36, 188, 181, 4, 160, 211, 223];
  for (const rid of rids) {
    try {
      const res = await fetch(
        `https://api.bilibili.com/x/web-interface/ranking/v2?rid=${rid}&type=all`,
        { credentials: 'include' },
      );
      const json = (await res.json()) as {
        data?: { list?: Array<{ bvid?: string; duration?: number }> };
      };
      for (const item of json.data?.list ?? []) {
        const dur = Number(item.duration ?? 0);
        if (item.bvid && !seen.has(item.bvid) && dur >= 120 && dur <= 3600) {
          seen.add(item.bvid);
          found.push(item.bvid);
        }
      }
    } catch {
      continue;
    }
  }

  return found;
}

/**
 * Discovers recent videos from a specific UP主 MID via WBI-signed space API.
 */
export async function discoverUpBvids(mid: number, maxPages = 3): Promise<string[]> {
  const found: string[] = [];
  try {
    const keys = await getWbiKeys();
    for (let pn = 1; pn <= maxPages; pn++) {
      const signed = encWbi({ mid, ps: 30, pn }, keys.imgKey, keys.subKey);
      const res = await fetch(
        `https://api.bilibili.com/x/space/wbi/arc/search?${signed}`,
        { credentials: 'include' },
      );
      const json = (await res.json()) as {
        code: number;
        data?: { list?: { vlist?: Array<{ bvid?: string }> } };
      };
      const vlist = json.data?.list?.vlist ?? [];
      if (vlist.length === 0) break;
      for (const v of vlist) {
        if (v.bvid) found.push(v.bvid);
      }
    }
  } catch (err) {
    console.warn(`[BiliSkip] 拉取 UP(${mid}) 视频失败:`, err);
  }
  return found;
}
