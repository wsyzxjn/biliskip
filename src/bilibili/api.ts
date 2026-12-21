import type { CommentItem, DanmakuItem, SubtitleCue, VideoContext } from '../types/index.ts';
import { encWbi, extractKeyFromUrl, type WbiKeys } from './wbi.ts';

const WBI_CACHE_TTL_MS = 30 * 60 * 1000;

export interface HttpResponseLike {
  ok: boolean;
  status: number;
  text: string;
}

export type HttpGetText = (
  url: string,
  options?: { withAuth?: boolean },
) => Promise<HttpResponseLike>;

export interface VideoContextQuery {
  bvid?: string;
  aid?: number;
  cid?: number;
  page?: number;
}

export interface VideoSignalsRequest extends VideoContextQuery {
  enableDanmaku: boolean;
  enableComments: boolean;
}

export interface VideoSignalsResponse {
  video: VideoContext;
  subtitles: SubtitleCue[];
  danmaku: DanmakuItem[];
  comments: CommentItem[];
}

export interface ApiLogger {
  info?: (msg: string) => void;
  warn?: (msg: string) => void;
}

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

interface PlayerSubtitleMeta {
  lan: string;
  lan_doc: string;
  subtitle_url: string;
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

const browserHttpGet: HttpGetText = async (url, options) => {
  const res = await fetch(url, options?.withAuth ? { credentials: 'include' } : undefined);
  return { ok: res.ok, status: res.status, text: await res.text() };
};

/**
 * Transport-agnostic Bilibili API client shared by Chrome extension (`fetch`)
 * and BiliLoader Electron main process (`electron.net.request`).
 */
export function createBilibiliApi(httpGet: HttpGetText = browserHttpGet, logger?: ApiLogger) {
  let cachedWbiKeys: WbiKeys | null = null;

  async function getJson<T>(url: string, withAuth = false): Promise<T> {
    const res = await httpGet(url, { withAuth });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${url}`);
    }
    return JSON.parse(res.text) as T;
  }

  async function getWbiKeys(): Promise<WbiKeys> {
    if (cachedWbiKeys && Date.now() - cachedWbiKeys.fetchedAt < WBI_CACHE_TTL_MS) {
      return cachedWbiKeys;
    }

    const json = await getJson<{
      data?: { wbi_img?: { img_url?: string; sub_url?: string } };
    }>('https://api.bilibili.com/x/web-interface/nav', true);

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

  async function fetchVideoContext(
    target: string | VideoContextQuery,
    pageArg = 1,
  ): Promise<VideoContext> {
    const req: VideoContextQuery =
      typeof target === 'string' ? { bvid: target, page: pageArg } : target;
    const query = req.bvid
      ? `bvid=${encodeURIComponent(req.bvid)}`
      : req.aid
        ? `aid=${encodeURIComponent(String(req.aid))}`
        : '';
    if (!query) {
      throw new Error('缺少视频 bvid 或 aid');
    }

    try {
      const detailJson = await getJson<{
        code: number;
        data?: {
          View?: {
            bvid: string;
            aid: number;
            cid: number;
            title: string;
            desc?: string;
            duration: number;
            pages?: Array<{ cid: number; page: number; duration: number; part: string }>;
          };
          Tags?: Array<{ tag_name?: string; tag_type?: string }>;
        };
      }>(`https://api.bilibili.com/x/web-interface/view/detail?${query}`, true);

      if (detailJson.code === 0 && detailJson.data?.View) {
        const view = detailJson.data.View;
        const pages = view.pages ?? [];
        const pageItem =
          (req.cid ? pages.find((p) => p.cid === req.cid) : undefined) ??
          (req.page ? pages.find((p) => p.page === req.page) : undefined) ??
          pages[0];
        const tags = (detailJson.data.Tags ?? [])
          .filter((t) => typeof t.tag_name === 'string' && t.tag_name.trim().length > 0)
          .map((t) => ({ name: t.tag_name!.trim(), type: t.tag_type }));
        return {
          bvid: view.bvid,
          aid: view.aid,
          cid: req.cid || pageItem?.cid || view.cid,
          title: view.title,
          desc: view.desc ?? '',
          tags,
          duration: pageItem?.duration ?? view.duration,
          page: pageItem?.page ?? req.page ?? 1,
        };
      }
    } catch {
      // Fall through to legacy view endpoint
    }

    const json = await getJson<{
      code: number;
      message?: string;
      data?: {
        bvid: string;
        aid: number;
        cid: number;
        title: string;
        desc?: string;
        duration: number;
        pages?: Array<{ cid: number; page: number; duration: number; part: string }>;
      };
    }>(`https://api.bilibili.com/x/web-interface/view?${query}`, true);

    if (json.code !== 0 || !json.data) {
      throw new Error(`获取视频信息失败: ${json.message ?? json.code}`);
    }

    const pages = json.data.pages ?? [];
    const pageItem =
      (req.cid ? pages.find((p) => p.cid === req.cid) : undefined) ??
      (req.page ? pages.find((p) => p.page === req.page) : undefined) ??
      pages[0];
    return {
      bvid: json.data.bvid,
      aid: json.data.aid,
      cid: req.cid || pageItem?.cid || json.data.cid,
      title: json.data.title,
      desc: json.data.desc ?? '',
      duration: pageItem?.duration ?? json.data.duration,
      page: pageItem?.page ?? req.page ?? 1,
    };
  }

  async function fetchSubtitles(bvid: string, cid: number, aid?: number): Promise<SubtitleCue[]> {
    try {
      const keys = await getWbiKeys();
      const params: Record<string, string | number> = aid ? { aid, bvid, cid } : { bvid, cid };
      const signedQuery = encWbi(params, keys.imgKey, keys.subKey);
      const json = await getJson<{
        code: number;
        data?: {
          login_mid?: number;
          subtitle?: {
            subtitles?: PlayerSubtitleMeta[];
          };
        };
      }>(`https://api.bilibili.com/x/player/wbi/v2?${signedQuery}`, true);

      const list = json.data?.subtitle?.subtitles ?? [];
      if (list.length === 0) {
        logger?.info?.(
          `字幕列表为空 (${bvid}/${cid}): code=${json.code}, login_mid=${json.data?.login_mid ?? 0}`,
        );
        return [];
      }

      const preferred =
        list.find((s) => s.lan === 'zh-CN' && s.subtitle_url) ??
        list.find((s) => s.lan === 'ai-zh' && s.subtitle_url) ??
        list.find((s) => s.lan.startsWith('zh') && s.subtitle_url) ??
        list.find((s) => Boolean(s.subtitle_url));

      if (!preferred?.subtitle_url) return [];

      const subUrl = preferred.subtitle_url.startsWith('//')
        ? `https:${preferred.subtitle_url}`
        : preferred.subtitle_url;

      const subJson = await getJson<{
        body?: Array<{ from: number; to: number; content: string }>;
      }>(subUrl, false);

      return (subJson.body ?? [])
        .filter((item) => typeof item.content === 'string' && item.content.trim().length > 0)
        .map((item) => ({
          from: Number(item.from) || 0,
          to: Number(item.to) || Number(item.from) || 0,
          content: item.content.trim(),
        }))
        .sort((a, b) => a.from - b.from);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (logger?.warn) logger.warn(`获取字幕失败: ${msg}`);
      else console.warn('[BiliSkip] 获取字幕失败:', err);
      return [];
    }
  }

  async function fetchDanmaku(cid: number): Promise<DanmakuItem[]> {
    try {
      const res = await httpGet(`https://comment.bilibili.com/${cid}.xml`, { withAuth: false });
      if (!res.ok) return [];
      return parseDanmakuXml(res.text);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (logger?.warn) logger.warn(`获取弹幕失败: ${msg}`);
      else console.warn('[BiliSkip] 获取弹幕失败:', err);
      return [];
    }
  }

  async function fetchTopComments(aid: number): Promise<CommentItem[]> {
    try {
      const keys = await getWbiKeys();
      const signedQuery = encWbi(
        { oid: aid, type: 1, mode: 3, pagination_str: JSON.stringify({ offset: '' }) },
        keys.imgKey,
        keys.subKey,
      );
      const json = await getJson<{
        code: number;
        data?: {
          top_replies?: Array<{ rpid_str?: string; like?: number; content?: { message?: string } }>;
          replies?: Array<{ rpid_str?: string; like?: number; content?: { message?: string } }>;
        };
      }>(`https://api.bilibili.com/x/v2/reply/wbi/main?${signedQuery}`, true);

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
      const msg = err instanceof Error ? err.message : String(err);
      if (logger?.warn) logger.warn(`获取评论失败: ${msg}`);
      else console.warn('[BiliSkip] 获取评论失败:', err);
      return [];
    }
  }

  async function fetchVideoSignals(req: VideoSignalsRequest): Promise<VideoSignalsResponse> {
    const video = await fetchVideoContext(req);
    const [subtitles, danmaku, comments] = await Promise.all([
      fetchSubtitles(video.bvid, video.cid, video.aid),
      req.enableDanmaku ? fetchDanmaku(video.cid) : Promise.resolve([]),
      req.enableComments ? fetchTopComments(video.aid) : Promise.resolve([]),
    ]);
    return { video, subtitles, danmaku, comments };
  }

  return {
    getWbiKeys,
    fetchVideoContext,
    fetchSubtitles,
    fetchDanmaku,
    fetchTopComments,
    fetchVideoSignals,
  };
}

const defaultApi = createBilibiliApi();

export const getWbiKeys = (): Promise<WbiKeys> => defaultApi.getWbiKeys();
export const fetchVideoContext = (bvid: string, page = 1): Promise<VideoContext> =>
  defaultApi.fetchVideoContext(bvid, page);
export const fetchSubtitles = (bvid: string, cid: number, aid?: number): Promise<SubtitleCue[]> =>
  defaultApi.fetchSubtitles(bvid, cid, aid);
export const fetchDanmaku = (cid: number): Promise<DanmakuItem[]> => defaultApi.fetchDanmaku(cid);
export const fetchTopComments = (aid: number): Promise<CommentItem[]> =>
  defaultApi.fetchTopComments(aid);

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
