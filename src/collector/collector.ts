import {
  checkLoginStatus,
  discoverPopularBvids,
  discoverUpBvids,
  fetchDanmaku,
  fetchSubtitles,
  fetchTopComments,
  fetchVideoContext,
} from '../bilibili/api.ts';
import { formatTime } from '../bilibili/skip-controller.ts';
import {
  buildLabeledRow,
  evaluateTrainingLabel,
  fetchCommunityBsbSegments,
  parseCollectorInputs,
  parseSponsorTimesCsv,
  serializeDatasetJsonl,
  type CollectedDatasetRow,
} from './dataset-helper.ts';
import { clearAllSamples, deleteSample, getAllSamples, saveSample } from './storage.ts';

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

let isRunning = false;
let stopRequested = false;
let importedCsvMap = new Map<string, Array<[number, number]>>();
const logLines: string[] = [];

function appendLog(line: string): void {
  const ts = new Date().toTimeString().slice(0, 8);
  logLines.push(`[${ts}] ${line}`);
  if (logLines.length > 250) logLines.shift();
  const box = $<HTMLPreElement>('log-box');
  box.textContent = logLines.join('\n');
  box.scrollTop = box.scrollHeight;
}

function setProgress(pct: number, text: string): void {
  $<HTMLDivElement>('progress-fill').style.width = `${Math.max(0, Math.min(100, pct))}%`;
  $<HTMLDivElement>('progress-text').textContent = text;
}

async function renderDashboard(): Promise<CollectedDatasetRow[]> {
  const rows = await getAllSamples();
  const posRows = rows.filter((r) => r.sponsor_ranges.length > 0);
  const negRows = rows.filter((r) => r.sponsor_ranges.length === 0);
  const totalCues = rows.reduce((sum, r) => sum + r.cues.length, 0);

  $<HTMLDivElement>('stat-total').textContent = String(rows.length);
  $<HTMLDivElement>('stat-pos').textContent = String(posRows.length);
  $<HTMLDivElement>('stat-neg').textContent = String(negRows.length);
  $<HTMLDivElement>('stat-cues').textContent = totalCues.toLocaleString();

  const tbody = $<HTMLTableSectionElement>('samples-tbody');
  tbody.innerHTML = '';

  for (const row of rows.slice(0, 100)) {
    const tr = document.createElement('tr');

    const tdBv = document.createElement('td');
    const link = document.createElement('a');
    link.href = `https://www.bilibili.com/video/${row.id}/`;
    link.target = '_blank';
    link.rel = 'noreferrer';
    link.textContent = row.id;
    tdBv.appendChild(link);

    const tdTitle = document.createElement('td');
    tdTitle.textContent = row.title.slice(0, 40);
    tdTitle.title = row.title;

    const tdType = document.createElement('td');
    const tag = document.createElement('span');
    const isPos = row.sponsor_ranges.length > 0;
    tag.className = isPos ? 'tag tag--pos' : 'tag tag--neg';
    tag.textContent = isPos ? '恰饭' : '纯净';
    tdType.appendChild(tag);

    const tdRange = document.createElement('td');
    tdRange.textContent = isPos
      ? row.sponsor_ranges.map(([s, e]) => `${formatTime(s)}-${formatTime(e)}`).join(', ')
      : '-';

    const tdCues = document.createElement('td');
    const adCueCnt = row.labels.reduce((a, b) => a + b, 0);
    tdCues.textContent = isPos ? `${row.cues.length} (广:${adCueCnt})` : String(row.cues.length);

    const tdSrc = document.createElement('td');
    tdSrc.textContent = row.label_source;

    const tdAct = document.createElement('td');
    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'btn btn--ghost btn--mini';
    delBtn.textContent = '删除';
    delBtn.addEventListener('click', async () => {
      await deleteSample(row.id);
      await renderDashboard();
    });
    tdAct.appendChild(delBtn);

    tr.append(tdBv, tdTitle, tdType, tdRange, tdCues, tdSrc, tdAct);
    tbody.appendChild(tr);
  }

  return rows;
}

async function runCollection(): Promise<void> {
  if (isRunning) return;
  isRunning = true;
  stopRequested = false;

  const btnStart = $<HTMLButtonElement>('btn-start');
  const btnStop = $<HTMLButtonElement>('btn-stop');
  btnStart.disabled = true;
  btnStop.disabled = false;

  try {
    const login = await checkLoginStatus();
    if (!login.loggedIn) {
      appendLog('⚠️ 当前 Chrome 未登录 B站，无法拉取 AI 字幕！请先在任意标签页登录 bilibili.com 后重试。');
      return;
    }

    const useAuto = $<HTMLInputElement>('chk-auto').checked;
    const useBsb = $<HTMLInputElement>('chk-bsb').checked;
    const bsbUrl = useBsb ? $<HTMLInputElement>('inp-bsb-url').value.trim() : '';
    const target = Math.max(5, Number.parseInt($<HTMLInputElement>('inp-target').value || '150', 10));
    const negPct = Math.min(50, Math.max(0, Number.parseInt($<HTMLInputElement>('inp-neg-pct').value || '30', 10)));
    const delayMs = Math.max(500, Number.parseInt($<HTMLInputElement>('inp-delay').value || '900', 10));
    const customRaw = $<HTMLTextAreaElement>('inp-custom').value;

    const existingRows = await getAllSamples();
    const existingIds = new Set(existingRows.map((r) => r.id));

    const candidates: string[] = [];
    const seen = new Set<string>(existingIds);
    const pushCandidate = (bv: string) => {
      if (!seen.has(bv)) {
        seen.add(bv);
        candidates.push(bv);
      }
    };

    // 1. Imported CSV BV IDs first (highest precision!)
    for (const bv of importedCsvMap.keys()) {
      pushCandidate(bv);
    }

    // 2. User-pasted BV IDs & UP主 MIDs
    const parsed = parseCollectorInputs(customRaw);
    for (const bv of parsed.bvids) pushCandidate(bv);

    for (const mid of parsed.mids) {
      if (stopRequested) break;
      appendLog(`正在扫描 UP 主 (UID=${mid}) 的投稿列表（限采前 12 条防单一人群偏科）...`);
      const upBvs = (await discoverUpBvids(mid, 1)).slice(0, 12);
      for (const bv of upBvs) pushCandidate(bv);
      appendLog(`UP(${mid}) 加入候选 ${upBvs.length} 个投稿`);
      await sleep(450);
    }

    // 3. Auto-discover popular & partition rankings
    if (useAuto && !stopRequested) {
      appendLog('正在自动发现 B站热门及知识/科技/数码/影视/美食等分区视频...');
      const popBvs = await discoverPopularBvids(6);
      for (const bv of popBvs) pushCandidate(bv);
      appendLog(`自动发现候选题池共 ${candidates.length} 个未采集视频`);
    }

    if (candidates.length === 0) {
      appendLog('没有可采集的新视频候选，请勾选自动发现或填写 UP 主 UID / BV 号。');
      return;
    }

    const targetNeg = Math.round((target * negPct) / 100);
    const targetPos = Math.max(1, target - targetNeg);
    let gotPos = 0;
    let gotNeg = 0;

    appendLog(`开始采集：本次目标 恰饭=${targetPos} 条，纯净=${targetNeg} 条（间隔 ${delayMs}ms）`);

    for (let i = 0; i < candidates.length; i++) {
      if (stopRequested) {
        appendLog('已手动停止采集（已采集的样本已自动保存在本地）。');
        break;
      }
      if (gotPos >= targetPos && gotNeg >= targetNeg) {
        appendLog('🎉 已达到本次采集目标！');
        break;
      }

      const bvid = candidates[i];
      const pct = ((gotPos + gotNeg) / target) * 100;
      setProgress(
        pct,
        `扫描进度 ${i + 1}/${candidates.length} · 已入库 恰饭 ${gotPos}/${targetPos} · 纯净 ${gotNeg}/${targetNeg}`,
      );

      try {
        const video = await fetchVideoContext(bvid, 1);
        const importedRanges = importedCsvMap.get(bvid);
        const bsbRanges =
          !importedRanges && bsbUrl
            ? await fetchCommunityBsbSegments(video.bvid, video.cid, bsbUrl)
            : [];

        const hasTrustedSponsor =
          (importedRanges && importedRanges.length > 0) || bsbRanges.length > 0;

        // If we already hit our positive quota AND this video is a known sponsor, skip subtitle fetch.
        if (hasTrustedSponsor && gotPos >= targetPos) {
          await sleep(Math.min(400, delayMs));
          continue;
        }

        // Only fetch danmaku & comments when we don't already have trusted human labels.
        const [subtitles, danmaku, comments] = await Promise.all([
          fetchSubtitles(video.bvid, video.cid),
          hasTrustedSponsor ? Promise.resolve([]) : fetchDanmaku(video.cid),
          hasTrustedSponsor ? Promise.resolve([]) : fetchTopComments(video.aid),
        ]);

        if (subtitles.length < 8) {
          appendLog(`跳过 ${bvid}：无可用中文 AI/CC 字幕`);
          await sleep(delayMs);
          continue;
        }

        const evalRes = evaluateTrainingLabel({
          subtitles,
          danmaku,
          comments,
          duration: video.duration,
          importedRanges,
          bsbRanges,
        });

        if (evalRes.kind === 'ambiguous') {
          appendLog(`跳过 ${bvid}：${evalRes.reason}`);
          await sleep(delayMs);
          continue;
        }

        if (evalRes.kind === 'sponsor' && gotPos >= targetPos) {
          await sleep(Math.min(350, delayMs));
          continue;
        }
        if (evalRes.kind === 'clean' && gotNeg >= targetNeg) {
          await sleep(Math.min(350, delayMs));
          continue;
        }

        const row = buildLabeledRow({
          bvid: video.bvid,
          title: video.title,
          duration: video.duration,
          cues: subtitles,
          ranges: evalRes.ranges,
          source: evalRes.source,
        });

        if (!row) {
          appendLog(`跳过 ${bvid}：标注区间内未对齐到足够字幕句`);
          await sleep(delayMs);
          continue;
        }

        await saveSample(row);
        if (evalRes.kind === 'sponsor') {
          gotPos++;
          const rStr = evalRes.ranges.map(([s, e]) => `${formatTime(s)}-${formatTime(e)}`).join(', ');
          appendLog(`✅ [恰饭 ${gotPos}/${targetPos}] ${bvid} (${rStr}) · 字幕${row.cues.length}句 · ${video.title.slice(0, 26)}`);
        } else {
          gotNeg++;
          appendLog(`✅ [纯净 ${gotNeg}/${targetNeg}] ${bvid} · 字幕${row.cues.length}句 · ${video.title.slice(0, 26)}`);
        }

        await renderDashboard();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        appendLog(`⚠️ ${bvid} 跳过: ${msg}`);
      }

      await sleep(delayMs);
    }

    setProgress(
      ((gotPos + gotNeg) / target) * 100,
      `采集结束 · 本次新增 恰饭 ${gotPos} 条 + 纯净 ${gotNeg} 条`,
    );
  } finally {
    isRunning = false;
    btnStart.disabled = false;
    btnStop.disabled = true;
  }
}

async function init(): Promise<void> {
  const login = await checkLoginStatus();
  const badge = $<HTMLDivElement>('login-badge');
  if (login.loggedIn) {
    badge.className = 'badge badge--ok';
    badge.textContent = `已复用 Chrome B站登录态：${login.uname ?? '已登录'}`;
  } else {
    badge.className = 'badge badge--warn';
    badge.textContent = '未检测到 B站登录态，请先登录 bilibili.com';
  }

  await renderDashboard();

  $<HTMLInputElement>('inp-csv').addEventListener('change', async (e) => {
    const file = (e.target as HTMLInputElement).files?.[0];
    if (!file) return;
    const text = await file.text();
    importedCsvMap = parseSponsorTimesCsv(text);
    $<HTMLSpanElement>('csv-status').textContent =
      `已加载 ${file.name}：共解析 ${importedCsvMap.size} 个带恰饭标注的 BV 号`;
    appendLog(`已导入 CSV 标注：${importedCsvMap.size} 个视频`);
  });

  $<HTMLButtonElement>('btn-fill-diverse').addEventListener('click', () => {
    // Curated cross-partition Bilibili creators (Tech/Digital/Science/Film/Food/Knowledge/Lifestyle)
    const diverseUids = [
      '946974',     // 影视飓风 (科技/数码/影像)
      '25876945',   // 极客湾 (硬件评测)
      '1532165',    // 差评君 (科技/商业)
      '254463269',  // 毕导 (科普/趣味)
      '37663924',   // 硬核的半佛仙人 (财经/商业)
      '72270557',   // 芳斯塔芙 (生物科普)
      '18202105',   // 绵羊料理 (美食)
      '525099502',  // 食贫道 (纪录片/人文)
      '927587',     // 木鱼水心 (影视解说)
      '19577966',   // 老师好我叫何同学 / 科技区
      '473837611',  // 硬件茶谈 (装机/数码)
      '10995238',   // 科技美学 (数码评测)
    ];
    $<HTMLTextAreaElement>('inp-custom').value = diverseUids.join('\n');
    appendLog(`已填入 ${diverseUids.length} 位跨分区 UP 主 UID（每位自动限采 12 条保持均衡）`);
  });

  $<HTMLButtonElement>('btn-start').addEventListener('click', () => {
    void runCollection();
  });

  $<HTMLButtonElement>('btn-stop').addEventListener('click', () => {
    stopRequested = true;
    appendLog('正在安全停止当前请求...');
  });

  $<HTMLButtonElement>('btn-export').addEventListener('click', async () => {
    const rows = await getAllSamples();
    if (rows.length === 0) {
      appendLog('还没有已采集的样本可导出。');
      return;
    }
    const jsonl = serializeDatasetJsonl(rows);
    const blob = new Blob([jsonl], { type: 'application/x-ndjson;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'bsb_dataset.jsonl';
    a.click();
    URL.revokeObjectURL(url);
    appendLog(`已导出 bsb_dataset.jsonl（共 ${rows.length} 条真实标注视频），放到 training/data/ 下即可微调！`);
  });

  $<HTMLButtonElement>('btn-clear').addEventListener('click', async () => {
    if (!window.confirm('确定清空本地已采集的全部训练样本吗？')) return;
    await clearAllSamples();
    await renderDashboard();
    appendLog('已清空本地已采样本。');
  });
}

void init();
