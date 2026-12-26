# 开发与模型训练文档

本文档面向开发者与进阶用户，说明 **B站跳恰饭 (BiliSkip)** 的源码构建、架构设计、端侧基准评测以及自定义模型微调流程。

---

## 1. 从源码构建与测试

要求：Node.js 22+（支持 `--experimental-strip-types` 与内置 `node:test`）。

```bash
git clone https://github.com/wsyzxjn/biliskip.git
cd biliskip
npm install
npm run build              # 构建 Chrome 扩展 -> dist/
npm run install:bililoader # 构建并安装 BiliLoader 插件 -> ~/.config/BiliLoader/plugins/biliskip
```

构建产物输出在 `dist/` 目录，可在 `chrome://extensions/` 中点击「加载已解压的扩展程序」选择 `dist/` 进行调试。

常用开发命令：

```bash
npm run typecheck         # TypeScript 严格类型检查
npm test                  # 运行全部单元测试（含真实 ONNX 推理、标签孤岛、缓存与取消队列测试）
npm run watch             # 监听源码变更自动重新构建 Chrome 扩展
npm run build:store       # 构建 Chrome Web Store 发布包（精简开发入口）
npm run build:bililoader  # 仅构建 BiliLoader 插件 -> dist-bililoader/
```

桌面端使用 [BiliLoader v0.1.0-beta.3 的插件接口](https://github.com/JoinChang/BiliLoader/blob/v0.1.0-beta.3/README.md#插件开发)。`manifest.json` 声明主进程、渲染进程入口和共享的 `defaults.json`。在 `onActivate` 中注册插件 IPC，播放器通过页面级 `ctx` 调用，设置页通过 `view.bind` 同步配置。每个播放器页面单独标识自己的分析任务，关闭页面或切换视频时只取消本页任务。

单窗口模式下，Electron 22 的播放器使用 BrowserView。插件为同一会话的播放器页面复用 BiliLoader 的预加载脚本。加载器已按会话注册脚本时无需额外注入。插件安装在 `<profile>/plugins/biliskip/`，配置、统计、缓存和下载的原生引擎保存在 `<profile>/data/biliskip/`。

---

## 2. 项目架构

```text
biliskip/
├── manifest.json                 # Chrome MV3 清单（Offscreen + wasm-unsafe-eval）
├── icons/                        # 扩展图标（16 / 48 / 128 / 512px 透明圆角 PNG）
├── models/
│   ├── sponsor-mmbert-q4.onnx    # 4-bit (block_size=32) MatMulNBits 长上下文 mmBERT 模型
│   ├── tokenizer.json            # 裁剪后的中英 B 站词表分词器
│   └── model-manifest.json       # 模型架构与滞回解码阈值配置
├── src/
│   ├── ai/
│   │   ├── engine.ts             # 多流融合调度器（启发式 + ONNX + 标签孤岛 + Chrome AI）
│   │   ├── fast-pass.ts          # 零 ONNX 依赖的 Phase 1 快速本地预标与片段合并
│   │   ├── onnx-adapter.ts       # 统一 ONNX 推理适配器（WebGPU / Native / WASM + 协作取消）
│   │   ├── webgpu-runtime.ts     # Chrome WebGPU (Asyncify) 探测与运行时加载
│   │   ├── worker-queue.ts       # 双端共享串行单飞队列与按窗口/标签页覆盖取消
│   │   ├── tokenizer.ts          # 零依赖纯 TS HfJsonTokenizer & WordPieceTokenizer
│   │   ├── heuristics.ts         # 零关键词弹幕时间回声校验 + 评论/字幕本地融合
│   │   ├── tag-island.ts         # 非标题标签孤岛交叉识别与分级降权（skip / mark）
│   │   └── chrome-ai.ts          # 可选 Chrome 内置 Gemini Nano 增强
│   ├── shared/
│   │   ├── meta.ts               # 双端共享灵敏度预设、来源/后端文案、统计与分级辅助
│   │   └── cache.ts              # 双端共享持久化 LRU 结果缓存（150 条 / 7 天 TTL）
│   ├── bilibili/                 # 可注入传输层的 B 站 API、WBI 签名、重复跳过状态机
│   ├── bililoader/               # BiliLoader 桌面插件外壳（主进程 IPC/Worker、单多窗口兼容、底栏观测面板）
│   ├── background/               # MV3 Service Worker（结果缓存 + 取消转发 + 15s 保活）
│   ├── offscreen/                # Offscreen Document + WebGPU/WASM 独立 Web Worker
│   ├── content/                  # SPA 路由监听、进度条标记、撤销 Toast、双阶段渐进渲染
│   ├── popup/                    # 极简主界面 + 折叠式开发者抽屉
│   └── collector/                # 免 Cookie 复用登录态的端侧训练数据采集台
├── training/                     # 词表裁剪、微调训练与 ONNX 导出脚本
├── scripts/                      # Chrome / BiliLoader 双端构建脚本与端到端基准评测脚本
└── tests/                        # 单元测试套件
```

### 检测管线说明

1. **双阶段渐进渲染（Instant Layer-1）**：打开视频拉取 `view/detail`（含标签与简介）、字幕、弹幕与热评后，先在 `< 20ms` 内运行本地多信号、零关键词「时间坐标-落点回声」与非标题标签孤岛预标，命中即立刻画出进度条标记并激活跳过。
2. **长上下文端侧神经网络（Layer-2）**：
   - 统一运行 4-bit 量化模型 `mmBERT-Sponsor-Sharp-Q4`（`34 MB`，`block_size=32` `MatMulNBits` + 4-bit 词表，连续 `1024-token` 上下文，自适应边界重居中，滞回阈值 `enter=0.70 / stay=0.68`）。
   - **Chrome 扩展**在 Offscreen Web Worker 中优先使用 `onnxruntime-web/webgpu`（GPU 硬件加速），无 WebGPU 或运行时异常时自动回退至 `onnxruntime-web/wasm`。
   - **BiliLoader 桌面插件**在 Electron 主进程 `worker_threads` 中优先使用单线程原生 `onnxruntime-node`，回退至 WASM；两端共用串行可取消队列与 7 天持久化 LRU 缓存。
3. **非标题标签孤岛交叉校验与分级动作（Layer-2.5）**：提取未出现在标题/简介中的活动话题或同源品牌词干标签，在字幕时间轴聚出局部孤岛并结合弹幕商单反应、ONNX 相对基线共振或推广语境防误杀；仅靠置顶带货蓝链或弱信号命中的片段降级为 `action: 'mark'`（浅黄斜纹仅提示，不自动跳过），避免误切融入正片的工具/产品演示。

---

## 3. 端到端离线评测基准

在 51 条严格视频级隔离的留出真实 B 站视频（30 条恰饭 + 21 条干净无标，含 21 位训练集未出现过的全新 UP 主）上运行完整生产管线 `analyzeVideoOnDevice`（模型：`mmBERT-Sponsor-Sharp-Q4`，`enter=0.70 / stay=0.68`）：

| 评测维度 | 恰饭召回（IoU ≥ 0.35） | 干净视频零误报 | 平均 IoU | 起 / 终点中位误差 | 平均误切正片 |
| --- | --- | --- | --- | --- | --- |
| 全量留出集（字幕 + 弹幕） | 28/30 (93.3%) | 19/21 (90.5%) | 0.824 | 2.1s / 0.7s | 4.3s |
| 冷启动新视频（0 弹幕 0 评论） | 28/30 (93.3%) | 20/21 (95.2%) | — | — | 3.7s |
| 全新未见过 UP 主（零样本盲测） | 12/13 (92.3%) | — | — | — | 6.5s |

**实测推理耗时（42 分钟长视频 / 1349 条字幕，Apple Silicon）**

- Chrome 扩展（WebGPU 热态）：**~5.0s**（对比旧纯 WASM 43–55s 提速 ~8.5–11×）
- BiliLoader 桌面插件（原生 `onnxruntime-node` 单线程）：**~11.0s**
- 持久化缓存重访：**0ms**

复现评测命令（需先在 `training/data/` 准备数据集与留出 ID 列表）：

```bash
node --experimental-strip-types scripts/eval_e2e_benchmark.ts
```

---

## 4. 采集数据与微调自定义模型

### 采集训练数据
打开扩展弹窗 → 展开底部 **「高级与开发者选项」** → 点击 **「打开训练数据采集台」**。采集台直接复用当前 Chrome 的 B 站登录态，结合社区标注与弹幕校验导出 `bsb_dataset.jsonl`，保存至 `training/data/bsb_dataset.jsonl`。

### 裁剪词表并微调导出 ONNX
支持 Apple Silicon MPS、NVIDIA CUDA 或 CPU（中国大陆环境可加 `--mirror` 使用镜像站）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r training/requirements.txt

# 1. 裁剪 mmBERT-small 多语言词表至中英 B 站高频子集
.venv/bin/python training/prune_mmbert.py --mirror

# 2. 开启 Boundary-Aware Loss（边界 ±15s 硬负样本 2.5x 惩罚）+ Short-Crop 短片增强微调
#    mmbert-small 默认导出 WebGPU 友好的 4-bit MatMulNBits (block_size=32) ONNX 至 models/
#    如需导出动态 INT8 可额外传 --quant int8
.venv/bin/python training/train_transformer_onnx.py \
  --preset mmbert-small \
  --local-model training/base_cache/mmbert-small-zh \
  --sharp-boundaries \
  --epochs 4

# 3. 重新打包 Chrome 扩展 / 安装 BiliLoader 插件
npm run build
npm run install:bililoader
```

更多训练细节可参考 [training/TRAINING_GUIDE.md](../training/TRAINING_GUIDE.md)。

---

## 5. 分端发布

BiliLoader 插件和 Chrome 扩展分别维护版本号。只更新一端时，只修改该端的版本文件，创建并推送该端的签名标签。两端的版本号可以相同，也可以不同。

| 发布目标 | 版本文件 | 正式版标签 | 发布内容 |
| --- | --- | --- | --- |
| [BiliLoader](../.github/workflows/release.yml) | `src/bililoader/manifest.json` | `vX.Y.Z` | 桌面 ZIP、各平台原生运行时，更新 GitHub Latest |
| [Chrome](../.github/workflows/release-chrome.yml) | `manifest.json`、`package.json` 和 `package-lock.json` 的项目版本 | `chrome-vX.Y.Z` | Chrome ZIP，提交 Chrome Web Store 审核，保留桌面版的 Latest 标记 |

BiliLoader 安装和检查更新时读取仓库的 Latest Release，并将标签与插件清单版本比对。因此桌面版保留 `vX.Y.Z` 标签，Chrome 使用单独的标签前缀。发布桌面插件时不会构建 Chrome ZIP 或调用商店 API。

两条工作流共用依赖安装、类型检查和单元测试。桌面版只打包 CPU 推理组件，校验插件 ZIP 的 50 MiB 限制和每个原生包的下载上限。Chrome 版校验商店包不含开发文件。手动运行任一工作流时默认只生成 Actions 构建产物。

桌面预发布标签应与插件清单完整匹配，例如清单版本 `0.5.0-beta.1` 对应 `v0.5.0-beta.1`。Chrome 预发布保留数字清单版本，例如 `0.5.0` 对应 `chrome-v0.5.0-beta.1`。预发布不会更新 Latest 或自动提交商店。

### 首次启用 Chrome Web Store 自动发布步骤

1. 在 Chrome Developer Dashboard 手动上传首个 ZIP（例如 `biliskip-v0.4.0-chrome.zip`），填写完商店资料、权限说明与隐私声明后取得扩展 ID（`CWS_EXTENSION_ID`）与发布者 ID（`CWS_PUBLISHER_ID`）。
2. 在 Google Cloud Console 启用 **Chrome Web Store API**，创建一个 Service Account 并下载 JSON 密钥；在 Chrome Developer Dashboard → **Account** 中将该 Service Account 邮箱添加为发布者权限账号。
3. 在 GitHub 仓库 **Settings → Secrets and variables → Actions** 中配置：
   - Variables（或 Secrets）：`CWS_EXTENSION_ID`、`CWS_PUBLISHER_ID`
   - Secret：`CWS_SERVICE_ACCOUNT_JSON`（完整的 Service Account JSON 内容）
4. 之后推送 Chrome 正式版标签时，CI 会上传并提交审核。也可以在 **Release BiliSkip for Chrome** 中勾选 `publish_cws`，选择 `default`（过审自动发布）、`staged`（过审暂存）或 `upload-only`（仅上传草稿）。未配置凭据时，标签构建会跳过商店提交并保留 GitHub Release。
