<p align="center">
  <img src="icons/icon128.png" width="96" height="96" alt="B站跳恰饭 BiliSkip Logo" />
</p>

<h1 align="center">B站跳恰饭 · BiliSkip</h1>

<p align="center">
  <strong>纯端侧离线 AI · 实时识别并自动跳过 B 站商业恰饭片段</strong><br />
  无需后端服务器 · 无需 API Key · 无需他人提前投稿空降坐标 · 中国大陆 100% 离线可用
</p>

---

## 核心特性

- **100% 纯端侧神经网络推理（`onnxruntime-web` SIMD WASM）**
  - 内置基于 2025 **ModernBERT** 架构裁剪并微调的长上下文端侧模型 `mmBERT-Sponsor-Sharp-INT8`（53.7 MB `QUInt8` 逐通道量化，32.7K 中英 B 站高频词表，单次读取连续 `1024-token` 对话上下文）。
  - 通过 **Boundary-Aware Loss**（广告边缘 ±15s 硬负样本 `2.5×` 锐化）与 **Short-Crop** 短片增强训练，配合推理侧**自适应边界重居中**，长视频起点/终点误差压至 **1.9s / 0.3s**。
  - **零弹幕、零评论的刚发布新视频**同样能直接从字幕语义中识别恰饭起止点。
- **双流晚融合 · 零关键词弹幕「时间坐标-落点回声」校验**
  - 不写死任何黑话或品牌规则，捕捉 B 站空降的通用结构不变量：若前向时间点 $T$（兼容 `18:24`、`7：01` 与防屏蔽无冒号数字 `1824`、`201`）被提前报出且在落点 $[T-3s, T+14s]$ 被多名观众回声确认，即秒级自验证（在 129 条纯净视频实测中误杀率为 **0%**）。
  - 结合 **双阶段渐进渲染**：有空降回声或强信号时 `< 20ms` 立刻画出进度条黄条并激活跳过，后台 `mmBERT` 在 MV3 Offscreen Web Worker 中完成精修。
- **原生级播放器体验与极简 UI**
  - B 站进度条高亮标记、自动跳过、右下角一键「撤销」防误切、3 档识别模式（**保守 / 均衡(默认) / 激进**）、本地使用统计看板（已扫视频 / 自动跳过 / 撤销率 / 累计省时），全部开发者选项折叠收纳。
  - 内置无 Cookie 复用登录态的端侧**训练数据采集台**（接入 BSB 社区库 `bsb.prts.cc/api` + 弹幕自蒸馏），方便持续微调自己的模型。

---

## 实测基准（51 条严格视频级隔离留出 B 站真实视频）

在 51 条训练完全未见过的真实跨分区视频（含 **21 位训练集从未出现过的全新 UP 主**）上运行完整生产管线 `analyzeVideoOnDevice`：

| 评测维度 | 恰饭命中率（原始 / 人工核查校正） | 平均 IoU | 起 / 终点中位误差 | 平均误切正片 |
| --- | --- | --- | --- | --- |
| **全量 51 条（字幕 + 弹幕）** | 29/30 (96.7%) / **29/29 (100%)** | **0.835** | **2.0s / 0.7s** | **3.0s** |
| **冷启动新视频（0 弹幕 0 评论）** | 29/30 (96.7%) / **29/29 (100%)** | **0.820** | **2.0s / 1.0s** | **2.4s** |
| **全新未见过 UP 主（21 位零样本盲测）** | 12/13 (92.3%) / **12/12 (100%)** | **0.780**（命中 0.845） | **1.9s / 0.7s** | **4.2s** |
| **长视频（> 15 分钟）** | **14/14 (100%)** | **0.927** | **1.9s / 0.3s** | **2.1s** |

> 均衡模式默认阈值 `75%` 下，51 条留出集保持 **28/29（96.6%）** 真实恰饭召回与 **18/19（94.7%）** 真实纯净视频零误触率。

---

## 快速安装

### 方式一：直接下载 Release 成品包（推荐，零依赖）
1. 前往本仓库右侧 **Releases** 下载最新的 `biliskip-v0.3.0-chrome.zip` 并解压。
2. 打开 Chrome 访问 `chrome://extensions/`，开启右上角 **开发者模式**。
3. 点击 **加载已解压的扩展程序**，选择解压后的目录即可使用。

### 方式二：从源码本地构建
```bash
git clone https://github.com/wsyzxjn/biliskip.git
cd biliskip
npm install
npm run build
```
然后在 `chrome://extensions/` 加载生成的 `dist/` 目录。

---

## 架构总览

```text
biliskip/
├── manifest.json                 # Chrome MV3 扩展清单（含 wasm-unsafe-eval 与 Offscreen）
├── icons/                        # 16 / 48 / 128 / 512px 透明圆角小电视快进图标
├── models/
│   ├── sponsor-mmbert-int8.onnx  # 53.7 MB QUInt8 逐通道量化 mmBERT 长上下文模型
│   ├── tokenizer.json            # 裁剪后的 32.7K 中英 B 站词表 SentencePiece/BPE 分词器
│   └── model-manifest.json       # 模型架构与解码阈值配置
├── src/
│   ├── ai/
│   │   ├── engine.ts             # 双流加法晚融合调度引擎
│   │   ├── onnx-adapter.ts       # onnxruntime-web WASM 推理 + 自适应边界重居中
│   │   ├── tokenizer.ts          # 零依赖纯 TS HfJsonTokenizer & WordPieceTokenizer
│   │   ├── heuristics.ts         # 零关键词弹幕时间回声校验 + 评论/字幕本地融合
│   │   └── chrome-ai.ts          # 可选 Chrome 内置 Gemini Nano 增强（无则自动跳过）
│   ├── bilibili/                 # 纯 TS WBI 签名、字幕/弹幕/评论拉取、防死循环跳过状态机
│   ├── background/               # MV3 Service Worker（15s 推理保活 + session 状态持久化）
│   ├── offscreen/                # Offscreen Document + 独立 Web Worker 后台推理
│   ├── content/                  # SPA 路由监听、进度条黄条、右下角撤销 Toast、渐进渲染
│   ├── popup/                    # 极简弹窗 UI + 三档模式 + 本地实测统计 + 折叠开发者抽屉
│   └── collector/                # 免 Cookie 端侧训练数据采集台
├── training/                     # 词表裁剪、Boundary-Aware + Short-Crop 微调与 ONNX 量化导出
├── scripts/                      # esbuild 构建脚本与 51 条留出集端到端基准评测脚本
└── tests/                        # 25 项自动化单元测试（含真实 WASM 端侧推理验证）
```

---

## 开发与自行微调模型

```bash
npm run typecheck   # TypeScript 严格类型检查
npm test            # 运行全部 25 项单元测试（含真实 ONNX Runtime Web WASM 推理）
npm run build       # 构建扩展至 dist/
npm run watch       # 监听源码自动重新构建
```

如果你想基于自己采集的新分区视频继续微调模型（支持 Apple Silicon MPS / NVIDIA CUDA / CPU）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r training/requirements.txt

# 1. 打开扩展弹窗 -> 高级与开发者选项 -> 训练数据采集台，导出 bsb_dataset.jsonl 到 training/data/
# 2. 裁剪多语言词表并开启边界锐化 + 短片增强微调，自动导出 QUInt8 ONNX 至 models/
.venv/bin/python training/prune_mmbert.py --mirror
.venv/bin/python training/train_transformer_onnx.py \
  --preset mmbert-small \
  --local-model training/base_cache/mmbert-small-zh \
  --sharp-boundaries \
  --epochs 4

# 3. 重新打包扩展
npm run build
```

## 开源协议

[MIT License](LICENSE)
