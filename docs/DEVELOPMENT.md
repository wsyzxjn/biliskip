# 开发与模型训练文档

本文档面向开发者与进阶用户，说明 **B站跳恰饭 (BiliSkip)** 的源码构建、架构设计、端侧基准评测以及自定义模型微调流程。

---

## 1. 从源码构建与测试

要求：Node.js 22+（支持 `--experimental-strip-types` 与内置 `node:test`）。

```bash
git clone https://github.com/wsyzxjn/biliskip.git
cd biliskip
npm install
npm run build
```

构建产物输出在 `dist/` 目录，可在 `chrome://extensions/` 中点击「加载已解压的扩展程序」选择 `dist/` 进行调试。

常用开发命令：

```bash
npm run typecheck   # TypeScript 严格类型检查
npm test            # 运行全部单元测试（含真实 ONNX Runtime Web WASM 推理测试）
npm run watch       # 监听源码变更自动重新构建
```

---

## 2. 项目架构

```text
biliskip/
├── manifest.json                 # Chrome MV3 清单（Offscreen + wasm-unsafe-eval）
├── icons/                        # 扩展图标（16 / 48 / 128 / 512px 透明圆角 PNG）
├── models/
│   ├── sponsor-mmbert-int8.onnx  # QUInt8 逐通道量化长上下文 mmBERT 模型
│   ├── tokenizer.json            # 裁剪后的中英 B 站词表分词器
│   └── model-manifest.json       # 模型架构与滞回解码阈值配置
├── src/
│   ├── ai/
│   │   ├── engine.ts             # 双流加法晚融合调度器
│   │   ├── onnx-adapter.ts       # onnxruntime-web SIMD WASM 推理 + 自适应边界重居中
│   │   ├── tokenizer.ts          # 零依赖纯 TS HfJsonTokenizer & WordPieceTokenizer
│   │   ├── heuristics.ts         # 零关键词弹幕时间回声校验 + 评论/字幕本地融合
│   │   └── chrome-ai.ts          # 可选 Chrome 内置 Gemini Nano 增强
│   ├── bilibili/                 # 纯 TS WBI 签名、字幕/弹幕/评论拉取、跳过状态机
│   ├── background/               # MV3 Service Worker（15s 推理保活 + session 持久化）
│   ├── offscreen/                # Offscreen Document + 独立 Web Worker
│   ├── content/                  # SPA 路由监听、进度条标记、撤销 Toast、双阶段渐进渲染
│   ├── popup/                    # 极简主界面 + 折叠式开发者抽屉
│   └── collector/                # 免 Cookie 复用登录态的端侧训练数据采集台
├── training/                     # 词表裁剪、微调训练与 ONNX 导出脚本
├── scripts/                      # esbuild 构建脚本与端到端基准评测脚本
└── tests/                        # 单元测试套件
```

### 检测管线说明

1. **双阶段渐进渲染（Instant Layer-1）**：打开视频拉取字幕、弹幕、评论后，先在 `< 20ms` 内运行本地多信号与零关键词「时间坐标-落点回声」校验，命中即立刻画出进度条黄条并激活跳过。
2. **长上下文端侧神经网络（Layer-2）**：在 MV3 Offscreen Web Worker 中通过 `onnxruntime-web` 运行 `mmBERT-Sponsor-Sharp-INT8`（连续 `1024-token` 上下文），对靠近分块边界的候选片段自动执行一次居中无截断前向推理，最后通过双向滞回解码输出平滑起止点并与 Layer-1 做加法晚融合。

---

## 3. 端到端离线评测基准

在 51 条严格视频级隔离的留出真实 B 站视频（含 21 位训练集未出现过的全新 UP 主）上运行完整生产管线 `analyzeVideoOnDevice`：

| 评测维度 | 恰饭命中率（原始 / 人工核查校正） | 平均 IoU | 起 / 终点中位误差 | 平均误切正片 |
| --- | --- | --- | --- | --- |
| 全量留出集（字幕 + 弹幕） | 29/30 (96.7%) / 29/29 (100%) | 0.835 | 2.0s / 0.7s | 3.0s |
| 冷启动新视频（0 弹幕 0 评论） | 29/30 (96.7%) / 29/29 (100%) | 0.820 | 2.0s / 1.0s | 2.4s |
| 全新未见过 UP 主（21 位零样本盲测） | 12/13 (92.3%) / 12/12 (100%) | 0.780 | 1.9s / 0.7s | 4.2s |
| 长视频（> 15 分钟） | 14/14 (100%) | 0.927 | 1.9s / 0.3s | 2.1s |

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
#    训练完成后自动导出 QUInt8 逐通道量化 ONNX 至 models/
.venv/bin/python training/train_transformer_onnx.py \
  --preset mmbert-small \
  --local-model training/base_cache/mmbert-small-zh \
  --sharp-boundaries \
  --epochs 4

# 3. 重新打包扩展
npm run build
```

更多训练细节可参考 [training/TRAINING_GUIDE.md](../training/TRAINING_GUIDE.md)。
