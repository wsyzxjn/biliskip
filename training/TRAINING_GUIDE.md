# BiliSkip AI 真实数据微调与 ONNX 导出指南（纯国内直连、零第三方服务）

本指南教你用 **真实 B站视频字幕 + 弹幕空降自蒸馏标注（Danmaku-Teacher）** 微调一个属于你自己的端侧 AI 模型，并零代码改动无缝热替换进 Chrome 插件。

> **核心黑科技（跨模态自蒸馏）**：采集脚本不依赖任何可能失效的第三方标注服务器，直接从 B站热门老视频的弹幕 XML 里提取高置信度的 **「空降指挥部」共识区间** 作为老师标签（例如 32 人指路 `05:38 → 07:01`），专门用来训练**只看字幕的端侧神经网络**——训完之后，哪怕面对**刚发 1 分钟、0 弹幕 0 评论的新视频**，模型照样能纯靠字幕语义精准跳过恰饭！

---

## 第一步：自动采集真实 B站带恰饭字幕数据（本机运行）

1. 在浏览器打开 `bilibili.com` 并登录，按 `F12` → `Application` → `Cookies` → 找到 `SESSDATA` 的值（仅留在你本机环境变量里用于拉取 B站 AI 字幕接口，不会发往任何第三方）。
2. 先试跑一次无需 Cookie 的探测（看看自动发现了多少带恰饭的视频）：
   ```bash
   python3 training/collect_bsb_data.py --auto --target 20 --dry-run
   ```
3. 正式采集 200 条真实视频（自动保持 70% 恰饭视频 + 30% 纯净无广告视频，支持断点续采）：
   ```bash
   export BILI_SESSDATA="你的SESSDATA值"
   python3 training/collect_bsb_data.py --auto --target 200
   ```
   > 也可以顺便加上你常看的 UP 主 UID（`--mids 23947287 946974`），专门针对你爱看的分区强化！

数据会保存在 `training/data/bsb_dataset.jsonl`。

---

## 第二步：选一个底座模型微调（3 选 1）

### 方案 A：零依赖 5 秒强化内置轻量网络（本机 CPU 即可）
无需装 PyTorch，直接把真实数据混进去重训 541KB 轻量模型：
```bash
python3 training/train_local_onnx.py
npm run build
```

### 方案 B：微调 `chinese-electra-180g-small`（推荐首选：~13MB INT8，老电脑纯 CPU 飞快）
需要 Python 3.10–3.12 环境（或免费云端 GPU / AutoDL / Google Colab）：
```bash
pip install -r training/requirements.txt
python3 training/train_transformer_onnx.py --preset electra-small --mirror --epochs 4
```
* `--mirror` 会自动切换国内高速镜像 `hf-mirror.com`。
* 训练完成后自动产出 `models/sponsor-electra-int8.onnx`（~13 MB）+ `models/vocab.txt` + `models/model-manifest.json`。

### 方案 C：微调 2025 新一代 `mmBERT-small`（旗舰效果：8,192 长上下文看全片，~34MB Q4 WebGPU 友好）
一次性通读整期 15 分钟视频的全部字幕，全局对比出恰饭转场，误杀率最低：
```bash
pip install -r training/requirements.txt
python3 training/train_transformer_onnx.py --preset mmbert-small --mirror --epochs 5
```
* 完成后默认自动产出 `models/sponsor-mmbert-q4.onnx`（~34 MB，4-bit `MatMulNBits` 量化，支持 Chrome WebGPU、BiliLoader 原生加速与 WASM 回退）+ `models/tokenizer.json` + `models/model-manifest.json`；如需导出动态 INT8 可附加 `--quant int8`。

---

## 第三步：一键打包进 Chrome 扩展或 BiliLoader 插件

```bash
npm run build              # Chrome 扩展 -> dist/
npm run install:bililoader # BiliLoader 桌面端插件 -> ~/.config/BiliLoader/plugins/biliskip
```

打开 `chrome://extensions/` 点击 **B站跳恰饭** 卡片的刷新按钮，或重启 BiliLoader 客户端，就能看到新的端侧模型名（如 `ElectraSmall-Sponsor-INT8` 或 `mmBERT-Sponsor-Sharp-Q4`）生效！
