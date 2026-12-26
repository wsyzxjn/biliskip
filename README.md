<p align="center">
  <img src="icons/icon128.png" width="88" height="88" alt="B站跳恰饭 BiliSkip" />
</p>

<h1 align="center">B站跳恰饭 · BiliSkip</h1>

<p align="center">
  <strong>纯本地离线 AI，自动识别并跳过 B 站视频里的商业恰饭片段</strong>
</p>

<p align="center">
  <a href="https://chromewebstore.google.com/detail/chghjoebpieklcocgidkpdjagnbfonfe">Chrome 商店安装</a> ·
  <a href="https://github.com/wsyzxjn/biliskip/releases">GitHub Releases</a> ·
  <a href="#安装方法">安装方法</a> ·
  <a href="#使用说明">使用说明</a> ·
  <a href="docs/DEVELOPMENT.md">开发与模型训练文档</a>
</p>

---

## 为什么做这个插件？

- **不用等别人投稿**：内置端侧离线神经网络，刚发布的新视频、冷门视频也能实时识别恰饭起止点。
- **100% 本地离线运行**：无需外部服务器、无需配置 API Key、不上传你的任何浏览记录或登录信息。
- **桌面端 + 浏览器双端支持**：同时支持 Chrome 扩展（WebGPU 硬件加速）与 BiliLoader 桌面客户端插件（原生 ONNX Runtime 加速），共用同一套离线模型与识别核心。
- **体验干净克制**：强商单进度条高亮自动跳过（重播/回拖均生效）、弱信号疑似植入默认浅黄斜纹仅标记不误切、右下角一键「撤销」。

## 安装方法

### Chrome 扩展

#### 方式一：Chrome 应用商店在线安装（推荐）

直接前往 [Chrome 应用商店 · B站跳恰饭 (BiliSkip)](https://chromewebstore.google.com/detail/chghjoebpieklcocgidkpdjagnbfonfe)，点击 **添加至 Chrome** 即可完成安装（支持 Chrome、Edge、Brave、Arc 等 Chromium 内核浏览器，后续新版本会自动更新）。

#### 方式二：手动离线安装（GitHub Releases）

1. 在 [GitHub Releases](https://github.com/wsyzxjn/biliskip/releases) 中找到最新的 Chrome 正式版，下载 `biliskip-vX.Y.Z-chrome.zip` 并解压。Chrome 扩展与 BiliLoader 插件独立发布，版本号可能不同。
2. 在 Chrome 地址栏打开 `chrome://extensions/`，开启右上角 **开发者模式**。
3. 点击 **加载已解压的扩展程序**，选择解压后的文件夹即可。

### BiliLoader（B 站 PC 客户端插件）

BiliSkip v0.4.1 需要 **BiliLoader v0.1.0-beta.3 或更高版本**。建议先升级到 [BiliLoader v0.1.0-beta.4](https://github.com/JoinChang/BiliLoader/releases/tag/v0.1.0-beta.4) 或更新版本，重启 B 站客户端后再安装或更新插件。

#### 方式一：BiliLoader 插件管理 UI 一键安装

1. 打开 B 站 PC 客户端，进入 **设置 → 插件 → 安装插件**。
2. 在「远端链接 / GitHub 仓库」输入框填入 `wsyzxjn/biliskip` 并点击 **安装**，重启客户端即可生效（后续可直接在插件页一键检查并更新）。
3. 首次启动会在后台自动拉取匹配当前系统的原生 ONNX Runtime 加速引擎（约 10–17 MB，SHA-256 校验，存放在插件数据目录，更新插件不会重复下载；下载期间先用 WASM 兜底，也可在 **设置 → BiliLoader → B站跳恰饭** 中开关或管理）。

> 如直连 GitHub 触发 30 秒下载超时，可手动前往 [Releases 最新版本](https://github.com/wsyzxjn/biliskip/releases/latest) 下载 `biliskip-vX.Y.Z-bililoader.zip`，在「安装插件 → 选择本地 ZIP 文件」中导入即可。

#### 方式二：源码本地构建安装

```bash
npm install
npm run install:bililoader
```

源码构建会直接内置本机原生 `onnxruntime-node` 并安装到 BiliLoader 数据目录的 `plugins/biliskip/`（macOS/Linux 为 `~/.config/BiliLoader/plugins/biliskip`，Windows 为 `%APPDATA%\BiliLoader\plugins\biliskip`），重启客户端即可生效。

> 提示：打开 B 站视频页并保持登录态（用于读取 B 站自带的 AI 字幕），插件会自动开始识别。

## 使用说明

在 Chrome 点击右上角 **B站跳恰饭** 图标，或在 B 站 PC 客户端进入 **设置 → BiliLoader** 及播放器底栏 **「跳恰饭」** 观测面板即可控制：

- **自动跳过恰饭**：默认开启；关闭后仅在进度条标出黄色区间，不自动跳转。
- **三档识别模式**：
  - **保守**：仅跳过高确定性广告，尽量零误切；
  - **均衡（默认）**：兼顾命中率与准确度，适合绝大多数视频；
  - **激进**：尽量覆盖软植入与全片广告，偶有误切可一键撤销。
- **分级标记防误切**：
  - **亮黄区间**：高置信商业恰饭，自动跳过（重播或回拖也会继续跳过，除非手动忽略）；
  - **浅黄斜纹（仅标记）**：仅靠带货蓝链或弱信号命中的疑似植入，只在进度条提示，不会自动跳过，可在面板中按需点「手动跳过」。
- **误切怎么办？**：跳过时右下角会弹出「撤销」按钮，点一下立刻回到原位并记住本次不跳过；也可以在弹窗列表中对任意片段点击「不跳过」。
- **本地统计**：弹窗内仅在本地记录你的跳过次数、撤销率与累计省时，随时可一键清零。

## 常见问题

- **没有字幕的视频能识别吗？**
  如果视频完全没有字幕，插件仍会尝试通过弹幕空降坐标自动识别；若两者都没有则无法触发。
- **长视频需要分析多久？会不会很占 CPU？**
  Chrome 端优先使用 **WebGPU** 硬件加速（无 GPU 自动回退 WASM），BiliLoader 桌面端优先使用单线程原生 **ONNX Runtime** 加速：40 分钟长视频热态仅需约 **5–11 秒**，切视频/关页面会立刻中止旧任务，且分析结果会在本地缓存 7 天，重访秒开零耗时；若视频已有弹幕空降坐标或强标签信号则会瞬间预标出。

## 开发与自训练

想从源码构建、查看架构设计、端到端评测基准，或用自己采集的数据微调模型，请查看 [开发与模型训练文档 (docs/DEVELOPMENT.md)](docs/DEVELOPMENT.md)。

## 开源协议

[MIT License](LICENSE)
