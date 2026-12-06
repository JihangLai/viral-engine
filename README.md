# 🎬 Viral Engine — 抖音爆款视频拆解与复刻引擎

基于五层清晰架构构建的本地化抖音爆款视频分析与二创工作台。支持通过 **抖音开放平台 CLI**、**Playwright 抖音关键词爬虫** 与 **本地视频上传** 获取素材，并串联 **多维爆款拆解 → 视觉基因提取 → 同风格剧本改写 → 并发分镜生图 → 异步分镜生视频** 全流程，所有项目状态与生成素材均自动落盘本地工作空间（无需 MySQL 与云存储）。

---

## ✨ 核心特性

- **双通道抖音采集 + 本地视频支持**
  - **抖音开放 CLI（推荐）**：接入官方 `douyin-open-cli`，支持 OAuth 扫码授权、拉取个人收藏作品（`user favorites`）、个人发布作品（`video list`）及本账号高质量视频文本（`video text`），自动降级不阻断。
  - **抖音关键词爬虫**：保留基于 Playwright + `stealth.min.js` 的抖音搜索与历史 CSV 加载能力。
  - **本地视频上传**：支持上传 MP4/MOV/MKV，调用 `ffmpeg` 自动抽帧并进行逐帧视觉拆解。
- **结构化流水线与断点续传**
  - 使用 Pydantic v2 固化全链路数据契约（`VideoItem` → `AnalysisResult` → `RewriteResult` → `ShotPrompt[]` → `ShotAsset[]` → `ProjectState`）。
  - 每完成一步自动原子落盘至 `data/projects/<project_id>/state.json`，任意步骤异常或刷新页面均可断点续传，支持损坏 JSON 自动修复。
- **插件化 AI 引擎适配层（Provider）**
  - 将 `LLMProvider`、`VisionProvider`、`ImageProvider`、`AsyncVideoProvider`（标准异步提交 + 轮询）解耦为独立适配器。
  - 内置 **火山引擎（豆包 / Seedream / Seedance）** 与 **Muse** 适配器，可在 `.env` 或界面侧边栏一键切换。
- **纯本地资产持久化**
  - 参考图、视频抽帧、分镜图与生成的 MP4 视频均自动下载并持久化在本地 `data/projects/<project_id>/`，避免第三方临时签名 URL 过期；同时向后兼容查看旧版 `data/analysis_results/analysis_*.json`。

---

## 🏗️ 五层架构目录

```text
crawl-services/
├── src/
│   ├── domain/                 # 第1层：Pydantic v2 强类型领域契约与状态机
│   ├── sources/                # 第2层：统一视频采集源（抖音 CLI / 爬虫 CSV / 本地视频）
│   ├── providers/              # 第3层：插件化 AI 引擎层（volcengine / muse / registry）
│   ├── pipeline/               # 第4层：Prompt 模板库、拆解/改写/并发媒体生成与断点续传编排器
│   ├── storage/                # 第5层：本地工作空间原子存储与资产落盘仓库
│   └── ui/                     # 轻量化 Streamlit 前端（采集/拆解改写/媒体生成/历史 4 个独立页面）
├── media_platform/douyin/      # 抖音 Playwright 底层爬虫引擎
├── store/douyin/               # 抖音本地 CSV / JSON 落盘实现
├── config/                     # 统一环境变量密钥与基础配置
├── douyin_cli_client.py        # 抖音开放平台 CLI 封装客户端
├── run_douyin_custom.py        # 抖音关键词爬取独立执行脚本
├── web_ui.py                   # Streamlit 兼容薄启动入口
├── start_ui.bat                # Windows 一键启动脚本
├── tests/                      # 单元与 Mock 全链路管线测试
└── Dockerfile                  # 容器化部署文件
```

---

## 🚀 快速开始

### 1. 环境准备
- Python 3.12+
- 已安装 `ffmpeg` / `ffprobe`（用于本地视频抽帧与时长探测）
- （可选）安装官方 `douyin-open-cli` 并执行 `douyin-open-cli auth login` 完成扫码授权

### 2. 安装依赖
```powershell
python -m venv .venv_312
.\.venv_312\Scripts\activate
pip install -r requirements.txt
pip install streamlit
playwright install chromium
```

### 3. 配置环境变量
```powershell
copy .env.example .env
```
按需在 `.env` 中填入：
- 火山引擎配置：`DOUBAO_API_KEY`、`IMAGE_GEN_API_KEY`、`VIDEO_GEN_API_KEY` 及对应模型名；
- 或 Muse 适配器配置：`MUSE_API_KEY`、`MUSE_BASE_URL`、`MUSE_*_MODEL`；
- Provider 路由：`LLM_PROVIDER` / `VISION_PROVIDER` / `IMAGE_PROVIDER` / `VIDEO_PROVIDER`（支持 `volcengine` 或 `muse`）。

### 4. 启动工作台
双击 `start_ui.bat`，或在终端执行：
```powershell
.\.venv_312\Scripts\streamlit.exe run web_ui.py
```
浏览器打开 `http://localhost:8501` 即可使用。

### 5. 运行自动化测试
```powershell
.\.venv_312\Scripts\python.exe -m unittest tests/test_architecture_pipeline.py -v
```
