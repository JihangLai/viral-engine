# 抖音扫码登录爬虫与 LangChain ReAct 逐秒拉片智能体

聚焦 **扫码登录抖音爬虫采集**、**`ffmpeg` 直连拉流一步逐秒抽帧（零 MP4 落盘）** 与 **LangChain ReAct 多模态逐秒拉片拆解智能体** 的极简工程架构：

- **统一扫码登录抖音爬虫**：默认启动本机 Chrome 窗口扫码登录并持久化登录态至 `browser_data/dy_user_data_dir`，支持关键词按热度搜索、手动浏览器搜索监听与指定作品 ID 详情爬取，采集结果含高清视频流地址 `play_url` 落盘至 `data/douyin/*.csv`。
- **`ffmpeg` 带精简请求头直连拉流一步抽帧（零 MP4 落盘）**：无需下载或上传本地 MP4。直接由 `ffmpeg` 携带精简 `Referer`/`User-Agent` 拉取适中码率视频流并通过 `image2pipe` 内存管道输出 MJPEG 帧，Python 在内存中完成镜头硬切检测与 **1fps 逐秒关键帧采样** 后仅将关键帧图片落盘，全程 0 字节 MP4 落盘。
- **内置电影级逐秒拉片 ReAct 提示词模板**：遵循 LangChain `create_react_agent` 标准协议（零外网 Hub 依赖），内置「全局一致性锚点（Global Consistency Bible）→ 逐镜头 5+2 维度反推 → 逐秒拆解时间轴（Per-Second Breakdown）→ 中英文解耦 T2I 与按秒分段 I2V 提示词」专业规范，配套 `SafeReActOutputParser` 兼容各类推理模型与代理网关。
- **配置完全隔离 + 暖色调极简前后端工作台**：所有模型名称、接口地址、API 密钥与接力目录均通过本地 `.env` 环境变量隔离管理（严禁硬编码入库）；原生支持 **API 直连模式** 与 **Muse OpenAI 兼容模式**，内置 FastAPI + 暖色调极简单页工作台（`server.py` + `web/index.html`），保留核心扫码登录、爬取、逐秒抽帧预览、提示词卡片复制与 **Tailscale Muse 文件接力推送** 能力。
- **Tailscale Muse 文件接力 + Gemini API 首帧参考图生成**：支持通过 Tailscale 文件接力将单镜/全片提示词推送至 Muse 生成图片与视频（每 5 秒轮询回执与 `artifacts/<id>/` 成品预览）；同时支持通过官方 `google-genai` SDK 直连 Gemini API 按单镜 T2I 提示词生成首帧参考图并即时预览下载。

---

## 核心目录与模块职责

```text
crawl-services/
├── media_platform/douyin/          # 抖音扫码登录与 Playwright 底层爬虫引擎
│   ├── login.py                    # 抖音 App 扫码登录、实时二维码同步与登录态轮询
│   ├── core.py                     # Chrome 持久化登录态、安全跳转处理与爬虫调度
│   └── client.py                   # 抖音同源 fetch + X-Bogus 签名客户端（兼容 httpx>=0.28）
├── store/douyin/                   # 抖音本地 CSV 落盘实现（含 play_url 流地址）
├── base/ proxy/ tools/ libs/       # 爬虫基础设施与反检测脚本（stealth.min.js / douyin.js）
├── run_douyin_custom.py            # 抖音扫码登录爬虫独立命令行入口
├── src/
│   ├── domain/models.py            # Pydantic v2 强类型契约（VideoItem / AgentRunResult）
│   ├── sources/                    # 统一数据源、流式抽帧与文件接力层
│   │   ├── douyin_crawler.py       # 爬虫 CSV 读取与扫码爬虫进程调度
│   │   ├── video_frames.py         # ffmpeg 直连拉流内存管道 1fps 逐秒抽帧（零 MP4 落盘）
│   │   ├── muse_relay.py           # Tailscale Muse 文件接力客户端（原子投递、回执轮询与成品安全预览）
│   │   ├── gemini_image.py         # 官方 google-genai SDK 提示词生图模块（T2I 首帧参考图，全量环境变量隔离）
│   │   └── utils.py                # 作品 ID 提取工具
│   └── agent/                      # LangChain ReAct 多模态逐秒拉片拆解智能体层
│       ├── prompts.py              # 内置 create_react_agent 逐秒拉片与 T2I/I2V 提示词模板
│       ├── llm_factory.py          # 双通道模型工厂（全量环境变量配置，零硬编码）
│       ├── tools.py                # 6 个 ReAct 工具（爬虫数据 + ffmpeg 一步抽帧 + 分批逐秒看帧）
│       └── breakdown_agent.py      # DouyinBreakdownAgent 核心编排、SafeReActOutputParser 与报告落盘
├── server.py                       # FastAPI 前后端工作台服务入口（默认 http://127.0.0.1:8000）
├── web/index.html                  # 暖色调极简前端工作台（扫码登录、爬取、逐秒拆解）
├── run_breakdown_agent.py          # 拆解智能体命令行入口
├── config/                         # 统一环境变量与密钥加载（锚定项目根 .env，源码零硬编码）
├── .env.example                    # 环境变量配置模板（复制为 .env 后填入真实模型与密钥）
└── 手动启动说明.txt                 # Windows 本地一键启动与使用指引
```

### 智能体挂载的 6 个 ReAct 工具（`src/agent/tools.py`）

| 工具名称 | 功能说明 |
| :--- | :--- |
| `list_douyin_csv_files` | 列出本地 `data/douyin/` 下扫码爬虫已采集的抖音 CSV 文件 |
| `load_douyin_csv_videos` | 读取最新或指定爬虫 CSV 中的视频列表（支持关键词、条数与热度排序） |
| `get_douyin_video_detail` | 按作品 ID、分享链接或关键词检索本地扫码爬虫 CSV 记录 |
| `crawl_douyin_by_qrcode` | 触发扫码登录抖音爬虫按关键词或作品 ID 实时采集并落盘 CSV |
| `extract_video_shots` | **一步镜头切分与逐秒抽帧（零 MP4 下载）**：传入抖音作品 ID/链接/`play_url`，由 `ffmpeg` 直连拉流一步逐秒抽帧 |
| `inspect_shot_frames` | 调用多模态视觉模型自动分批查看单个镜头的全部逐秒关键帧，输出精确到每秒的视觉与动态观察 |

---

## 快速开始

### 1. 安装依赖

确保本机已安装 Python 3.12+ 与 `ffmpeg`（需在 `PATH` 中可执行）：

```powershell
python -m venv .venv_312
.\.venv_312\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

### 2. 配置模型与密钥（环境变量隔离）

```powershell
copy .env.example .env
```

编辑本地 `.env`（该文件已被 `.gitignore` 严格忽略，**不会提交到 Git**），填入你自己的多模态大模型与接力配置：
- **API 直连模式**：`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`、`LLM_TEMPERATURE`
- **Muse 兼容模式**：`MUSE_API_KEY`、`MUSE_BASE_URL`、`MUSE_MODEL`
- **Tailscale Muse 文件接力（可选）**：`MUSE_RELAY_DIR`、`MUSE_RELAY_WORKSPACE_ROOT`、`MUSE_RELAY_SOURCE`、`MUSE_RELAY_ANSWER_LANGUAGE`
- **Gemini API 提示词生图（可选）**：`GEMINI_API_KEY`、`GEMINI_IMAGE_MODEL`、`GEMINI_IMAGE_ASPECT_RATIO`、`GEMINI_IMAGE_SIZE`

### 3. 启动前后端工作台

```powershell
.\.venv_312\Scripts\python.exe server.py
```

浏览器打开 `http://127.0.0.1:8000` 即可完成 **扫码登录采集 → 点击「逐帧拆解」自动 `ffmpeg` 一步拉流逐秒抽帧 → 多模态逐秒看图拉片 → 一键复制逐秒时间轴与 T2I/I2V 提示词卡片** 全流程（详见 [手动启动说明.txt](手动启动说明.txt)）。
