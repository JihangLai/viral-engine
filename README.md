# 抖音爆款短视频流式拉片与双通道生成工作台

聚焦 **扫码登录抖音精准视频采集**、**`ffmpeg` 内存管道一步流式抽帧（零 MP4 落盘）**、**并发多模态编导级拆解** 与 **首帧参考图（T2I）→ 双通道视频生成（I2V）** 的全链路 AI 视频复刻工程：

- **扫码登录抖音爬虫（可配条数 + 自动过滤图文）**：默认启动本机 Chrome 扫码登录并持久化登录态至 `browser_data/dy_user_data_dir`（过期 Cookie 自动双核验重登）；支持前端自由设定采集条数（1~100 条），自动剔除抖音图文笔记与纯音频条目，多路径提取视频准确时长并附带每条原视频直达链接，落盘至 `data/douyin/*.csv`。
- **`ffmpeg` 直连拉流一步抽帧（零 MP4 落盘）**：无需下载或上传 MP4。`ffmpeg` 携带精简请求头拉流并经 `image2pipe` 输出 MJPEG，Python 在内存中结合 HSV 直方图与空间结构相关系数完成镜头硬切检测、黑屏首帧过滤、真实画幅识别与 **1fps 逐秒采样**，仅将关键帧图片落盘。
- **LangGraph 状态机编导级拆解与结构化强校验（支持任意 OpenAI 兼容协议）**：基于 `LangGraph StateGraph` 编排「3 并发多模态摄影取证 → Pydantic v2 强类型分镜脚本生成 → 编导硬规则校验与条件边自动定向修复（校验画幅锁定 `--ar`、零否定词反噬、零表格噪声与清晰代表帧索引）→ 确定性渲染前端卡片与兼容 Markdown」；同时保留 CLI 侧经典 ReAct 工具调用模式与防幻觉截断解析器。
- **首帧视觉自检反思闭环（Vision Critic Agent）→ 双通道视频生成（I2V）**：
  - **首帧参考图生图 + Vision Critic 反思子图**：原生支持 **Google Gemini 官方协议** 与 **任意 OpenAI 兼容 `/v1/images/generations` 接口**；由 LangGraph 条件路由驱动「生成首帧图 → 多模态 Vision Critic 并排对比原片真实关键帧做四维量化评分与缺陷诊断 → 未达阈值自动修订 T2I 提示词重绘 → Best-of-N 择优锁定最高分定稿图并持久化 `.critic.json` 反思记录」；
  - **双通道单镜 + 全片复刻视频生成**：支持 **多模态视频 API 直连**（单镜自动绑定本镜定稿首帧图 + 导演脚本，可选 `360p/720p/1080p/4K` 与 `5s/8s/10s/15s`；在「完整报告」视图支持一键按各分镜提示词与各镜首帧图逐镜调用 API 并经 `ffmpeg` 对齐音画合成完整复刻 MP4）与 **Tailscale Muse 文件接力 v2**（附带首帧图附件、滞留队列移出、403 智能分流与成片回传预览）。
- **配置严格隔离与暖色调极简工作台**：前端零密钥输入框，所有 API Key、模型名与接力目录统一由服务端本地 `.env` 管理（已被 `.gitignore` 严格隔离）；支持所见即所得直接编辑提示词卡片、历史报告完整还原（胶片条 + 首帧图 + 视频成片）以及列表「已拆解」秒开复用。

---

## 核心目录与模块职责

```text
crawl-services/
├── media_platform/douyin/          # 抖音扫码登录、双核验防闪退与抗风控翻页爬虫引擎
│   ├── login.py                    # 抖音 App 扫码登录、实时二维码同步与新会话基线校验
│   ├── core.py                     # Chrome 持久化登录态、精准条数采集与超时优雅退出
│   └── client.py                   # 同源 fetch + X-Bogus 签名客户端（双层超时与翻页上下文）
├── store/douyin/                   # 抖音 CSV 落盘、图文过滤与多路径时长归一化
├── base/ tools/ libs/              # 爬虫基础设施与反检测脚本（stealth.min.js / douyin.js）
├── run_douyin_custom.py            # 抖音扫码登录爬虫独立命令行入口
├── src/
│   ├── domain/models.py            # Pydantic v2 强类型契约（VideoItem / AgentRunResult）
│   ├── sources/                    # 数据源、流式抽帧与双通道生成适配层
│   │   ├── douyin_crawler.py       # 爬虫 CSV 读取、视频链接补全与子进程调度
│   │   ├── video_frames.py         # ffmpeg 内存管道流式抽帧、结构硬切检测与画幅识别
│   │   ├── gemini_image.py         # 首帧参考图生图（支持 Gemini 与 OpenAI 兼容双协议）
│   │   ├── gemini_video.py         # 多模态视频 API 直连（支持单镜 I2V 与全片分镜 ffmpeg 合成复刻）
│   │   ├── muse_relay.py           # Tailscale Muse 文件接力 v2（原子投递、附件、滞留清理与历史成片关联）
│   │   └── utils.py                # 作品 ID 提取工具
│   └── agent/                      # LangGraph 多模态拉片与视觉自检反思智能体层
│       ├── graph_state.py          # Pydantic v2 分镜脚本与四维视觉质检强类型契约及规则校验
│       ├── breakdown_graph.py      # LangGraph 拆解状态机（并发取证 → 结构化汇总 → 自动修复）
│       ├── image_critic_graph.py   # LangGraph 首帧视觉自检子图（双图对比打分 → 反思重绘 → 择优定稿）
│       ├── prompts.py              # 编导级拉片与纯正向提示词模板
│       ├── llm_factory.py          # OpenAI 兼容模型工厂（支持直连绕代理，全量环境变量隔离）
│       ├── tools.py                # 6 个 ReAct 工具（爬虫数据 + 流式抽帧 + 摄影取证看帧）
│       └── breakdown_agent.py      # DouyinBreakdownAgent（融合状态机编排与 CLI ReAct 模式）
├── server.py                       # FastAPI 前后端工作台服务入口（默认 http://127.0.0.1:8000）
├── web/index.html                  # 暖色调极简工作台前端（可编辑卡片、双通道生成与全资产历史还原）
├── eval/run_eval.py                # 离线量化评测脚本（零 API 费用对比旧版基线与状态机/反思收益）
├── run_breakdown_agent.py          # 拆解智能体命令行入口
├── config/secrets.py               # 统一环境变量与密钥加载（源码零硬编码）
├── .env.example                    # 环境变量配置模板（复制为 .env 后填入你自己的密钥即可切换模型）
└── 手动启动说明.txt                 # Windows 本地手动启动与全流程操作说明
```

---

## 快速开始（克隆到本地切换你自己的模型）

### 1. 安装依赖

确保本机已安装 Python 3.12+ 与 `ffmpeg`（需在 `PATH` 中可执行）：

```powershell
python -m venv .venv_312
.\.venv_312\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

### 2. 配置你自己的模型与密钥（本地 `.env` 隔离管理）

```powershell
copy .env.example .env
```

打开本地 `.env`（已被 `.gitignore` 严格忽略，**绝不提交到 Git**），按需填写即可无缝切换模型：

| 功能模块 | 支持协议 | 本地 `.env` 关键配置项 |
| :--- | :--- | :--- |
| **多模态逐帧拆解** | 任意 OpenAI 兼容视觉协议 | `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`（可选 `LLM_BYPASS_PROXY=true` 绕代理直连） |
| **首帧参考图生图（T2I）** | Google Gemini 官方协议 **或** 任意 OpenAI 兼容 `/v1/images/generations` | 方式 A：`GEMINI_API_KEY` + `GEMINI_IMAGE_MODEL`；方式 B：`IMAGE_PROVIDER=openai_compat` + `IMAGE_API_KEY` + `IMAGE_BASE_URL` + `IMAGE_MODEL` |
| **多模态视频直连（I2V）** | 可扩展 Provider 适配层（内置 Google 多模态视频 API） | `GEMINI_API_KEY`、`GEMINI_VIDEO_MODEL`、`GEMINI_VIDEO_RESOLUTION`、`GEMINI_VIDEO_DURATION` |
| **本地 Muse 接力（可选）** | Tailscale 文件接力 v2 | `MUSE_RELAY_DIR`、`MUSE_RELAY_WORKSPACE_ROOT` |

### 3. 启动前后端工作台

```powershell
.\.venv_312\Scripts\python.exe server.py
```

浏览器打开 `http://127.0.0.1:8000` 即可体验 **设定条数扫码采集 → 一键流式抽帧与 LangGraph 状态机编导级拆解 → 所见即所得微调提示词 → 首帧参考图生成与 Vision Critic 视觉反思优化 → 单镜/完整报告一键全片复刻视频合成** 全流程（详见 [手动启动说明.txt](手动启动说明.txt)）。

### 4. 运行离线量化评测（零 API 费用）

```powershell
.\.venv_312\Scripts\python.exe eval/run_eval.py
```

自动扫描本地 `data/breakdown_reports/` 与 `data/generated_images/*.critic.json`，生成旧版基线 vs LangGraph 状态机规则合规率及 Vision Critic 视觉反思收益对比报告至 `data/eval_reports/latest_eval.md`。
