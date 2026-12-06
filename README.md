# 抖音爆款视频采集与 LangChain ReAct 拉片拆解智能体

聚焦 **抖音视频采集获取** 与 **LangChain ReAct 视频拉片拆解智能体** 的精简工程架构。项目完整保留抖音 Playwright 爬虫、抖音官方开放平台 CLI（`douyin-open-cli`）与页面元数据补全能力，移除历史冗余的改写、生图生视频与旧版界面模块，并将视频拆解层彻底重构为基于 `langchain` 的 `create_react_agent` 智能体：

- **内置拉片导演级 ReAct 提示词模板**：遵循 `create_react_agent` 标准协议（零外网 Hub 依赖），内置「全局一致性锚点（Global Consistency Bible）→ 逐镜头 5+2+1 维度深度反推 → 中英文解耦 T2I/I2V 提示词」专业拉片输出规范与反幻觉铁律（不可见细节强制标注 `[画面不可见/模糊]`）。
- **双通道大模型接入**：原生支持 **写入 API 调用**（兼容火山方舟豆包、OpenAI、DeepSeek 等标准接口）与 **使用 Muse 调用**（OpenAI 兼容接口，支持自定义请求头与扩展体）。
- **网关兼容加固**：内置 `SafeReActOutputParser`，自动兼容忽略 `stop=["\nObservation"]` 停止词的推理模型或代理网关，防止模型越界幻觉续写并强制触发真实工具调用。

---

## 核心目录与模块职责

```text
crawl-services/
├── media_platform/douyin/          # 抖音 Playwright 底层爬虫引擎
├── store/douyin/                   # 抖音本地 CSV / JSON 落盘实现
├── base/ proxy/ tools/ libs/       # 爬虫基础设施与反检测脚本（stealth.min.js）
├── douyin_cli_client.py            # 抖音官方开放 CLI 封装（支持 ItemInfo 嵌套解包与文本提取）
├── run_douyin_custom.py            # 抖音关键词爬取独立执行入口
├── src/
│   ├── domain/models.py            # Pydantic v2 强类型契约（VideoItem / AgentCallMode / AgentRunResult）
│   ├── sources/                    # 统一抖音采集源层
│   │   ├── douyin_cli.py           # 抖音开放 CLI 数据源（收藏/个人作品/直提文案）
│   │   ├── douyin_crawler.py       # 本地爬虫 CSV 读取与爬虫进程调度
│   │   └── douyin_page.py          # Playwright 多源页面补全（XHR / RENDER_DATA / video 时长）
│   └── agent/                      # LangChain ReAct 视频拆解智能体层
│       ├── prompts.py              # 内置 create_react_agent 拉片导演与 T2I/I2V 逆向提示词模板
│       ├── llm_factory.py          # 双调用通道工厂（写入 API / Muse 兼容调用）
│       ├── tools.py                # 4 个抖音采集数据与元数据读取 ReAct 工具
│       └── breakdown_agent.py      # DouyinBreakdownAgent 核心编排、SafeReActOutputParser 与报告落盘
├── run_breakdown_agent.py          # 拆解智能体命令行入口
├── config/                         # 统一环境变量与密钥加载（支持 API 与 Muse 双通道）
└── tests/                          # 抖音元数据回归测试（18 项）与 ReAct 智能体测试（12 项）
```

### 智能体挂载的抖音工具集（`src/agent/tools.py`）

| 工具名称 | 功能说明 |
| :--- | :--- |
| `list_douyin_csv_files` | 列出本地 `data/douyin/` 下已爬取的抖音 CSV 文件及最新文件路径 |
| `load_douyin_csv_videos` | 读取最新或指定 CSV 中的视频元数据（支持关键词过滤、条数限制与热度降序排序） |
| `fetch_douyin_cli_videos` | 调用官方 `douyin-open-cli` 拉取账号收藏（`favorites`）或个人发布作品（`my_videos`） |
| `get_douyin_video_detail` | 按视频 ID、抖音分享链接或标题关键词综合检索 CSV 与开放 CLI 详情并尝试补全官方文案 |

---

## 拉片拆解输出规范

智能体最终产出严格遵循以下结构，并可通过 `--save` 同时导出本地 Markdown 与包含完整 ReAct 思考链的 JSON 报告（默认保存于 `data/breakdown_reports/`）：

1. **一、全片概览与全局一致性锚点（Global Consistency Bible）**
   - 视频基础信息（总时长、镜头总数、平均单镜时长、9:16 画面比例、核心节奏特征）
   - 核心视觉流派与影调、固定主角锚点（Character Anchor）、固定场景锚点（Environment Anchor）
2. **二、逐镜头深度拆解（Shot-by-Shot Breakdown）**
   - 按镜头切换（Shot）记录时间戳与叙事功能，覆盖 **8 大维度**：主体与置景、美学调性、摄影与光学（9:16 竖屏安全区）、色彩光影、后期质感、主体与环境动态时间轴（起→承→落）、摄影机运镜详解、抖音剪辑与视听备注
   - **解耦输出四段提示词**：首帧静态生图词（T2I 英文 `--ar 9:16` / 中文）与图生视频动态运镜词（I2V 英文 / 中文）

---

## 快速开始

### 1. 安装依赖

```powershell
python -m venv .venv_312
.\.venv_312\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

### 2. 配置环境变量

```powershell
copy .env.example .env
```

按需配置以下两种调用方式之一（亦支持在代码中直接传入）：

- **方式一：写入 API 调用**（兼容豆包火山方舟、OpenAI、DeepSeek 等标准接口）：配置 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`（若留空则自动兼容读取 `DOUBAO_*` / `DEEPSEEK_*` / `OPENAI_*`）。
- **方式二：使用 Muse 调用**（OpenAI 兼容接口）：配置 `MUSE_API_KEY`、`MUSE_BASE_URL`、`MUSE_MODEL`。

---

## 使用方式

### 方式 A：Python 代码中调用智能体

#### 1. 写入 API 方式

```python
from src.agent import DouyinBreakdownAgent

agent = DouyinBreakdownAgent.from_api(
    api_key="your_api_key",
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    model="doubao-seed-1-8-251228",
    verbose=True,
)

result = agent.run("读取最新爬虫 CSV 中热度最高的 1 条抖音视频并输出完整拉片拆解报告")
print(result.final_answer)
paths = DouyinBreakdownAgent.save_report(result)
```

#### 2. 使用 Muse 调用方式

```python
from src.agent import DouyinBreakdownAgent

# 显式传入或留空自动读取 .env 中的 MUSE_API_KEY / MUSE_BASE_URL / MUSE_MODEL
agent = DouyinBreakdownAgent.from_muse(
    api_key="your_muse_api_key",
    base_url="https://your-muse-endpoint/v1",
    model="your_muse_model",
    verbose=True,
)

result = agent.analyze_by_url_or_id("https://www.douyin.com/video/7638522063426276642")
paths = DouyinBreakdownAgent.save_report(result)
print(paths)
```

### 方式 B：命令行直接运行

```powershell
# 1) 使用 API 通道，自主读取最新爬虫 CSV 中热度最高的视频并输出拉片报告（同时落盘 Markdown + JSON）
.\.venv_312\Scripts\python.exe run_breakdown_agent.py --mode api --query "先调用 load_douyin_csv_videos 读取最新爬虫 CSV 中热度最高的 1 条抖音视频，并输出完整拉片拆解报告" --save --verbose

# 2) 在命令行直接写入 API 参数拆解指定视频 ID
.\.venv_312\Scripts\python.exe run_breakdown_agent.py --mode api --api-key "your_api_key" --base-url "https://api.openai.com/v1" --model "gpt-4o-mini" --video-id "7638522063426276642" --save

# 3) 使用 Muse 通道拆解抖音开放 CLI 收藏作品
.\.venv_312\Scripts\python.exe run_breakdown_agent.py --mode muse --query "通过抖音开放 CLI 拉取收藏作品，选择第 1 条进行拉片拆解" --save
```

---

## 运行测试

```powershell
.\.venv_312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```
