# Spec: PA Agent Web Platform（单用户私有 Web 工作台）

> **状态**: Draft for Review  
> **仓库**: `JGXC100/PA_Agent`  
> **适用范围**: M1 – M5（全量 Web 化，与现有 PyQt6 桌面端共存并逐步替代）

---

## 1. 背景与目标

`PA_Agent` 当前为 PyQt6 桌面应用，核心业务能力（`Stage 1 (Market Diagnosis)`、`Stage 2 (Trading Decision)`、`Stage Adjudicator`、`Provider Profile`、`TwoStageOrchestrator`、`FreeChatSession`、`pa_agent.scanner`、`pa_agent.backtest`、数据源与通知模块）已高度解耦，非 GUI 模块仅有 `pa_agent/ai/session_ledger.py`、`pa_agent/data/refresh_loop.py`、`pa_agent/util/event_bus.py` 三个轻量包装引用 PyQt6。

本规格定义将 `PA_Agent` 演进为**单进程、单用户、可本机/单台 VPS 私有部署的 Web 平台**的完整架构、API 契约、前端交互与 5 阶段 PR 落地计划。

### 1.1 目标（In Scope）
- **单用户私有部署**：本机 `127.0.0.1` 开箱即用；单台 Linux/macOS VPS 可通过 `pa-agent-web` 或 `docker compose up -d` 单进程运行，无 Redis / PostgreSQL 运维负担。
- **双端平滑过渡**：保留现有 PyQt6 桌面端正常运行，将 PyQt6 迁移至可选依赖，使 Web 服务端可在无 Qt 环境下独立安装和启动。
- **V1 五大核心模块**：
  1. **单股工作台**：交互式 K 线图（自动叠加 EMA20、三价线、支撑阻力、K 线序号）+ 两阶段（`TwoStageOrchestrator`）/ 单阶段快扫（`SingleStageScanner`）实时流式思考与决策 + 可折叠决策节点时间线。
  2. **历史记录与复盘**：兼容读取现有 `records/pending/{Record ID}.json` 与 `.followups.jsonl`、列表搜索筛选、一键图表回放与 `FreeChatSession` 流式追问。
  3. **全市场漏斗批扫面板**：可视化驱动 `pa_agent.scanner`（单股快扫 & 4,000 股全市场漏斗），实时 SSE 进度条、断点续扫、人民币预算熔断、结果筛选排序与一键跳转单股精析。
  4. **历史回测可视化面板**：可视化驱动 `pa_agent.backtest`（严格防未来函数回测），在 K 线图上直接标注 `▲多` / `▼空` 信号与入场平仓路径，展示净值曲线、最大回撤、按周期归因与交易明细表。
  5. **系统设置页**：配置 `Provider Profile`（模型/Base URL/API Key）、决策档位、数据源、飞书/PushPlus 推送开关与连通性测试。
- **数据源（V1 界面优先开放）**：
  - **A 股专属源**（`ashare` / `akshare` / Baostock 兜底，含涨跌停与日/周/分钟线）。
  - **TradingView**（`tradingview`：加密货币、黄金、美股/外盘指数）。
  - 后端保留 `tushare`、`yfinance`、`eastmoney_futures` 可扩展能力；Windows 专属 `mt5` 不纳入 Linux/macOS Web UI。

### 1.2 非目标（Out of Scope for V1）
- 多租户注册登录、RBAC 权限体系、积分/计费 SaaS。
- 复刻 `pa_agent/gui/decision_flow_viz.py` 的大型图形化 DAG 连线画布（V1 使用可折叠决策节点时间线/卡片）。
- K 线手动画线工具（趋势线/矩形/标尺）。
- 内置定时任务调度器（V1 仍可配合系统 cron 或后续 V2 扩展）。

---

## 2. 系统总体架构

### 2.1 运行时拓扑

```mermaid
flowchart LR
    Browser["Browser (Desktop / Mobile)\nReact 19 + Vite + Tailwind\nTradingView Lightweight Charts"]

    subgraph Server["Single Process: pa-agent-web (FastAPI + Uvicorn)"]
        Static["Static Frontend Assets\n(web/dist)"]
        Auth["Adaptive Auth Middleware\n(127.0.0.1 open / PA_WEB_PASSWORD cookie)"]
        API["REST + SSE Routers\n(pa_agent/web/routes/)"]
        Jobs["In-Process JobManager\n(ThreadPool + CancelToken + SSE Ring Buffer)"]
        Index["SQLite Record & Job Index\n(logs/web_index.db)"]
    end

    subgraph Core["Existing Qt-Free Python Core"]
        Data["pa_agent.data\n(ashare / akshare / tradingview)"]
        Orch["TwoStageOrchestrator & FreeChatSession\n+ StageAdjudicator + analysis_presenter"]
        Scan["pa_agent.scanner\n(Prefilter / SingleStage / Funnel)"]
        BT["pa_agent.backtest\n(Slicer / Simulator / Runner)"]
        Notify["pa_agent.notify\n(Feishu / PushPlus)"]
    end

    subgraph Storage["Local Persistent Files (Zero External DB)"]
        Cfg["config/settings.json\n(Fernet-encrypted API key)"]
        Recs["records/pending/*.json\n+ *.followups.jsonl"]
        Ckpt["logs/scanner/*.jsonl\n+ logs/backtest/*.jsonl"]
    end

    Browser <-->|"HTTPS / REST + SSE"| Auth
    Auth --> Static
    Auth --> API
    API --> Jobs
    API --> Index
    Jobs --> Data
    Jobs --> Orch
    Jobs --> Scan
    Jobs --> BT
    Jobs --> Notify
    Orch --> Recs
    API --> Cfg
    Scan --> Ckpt
    BT --> Ckpt
```

### 2.2 仓库目录规划

```text
pa_agent/
├── web/                        # NEW: FastAPI 后端包（纳入 mypy + DEEPENED_PACKAGES 护栏）
│   ├── __init__.py             # 公共入口 create_app()
│   ├── __main__.py             # CLI: python -m pa_agent.web / pa-agent-web
│   ├── app.py                  # FastAPI 实例装配、生命周期、静态资源托管、SPA fallback
│   ├── auth.py                 # 双模式自适应鉴权（本机免登 / PA_WEB_PASSWORD Cookie 会话）
│   ├── jobs.py                 # 进程内 JobManager（线程池、CancelToken、事件环形缓冲、SSE 订阅）
│   ├── store.py                # SQLite 轻量索引（同步扫描 records/pending/、持久任务元数据）
│   ├── presenters.py           # 复用 pa_agent.gui.analysis_presenter（Qt-free）的 JSON 序列化适配器
│   ├── schemas.py              # FastAPI 请求/响应 Pydantic v2 模型
│   └── routes/
│       ├── auth.py             # /api/auth/*
│       ├── market.py           # /api/market/*（标的搜索、K线与指标快照）
│       ├── analysis.py         # /api/analysis/*（单股两阶段/单阶段流式任务与取消）
│       ├── records.py          # /api/records/*（历史记录、回放、FreeChatSession 流式追问）
│       ├── scanner.py          # /api/scanner/*（批扫任务、实时进度、结果查询与导出）
│       ├── backtest.py         # /api/backtest/*（回测任务、图表标注数据与报表导出）
│       └── settings.py         # /api/settings/*（配置读写、掩码、飞书/PushPlus 测试）
web/                            # NEW: 前端 SPA（React 19 + TS + Vite + Tailwind）
├── package.json
├── tsconfig.json
├── vite.config.ts
├── index.html
└── src/
    ├── api/                    # 强类型 REST client & SSE hooks
    ├── stores/                 # 主题（亮/暗）、涨跌配色（红涨绿跌/绿涨红跌）、全局配置状态
    ├── components/
    │   ├── chart/              # Lightweight Charts 封装（K线、EMA20、三价线、支撑阻力、▲多/▼空）
    │   ├── decision/           # 决策卡片、三价风控条、可折叠决策节点时间线、流式思考窗
    │   └── layout/             # 响应式侧栏/底栏导航、顶栏、登录模态框
    └── pages/
        ├── WorkbenchPage.tsx   # 单股工作台
        ├── HistoryPage.tsx     # 历史记录、回放与自由追问
        ├── ScannerPage.tsx     # 全市场漏斗批扫控制台
        ├── BacktestPage.tsx    # 历史回测可视化实验室
        └── SettingsPage.tsx    # 系统设置与推送测试
Dockerfile                      # 多阶段构建：Node 构建 web/dist -> Python 运行 pa-agent-web
docker-compose.yml              # 挂载 config/、records/、logs/、experience/，单容器部署
```

### 2.3 无 PyQt6 解耦边界

为保证 Web 服务端可在无 Qt 的 Linux VPS / Docker 镜像中零报错启动，M1 需完成以下最小解耦（保持旧桌面端 100% 兼容）：

1. **`pyproject.toml` 依赖拆分**：
   - 主依赖保留核心 Python 运行时（`fastapi`、`uvicorn[standard]` 放入核心或 `[web]`，建议 `[project.optional-dependencies]` 提供 `desktop = ["PyQt6>=6.6", "pyqtgraph>=0.13"]` 与 `web = ["fastapi>=0.115", "uvicorn[standard]>=0.30"]`，过渡期内本地默认安装含两者，`Dockerfile` 仅装 `.[web]`）。
   - 新增脚本入口：`pa-agent-web = "pa_agent.web.__main__:main"`。
2. **Qt 弱依赖隔离**：
   - `pa_agent/web/` **严禁直接或间接导入 `PyQt6` / `pyqtgraph`**（新增架构护栏单测在 `tests/unit/test_architecture_guardrails.py` 强制校验）。
   - `pa_agent/gui/analysis_presenter.py` 等纯展示投影模块保持零 Qt 依赖（已在 PR #36 验证），可由 `pa_agent/web/presenters.py` 安全复用；如需要，可在后续整理时将通用展示辅助移至 `pa_agent/ai/` 或保留显式白名单。
   - `pa_agent/web` 使用自有轻量回调/事件分发（不实例化 Qt `EventBus` / `SessionTokenLedger`）。

---

## 3. 安全、鉴权与密钥托管

### 3.1 自适应双模式鉴权（`pa_agent/web/auth.py`）

| 启动场景 | 判定条件 | 鉴权行为 |
|---|---|---|
| **本机开发/自用** | 未设置 `PA_WEB_PASSWORD` 且监听地址为 `127.0.0.1` / `localhost` | 默认免登录，`/api/auth/status` 返回 `{auth_required: false, authenticated: true}` |
| **公网 / VPS 部署** | 设置了非空 `PA_WEB_PASSWORD` 环境变量 | 强制鉴权：所有 `/api/*`（除 `/api/auth/login`、`/api/auth/status`、`/api/health`）须携带有效签名 HttpOnly Cookie（`SameSite=Lax`，HTTPS 下自动 `Secure`），未认证返回 `401` |
| **安全防呆** | 监听 `0.0.0.0` 但未设置 `PA_WEB_PASSWORD` | 默认拒绝启动并输出明确提示，除非显式传入 `--allow-unauthenticated-lan` |

- Session Token 使用 HMAC-SHA256 签名（密钥优先读 `PA_WEB_SESSION_SECRET`，未设置时由服务端自动生成并持久化至 `config/.web_secret`，权限 `0600`），默认有效期 7 天。
- 密码校验使用 `hmac.compare_digest` 防止时序攻击，登录接口内置基础速率限制（如 5 次失败后短时退避）。

### 3.2 API Key 与敏感凭证保护
- 复用现有 `pa_agent/config/settings.py`（`load_settings` / `save_settings`，Fernet 加密落盘至 `config/settings.json`）。
- `GET /api/settings` **永远不返回明文 API Key / Webhook Secret**，仅返回 `has_api_key: bool` 与脱敏尾号（如 `sk-...a1b2`）。
- `PUT /api/settings` 仅当请求体中 `api_key` 为非空且非脱敏占位符时更新密钥；留空表示保留原密钥不变。
- 所有异常日志、SSE 报错事件与持久化记录均经 `mask_secret()` 脱敏。

---

## 4. 存储与向后兼容设计

坚持**零外部数据库**：

1. **配置与记录以现有文件为单一事实来源（Source of Truth）**：
   - 系统配置：`config/settings.json`（与 PyQt6 桌面端双向互通）。
   - 完整分析记录：`records/pending/{Record ID}.json` 与 `{Record ID}.followups.jsonl`（Web 跑出的精析记录可在桌面端直接打开，反之亦然）。
   - 批扫/回测断点缓存：`logs/scanner/{job_id}.checkpoint.jsonl` 与 `logs/backtest/{symbol}_{tf}.cache.jsonl`（直接复用 `ScanCheckpointStore` 与 `DecisionCacheStore`）。
2. **SQLite 轻量索引库（`logs/web_index.db`）**：
   - **`records_index` 表**：启动时及每次保存后增量索引 `records/pending/*.json` 的元信息（`record_id`, `symbol`, `timeframe`, `timestamp_ms`, `cycle_position`, `direction`, `order_type`, `trade_confidence`, `file_mtime`），实现毫秒级分页/搜索/筛选。
   - **`jobs` 表**：记录历史批扫任务与回测任务的参数快照、状态（`queued|running|completed|cancelled|failed`）、进度、耗时、费用与产物路径（JSON/CSV/MD），刷新页面或重启后可随时查阅历史批扫/回测报告。

---

## 5. 后端 REST & SSE API 契约

所有接口统一前缀 `/api`，响应采用 JSON（流式端点采用 `text/event-stream`）。错误响应统一结构：`{"error": {"code": "...", "message": "...", "detail": ...}}`。

### 5.1 认证与健康检查
| Method | Path | 说明 |
|---|---|---|
| `GET` | `/api/health` | 健康检查（版本号、运行模式、Qt 状态） |
| `GET` | `/api/auth/status` | 返回 `{auth_required, authenticated}` |
| `POST` | `/api/auth/login` | `{password}` → 种下 HttpOnly Session Cookie |
| `POST` | `/api/auth/logout` | 清除 Session Cookie |

### 5.2 行情与数据（`routes/market.py`）
| Method | Path | 说明 |
|---|---|---|
| `GET` | `/api/market/sources` | 返回 V1 启用的数据源列表（`ashare`、`tradingview` 等）及支持周期 |
| `GET` | `/api/market/symbols?source=ashare&q=300725` | 标的模糊搜索 / 热门标的提示 |
| `GET` | `/api/market/klines?source=ashare&symbol=300725&tf=1d&bars=120` | 拉取已收盘 K 线快照 + EMA20 / ATR14 + A 股涨跌停标签 + 简明程序辅助特征 |

### 5.3 单股分析与实时流（`routes/analysis.py`）
| Method | Path | 说明 |
|---|---|---|
| `POST` | `/api/analysis/runs` | 提交单股分析：`{source, symbol, timeframe, bars, mode: "two_stage" \| "fast", decision_stance, long_only, use_incremental}` → 返回 `{job_id}` |
| `GET` | `/api/analysis/runs/{job_id}/stream` | **SSE 实时事件流**（见 5.8 节；支持 `Last-Event-ID` 断线重连补发） |
| `GET` | `/api/analysis/runs/{job_id}` | 获取当前任务快照与最终结果（含 `record_id` 与图表 overlay 数据） |
| `POST` | `/api/analysis/runs/{job_id}/cancel` | 触发 `CancelToken.set()` 立刻中止 |

### 5.4 历史记录与自由追问（`routes/records.py`）
| Method | Path | 说明 |
|---|---|---|
| `GET` | `/api/records?symbol=&tf=&order_only=&limit=50&offset=0` | 分页查询历史分析记录（由 SQLite 索引加速，自动同步磁盘新增记录） |
| `GET` | `/api/records/{record_id}` | 获取单条完整记录 + 投影后的决策视图 + 图表三价/支撑阻力叠加层 + 历史追问轮次 |
| `DELETE` | `/api/records/{record_id}` | 删除单条记录（同步移除磁盘文件与索引） |
| `POST` | `/api/records/{record_id}/followup` | 启动一次 `FreeChatSession` 追问 `{message}` → 返回 `{job_id}` |
| `GET` | `/api/records/{record_id}/followup/{job_id}/stream` | 追问流式思考与正文回复 SSE |

### 5.5 全市场漏斗批扫（`routes/scanner.py`）
| Method | Path | 说明 |
|---|---|---|
| `POST` | `/api/scanner/jobs` | 提交批扫任务：`{target_type: "symbol"\|"symbols"\|"ashare_universe", symbols?, source, timeframe, mode: "prefilter"\|"fast"\|"deep"\|"funnel", long_only, min_avg_amount_5d, top_deep, min_deep_score, concurrency, max_budget_cny, pricing_preset, save_records, resume_job_id?}` → 返回 `{job_id}` |
| `GET` | `/api/scanner/jobs` | 列出近期批扫任务及汇总指标 |
| `GET` | `/api/scanner/jobs/{job_id}` | 查询任务详情与分页结果行（支持按 `action` / `score` / `order_type` 过滤排序） |
| `GET` | `/api/scanner/jobs/{job_id}/stream` | SSE 实时进度流（阶段、完成数/总数、当前标的、实耗 Token 与 CNY 费用、已筛出可执行单数） |
| `POST` | `/api/scanner/jobs/{job_id}/cancel` | 取消运行中的批扫任务（已完成部分保留在 checkpoint，支持后续续扫） |
| `GET` | `/api/scanner/jobs/{job_id}/export?format=csv\|md\|json` | 下载报表文件 |

### 5.6 历史回测可视化（`routes/backtest.py`）
| Method | Path | 说明 |
|---|---|---|
| `POST` | `/api/backtest/jobs` | 提交防未来函数回测：`{source, symbol, timeframe, engine: "prefilter"\|"fast"\|"deep", bars, window_bars, step_bars, market_rule: "ashare"\|"general", long_only, order_expiry_bars, max_hold_bars, initial_equity, risk_per_trade_pct, max_budget_cny, use_cache}` → 返回 `{job_id}` |
| `GET` | `/api/backtest/jobs` | 列出历史回测任务 |
| `GET` | `/api/backtest/jobs/{job_id}` | 返回完整 `BacktestReport` + 展示用 K 线/EMA20 数组 + 每日/每周信号列表（供前端直接在 K 线标 `▲多`/`▼空` 与入场平仓连线） |
| `GET` | `/api/backtest/jobs/{job_id}/stream` | SSE 实时进度流 |
| `POST` | `/api/backtest/jobs/{job_id}/cancel` | 取消回测任务 |
| `GET` | `/api/backtest/jobs/{job_id}/export?format=csv\|md\|json` | 下载回测交易明细/报告 |

### 5.7 系统设置与通知（`routes/settings.py`）
| Method | Path | 说明 |
|---|---|---|
| `GET` | `/api/settings` | 读取脱敏后的完整配置与当前解析出的 `Provider Profile` 能力描述 |
| `PUT` | `/api/settings` | 校验并保存 `Settings` 到 `config/settings.json`（热生效，无需重启服务） |
| `POST` | `/api/settings/test-ai` | 发送最小连通性探针校验当前模型/API Key |
| `POST` | `/api/settings/test-notify` | `{channel: "feishu" \| "pushplus"}` 发送测试推送消息 |

### 5.8 SSE 事件协议（统一信封）

所有流式接口共用标准 SSE 帧格式：

```text
id: 42
event: stage1_reasoning
data: {"job_id":"...","ts_ms":1781193600000,"delta":"当前处于宽幅上涨通道..."}
```

核心事件类型：
- **单股分析**：`stage_status`（`preflight | stage1_started | stage1_done | stage2_started | stage2_done | completed | cancelled | failed`）、`stage1_reasoning`、`stage1_content`、`stage2_reasoning`、`stage2_content`、`stage_files`、`usage`、`result`、`error`。
- **追问对话**：`reasoning_delta`、`content_delta`、`done`、`error`。
- **批扫 / 回测**：`progress`（`{stage, done, total, current_symbol, cost_cny, actionable_count}`）、`item_completed`、`completed`、`cancelled`、`failed`。

---

## 6. 进程内 `JobManager` 设计（刷新不丢进度）

- 每个耗时任务（单股分析 / 追问 / 批扫 / 回测）在 `JobManager` 中拥有唯一 `job_id`、独立的 `CancelToken`、状态机与内存事件环形缓冲（保留完整关键事件与最近 2,000 条流式 delta）。
- 任务在 `ThreadPoolExecutor` 后台执行，不阻塞 FastAPI asyncio 事件循环；工作线程通过 `loop.call_soon_threadsafe` 向所有已连接的 SSE 订阅队列广播事件。
- **浏览器刷新/断网重连**：前端将当前活跃 `job_id` 保存在 URL / `sessionStorage`，刷新后重连 `/stream?after_id=...` 自动回放缓冲事件并续接实时流；若任务已结束则直接拉取终态快照。
- **服务端重启恢复**：批扫与回测任务复用既有的 `ScanCheckpointStore` / `DecisionCacheStore` JSONL 文件，重启后一键点击「断点续跑」不会重复消耗已扫标的的 Token。

---

## 7. 前端功能与界面设计（`web/`）

### 7.1 技术选型与全局体验
- **技术栈**：React 19 + TypeScript + Vite + Tailwind CSS + `lightweight-charts`（TradingView 官方开源库，Canvas 60fps 渲染）。
- **主题与涨跌配色**：
  - 默认**专业深色交易主题**，顶部支持一键切换亮/暗模式（持久化至 `localStorage`）。
  - 顶栏提供**涨跌配色切换**：`红涨绿跌（A 股默认）` / `绿涨红跌（外盘/加密）`，全局同步 K 线、标记三角与盈亏徽章。
- **响应式布局**：
  - 桌面宽屏（`≥ 1024px`）：左侧精简导航栏 + 主画布（K 线图 + 右侧/下方分析面板）。
  - 移动端（`< 768px`）：顶部/底部切换导航，单列堆叠布局，优先保证在手机上流畅查看批扫精选单、K 线多空标记与历史复盘卡片。

### 7.2 五大页面核心交互

1. **单股工作台（`/`）**
   - 顶栏：数据源切换（A 股 / TradingView）、标的代码输入与搜索、周期切换（`15m / 1h / 4h / 1d / 1w`）、K 线根数、分析模式（`两阶段精析` / `单阶段极速`）、决策档位、`开始分析` / `停止` 按钮。
   - K 线主图：Lightweight Charts 蜡烛图 + 成交量副图 + EMA20 曲线 + 自动叠加最新分析的 **Entry / Stop / TP1 / TP2 水平价格线**、支撑/阻力带、近端 `K1–K20` 序号标注。
   - 右侧/下方 AI 面板：
     - **流式思考标签页**：实时展示 Stage 1 & Stage 2 推理流与 Token 缓存命中率。
     - **交易决策卡片**：清晰呈现市场周期、方向、信心分、订单类型、三价、盈亏比、胜率、核心依据、观察点与失效条件；支持一键推送飞书/PushPlus。
     - **决策节点时间线**：按 `§1–§14` 顺序以可折叠列表展示 `gate_trace` 与 `decision_trace`（含程序判定/覆写标记、K 线区间与终局节点高亮）。
2. **历史记录与复盘（`/history`）**
   - 左侧记录列表（按标的、周期、是否下单筛选）；右侧一键回放完整 K 线快照（含当时三价与支撑阻力线）与决策详情。
   - 内置**追问对话抽屉**（流式调用 `FreeChatSession`，支持继续追问该 `Record ID` 并持久化到 `.followups.jsonl`）。
3. **全市场漏斗批扫（`/scanner`）**
   - 顶部任务配置表单：标的来源（单股 / 自定义列表 / 全市场 A 股）、周期、模式（`prefilter / fast / deep / funnel`）、`long_only` 开关、最小 5 日成交额、`top_deep`、预算上限（CNY）、断点续扫开关。
   - 实时进度横幅：漏斗转化漏斗条（拉取 → 预筛通过 → 快扫完成 → 精析完成 → 可执行单）+ 实时消耗费用 + 取消按钮。
   - 结果筛选表：按方向、评分、下单类型排序；每行支持**一键跳转到单股工作台深析**或导出 CSV / Markdown / JSON。
4. **历史回测可视化（`/backtest`）**
   - 参数配置区：标的、周期（日线/周线等）、引擎（`prefilter` 0 Token / `fast` 单阶段 AI / `deep` 两阶段 AI）、历史根数、评估步长（`1`=每日 / `5`=每周）、市场规则（`A股 T+1/涨跌停` / `通用`）、`long_only` 或**多空双向**、决策缓存开关与预算上限。
   - **主图表区**：K 线图 + EMA20，直接在对应 K 线上标注 **▲多** / **▼空**（区分实心已成交 vs 空心挂单计划）、入场到平仓虚线路径与悬停明细面板；支持筛选器（`全部 / 高分精析 / 仅做多 / 仅做空 / 仅已成交`）。
   - **绩效与归因区**：胜率、盈亏比（PF）、平均 R、净收益、最大回撤卡片 + 净值曲线图 + 按市场周期归因表 + 完整交易明细表（点击某笔交易自动高亮定位到对应 K 线区间）。
5. **系统设置（`/settings`）**
   - AI 服务商配置（Provider 预设、Base URL、Model、API Key 脱敏输入框、思考强度）+ `测试连接` 按钮。
   - 交易与数据偏好（默认决策档位、复权方式、默认 K 线根数、校验模式 `lenient/strict`）。
   - 通知配置（飞书 Webhook / PushPlus Token + `发送测试推送`）。

---

## 8. 打包与部署规格

- **本地开发模式**：
  - 后端：`.venv/bin/python -m pa_agent.web --reload --port 8000`
  - 前端：`cd web && npm run dev`（Vite 代理 `/api` 至 `http://127.0.0.1:8000`）
- **单进程生产模式（本机 / VPS）**：
  - 构建前端：`cd web && npm run build`（产出 `web/dist/`）
  - 启动服务：`pa-agent-web --host 0.0.0.0 --port 8000`（配合 `PA_WEB_PASSWORD=...`）
  - FastAPI 自动挂载 `web/dist/assets` 并将所有非 `/api/*` 路由回退至 `web/dist/index.html`。
- **Docker 一键部署**：
  - `Dockerfile` 采用两阶段构建（`node:22-slim` 构建前端 → `python:3.11-slim` 安装 `.[web]`，不含 PyQt6，镜像体积小、内存占用低）。
  - `docker-compose.yml` 挂载 `./config`、`./records`、`./experience`、`./logs` 卷，配置重启策略与环境变量。

---

## 9. 五阶段 PR 落地计划与验收标准

每个里程碑独立分支开发、通过全量测试后经 PR 合并进 `main`：

| 里程碑 | 交付范围 | 核心验收标准（Exit Criteria） |
|---|---|---|
| **M1：后端底座与无 Qt 解耦** | `pyproject.toml` 可选依赖整理；`pa_agent/web/` 全套 FastAPI 应用、自适应鉴权、SQLite 索引、`JobManager` + SSE 框架、7 组路由模块 | 1. 架构护栏单测证明 `pa_agent/web/` 零 PyQt6 导入；<br>2. `pytest` 覆盖鉴权、设置脱敏、行情快照、单股流式 SSE + 取消、历史记录 + 追问、批扫/回测任务与断点续跑；<br>3. `ruff`、`mypy`（含 `pa_agent/web`）与 `bash scripts/ci_test.sh` 全绿。 |
| **M2：前端脚手架 + 单股工作台 + 设置页** | `web/`（React 19 + TS + Vite + Tailwind + Lightweight Charts）；单股工作台（A 股 & TradingView K 线 + 两阶段/单阶段流式思考/决策 + 图表三价/支撑阻力叠加 + 决策时间线）+ 设置页 | 1. `npm run build` + `tsc --noEmit` 0 报错；<br>2. 浏览器实测可加载 A 股（如 `300725`）与 TradingView K 线、发起流式分析并中途取消、修改并持久化设置（API Key 掩码正确）。 |
| **M3：历史记录复盘 + 自由追问** | `/history` 页面（列表筛选、一键图表与决策回放）+ `FreeChatSession` 流式追问抽屉 | 1. 可直接读取并正确回放旧桌面端 `records/pending/*.json`；<br>2. 追问流式输出正常并持久化到 `.followups.jsonl`，刷新后历史轮次完整保留。 |
| **M4：全市场批扫 + 回测可视化** | `/scanner` 页面（单股快扫 & 全市场漏斗、实时进度、断点续扫、预算熔断、一键跳精析、导出）+ `/backtest` 页面（防未来函数回测、K 线 `▲多/▼空` 标注、净值曲线、周期归因、交易表联动） | 1. 批扫页面可实时追踪进度、取消并在刷新后恢复展示；<br>2. 回测页面可在 K 线上准确标注多空信号与成交连线，支持零 Token 规则回测与 AI 回测缓存复用。 |
| **M5：单进程托管 + 多端打磨 + Docker 部署** | FastAPI 静态产物托管、`pa-agent-web` CLI、`Dockerfile` & `docker-compose.yml`、亮/暗主题与红绿涨跌切换、移动端响应式打磨 | 1. 单进程 `pa-agent-web` 可直接服务完整 SPA + API；<br>2. `PA_WEB_PASSWORD` 开启时拦截未登录请求，登录后全功能可用；<br>3. 桌面端与手机端（375px）视口布局无错位遮挡，Docker 镜像构建通过。 |

---

## 10. 风险与防护措施

| 风险 | 防护措施 |
|---|---|
| AkShare / 东财数据源在高并发批扫时限流或超时 | 批扫任务内置可调并发数（默认 4）+ 既有 `DataSourceFrameLoader` 串行拉取锁 + `ScanCheckpointStore` 断点续扫，单个标的拉取失败仅记入 `fetch_error` 不中断整批任务。 |
| 公网 VPS 暴露导致 API Key 额度被盗刷 | 监听 `0.0.0.0` 强制要求设置 `PA_WEB_PASSWORD`；批扫与回测任务支持硬性 `max_budget_cny` 熔断；API Key 加密落盘永不回传前端。 |
| 破坏现有 PyQt6 桌面端或 1,042 项已有 CI 测试 | 全部 Web 代码隔离在 `pa_agent/web/` 与 `web/`；每阶段合并前强制运行 `bash scripts/ci_test.sh` + `mypy` + `ruff` + 架构护栏校验。 |
