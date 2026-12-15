# Kronos K 线基础模型预测使用说明

本文档说明如何在 **PA Agent Web 平台**中安装、配置和使用基于 [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)（MIT 协议）的金融 K 线基础模型预测功能，包括独立图表预测、可选软参考注入两阶段 Price Action 分析、历史复盘回放以及 Docker 部署。

> **免责声明**：Kronos 预测基于历史 K 线序列的统计采样，仅作量化与教学参考，不构成任何投资建议。交易决策与风险请自行判断并承担。

---

## 1. 功能概览

| 能力 | 说明 |
|---|---|
| **零负担可选安装** | 通过可选依赖分组 `[kronos]` 按需安装；未安装时主程序、普通 PA 分析与默认轻量 Docker 镜像完全不受影响 |
| **独立 K 线概率预测** | 在 Web 单股工作台按需点击 **「Kronos 预测」**，通过批量蒙特卡洛采样在主图右侧叠加半透明预测 K 线与 `P10`/`P90` 置信区间虚线，并展示概率摘要卡 |
| **纯 PA 保护的软参考注入** | 开启 **「注入 Kronos 参考」** 后，**Stage 1 (Market Diagnosis)** 保持 100% 纯价格行为诊断（KV 前缀缓存零损耗）；仅向 **Stage 2 (Trading Decision)** 与单阶段极速模式追加约 100 tokens 的软参考摘要，且严禁覆写 Stage 1 定性或跳过入场信号棒 |
| **PA vs Kronos 对齐标记** | 决策卡片自动标注当前 PA 交易方向与 Kronos 预测倾向的 **共振 / 分歧 / 中性** 状态 |
| **历史记录回放** | 含 Kronos 注入的两阶段分析会随 **Record ID** 持久化预测快照，可在 **历史记录（`/history`）** 页面直接还原当时的预测叠加与摘要；单独点击预测的结果仅驻留内存缓存，不污染历史记录目录 |

---

## 2. 环境准备与安装

### 2.1 系统与硬件要求
- **Python**：`3.11+`
- **计算设备（自动探测优先级 `cuda → mps → cpu`）**：
  - **Apple Silicon Mac（M1/M2/M3/M4）**：自动启用 PyTorch `mps` 加速，`Kronos-small` 单次 10 路径预测通常仅需数秒。
  - **NVIDIA GPU（Linux / Windows）**：自动启用 `cuda:0`。
  - **纯 CPU（VPS / 无独立显卡机器）**：可正常运行，推荐使用 `Kronos-mini`（4.1M 参数）或 `Kronos-small`（24.7M 参数）。

### 2.2 安装可选依赖 `[kronos]`

项目使用 `uv` 管理虚拟环境时（仓库根目录执行）：

```bash
uv pip install --python .venv/bin/python -e ".[web,kronos]"
```

若使用标准 `pip`：

```bash
pip install -e ".[web,kronos]"
```

> `[kronos]` 分组包含 `torch>=2.0.0`、`huggingface_hub>=0.24`、`einops>=0.8`、`safetensors>=0.4`。

### 2.3 启动 Web 平台

**单进程运行（推荐）：**

```bash
# 如首次运行或更新了前端代码，先构建前端静态资源（已有 web/dist 可跳过）
cd web && npm ci && npm run build && cd ..

# 启动服务（本机 127.0.0.1 默认免登录）
.venv/bin/python -m pa_agent.web --port 8000
```

浏览器访问 `http://127.0.0.1:8000`。

**公网 / 局域网部署（必须设置登录密码）：**

```bash
export PA_WEB_PASSWORD="your-strong-password"
.venv/bin/python -m pa_agent.web --host 0.0.0.0 --port 8000
```

**前后端热重载开发模式：**

```bash
# 终端 1：启动后端 API
.venv/bin/python -m pa_agent.web --reload --port 8000

# 终端 2：启动 Vite 开发服务器（自动代理 /api）
cd web && npm run dev
```

---

## 3. 首次配置与模型预加载（`/settings`）

进入顶部导航 **系统设置（`/settings`）**，向下滚动至 **「Kronos K 线预测」** 面板：

### 3.1 模型规格选择

| 模型选项 | Hugging Face 权重 | 配套 Tokenizer | 最大上下文 (`max_context`) | 参数量 | 适用场景 |
|---|---|---|---|---|---|
| `mini` | `NeoQuasar/Kronos-mini` | `NeoQuasar/Kronos-Tokenizer-2k` | `2048` | 4.1M | 纯 CPU 服务器、需要超长回看窗口、追求极致速度 |
| `small`（默认） | `NeoQuasar/Kronos-small` | `NeoQuasar/Kronos-Tokenizer-base` | `512` | 24.7M | **默认推荐**：Mac MPS / GPU / 现代 CPU 速度与精度最均衡 |
| `base` | `NeoQuasar/Kronos-base` | `NeoQuasar/Kronos-Tokenizer-base` | `512` | 102.3M | 算力充足环境（GPU / Apple Silicon），追求更高建模容量 |

### 3.2 核心配置参数说明

对应持久化在 `config/settings.json` 的 `kronos` 节点（保存后热生效，无需重启服务）：

| 参数 | 默认值 | 取值范围 | 说明 |
|---|---|---|---|
| `model_size` | `small` | `mini` / `small` / `base` | 模型规模 |
| `device` | `auto` | `auto` / `cuda` / `mps` / `cpu` | 推理设备；`auto` 按 `cuda → mps → cpu` 自动选择 |
| `lookback` | `400` | `10 – 2048` | Kronos 独立回看已收盘 K 线根数（超过当前模型 `max_context` 时自动截断，历史不足时自动降级用实际根数） |
| `pred_len` | `20` | `1 – 120` | 默认预测未来 K 线根数 |
| `sample_count` | `10` | `1 – 30` | 单次批量蒙特卡洛采样路径数；越大分布越平滑，耗时略增 |
| `temperature` | `1.0` | `(0, 5.0]` | 采样温度 `T`；越高波动越发散，越低越趋近保守众数 |
| `top_p` | `0.9` | `(0, 1.0]` | 核采样（Nucleus Sampling）阈值 |
| `inject_into_analysis` | `false` | `true` / `false` | 工作台「注入 Kronos 参考」开关的默认状态 |
| `hf_endpoint` | `""` | HTTP(S) URL | 自定义 Hugging Face 镜像地址（设置页提供一键填入 `https://hf-mirror.com` 按钮）；留空时优先读取环境变量 `HF_ENDPOINT`，否则直连官方 Hub |
| `local_model_dir` | `""` | 本地目录路径 | **离线权重根目录**；设置后完全跳过网络下载，优先于 `hf_endpoint` 生效 |

### 3.3 国内网络与离线加载说明

- **国内加速镜像**：在设置页点击 **`hf-mirror.com`** 快捷按钮，保存后点击 **「检测 / 预加载模型」** 即可验证依赖并预先下载权重到本机缓存。
- **完全离线部署**：提前把对应的模型仓库与 Tokenizer 仓库下载到本地同一目录（如 `/path/to/kronos_models`），支持以下任意一种子目录布局，只需在 `local_model_dir` 填写该根目录即可：
  ```text
  /path/to/kronos_models/
  ├── Kronos-small/             # 或 NeoQuasar/Kronos-small 或 NeoQuasar--Kronos-small
  │   ├── config.json
  │   └── model.safetensors
  └── Kronos-Tokenizer-base/    # 或 NeoQuasar/Kronos-Tokenizer-base 或 NeoQuasar--Kronos-Tokenizer-base
      ├── config.json
      └── model.safetensors
  ```
- **显存 / 内存管理**：模型采用进程内单例懒加载，切换模型规格或设备时会自动释放旧权重；也可随时在设置页点击 **「释放模型内存」** 主动卸载。

---

## 4. 在单股工作台使用（`/`）

### 4.1 独立 K 线走势预测
1. 在顶部选择数据源（**A 股** 或 **TradingView**）、标的与周期（支持 `1m` 到 `1M`）。切换标的或周期**不会**自动触发推理，避免浪费算力。
2. 按需在工具栏微调：
   - **Kronos 预测步数**：快选 `5 / 10 / 20 / 30 / 60` 根；
   - **采样路径数**：快选 `1 – 30` 条。
3. 点击 **「Kronos 预测」**（运行中可随时点击取消）。
4. 完成后即可看到：
   - **K 线主图叠加**：在最新已收盘 K 线（`K1`）右侧绘制**半透明预测蜡烛**以及 **`P90`（上轨）/ `P10`（下轨）虚线置信带**，自动跟随暗/亮主题与红涨绿跌/绿涨红跌配色；鼠标悬停在未来预测 K 线上可查看 `T+n` 步预测 OHLC 与 `P10 / P50 / P90` 价位；可通过图层开关 **「Kronos 预测叠加」** 一键显隐。
   - **Kronos 概率摘要卡**：展示终点看涨概率、预期涨跌幅（中位数 / 均值）、预测高低区间（`P10 – P90`）、下一根 K 线（`T+1`）阳/阴/平概率分布、多路径分歧度以及模型/设备/耗时信息。

> **关于独立回看窗口**：工作台图表默认加载 `120` 根 K 线用于节省 LLM Token，而 Kronos 预测会在后台独立拉取已收盘的历史窗口（默认 `400` 根），不会改变主图与 PA LLM 的 K 线数量。当主图刷新出更新的 `K1` 收盘棒时，旧 `K1` 对应的过期预测叠加会自动隐藏，防止错位误读。

### 4.2 联动 PA 两阶段分析（软参考注入）
1. 在工作台开启 **「注入 Kronos 参考」** 开关，再点击 **「开始分析」**（支持两阶段精析与单阶段极速模式）。
2. 执行逻辑如下：
   - **缓存命中复用**：若当前已有同数据源、同标的、同交易所、同周期、同 `K1` 开盘时间戳、同模型规格与步数的预测结果，系统直接复用，**零重复推理**。
   - **自动 preflight 补算**：若尚未预测或已过期，系统会在分析前置阶段自动运行一次 Kronos，并将结果同步画到主图与摘要卡。
   - **优雅降级**：若未安装 `[kronos]` 依赖或模型下载/推理出错，界面会给出非阻塞提示，并自动降级为纯 PA 分析继续完成，不中断交易主流程。
   - **纯 PA 边界保证**：**Stage 1 (Market Diagnosis)** 完全不注入 Kronos 内容；仅在 **Stage 2 (Trading Decision)** 与极速模式附带约 100 tokens 量化摘要，作为胜率、止盈位与观察点参考，不得覆写市场定性或破坏 **Stage Adjudicator** 硬规则。
3. 分析完成后，**交易决策卡片**顶部会展示 PA 方向与 Kronos 倾向的对齐徽章：
   - **共振（aligned）**：PA 下单方向与 Kronos 预测倾向一致；
   - **分歧（divergent）**：PA 下单方向与 Kronos 预测倾向相反，建议重点复核风险与失效位；
   - **中性（neutral）**：PA 为不下单/门槛过滤，或 Kronos 呈中性无明显倾向。

---

## 5. 历史记录与复盘回放（`/history`）

- 启用 Kronos 注入的**两阶段分析**完成后，预测快照会自动保存在 `records/pending/{Record ID}.json` 的 `kronos_forecast` 字段中（完全兼容旧版无该字段的历史记录与桌面端读取）。
- 打开 **历史记录（`/history`）** 选中对应记录后，系统会自动在历史快照 K 线图上还原当时生成的预测蜡烛与 `P10`/`P90` 置信带（支持 **「Kronos 预测叠加」** 图层切换），并还原当时的摘要卡与决策卡共振/分歧徽章，方便事后复盘对比。
- 单独点击 **「Kronos 预测」**（未运行两阶段分析）的结果只保存在内存 LRU 缓存中，不会在 `records/pending/` 下产生多余文件。

---

## 6. 金融行情适配细节

- **只用已收盘 K 线**：与 PA Agent 严格对齐，自动排除尚未收盘的当前动态 K 线（`K0`）。
- **未来时间轴推演**：
  - **A 股（`ashare` / `akshare` / `tushare`）**：日线/周线跳过周末；分钟与小时线自动按 `09:30–11:30`、`13:00–15:00`（北京时间）交易时段推演（自动兼容收盘时间戳与开盘时间戳序列），跳过午休与周末。
  - **加密货币（如 TradingView `BINANCE`）**：按 `24×7` 连续推演。
  - **其他外盘品种（黄金、外汇、美股/港股）**：跳过周末推演。
- **无量/无成交额品种**：如现货黄金 `XAUUSD` 或外汇对缺少真实成交量/成交额时，自动补 `0` 适配，不报错。
- **后处理原则**：强制修正单根 OHLC 几何合法性（`high ≥ max(open, close) ≥ min(open, close) ≥ low`，价格与成交量非负），但**不做 A 股涨跌停人为截断**，完整保留 Kronos 的原始概率分布。

---

## 7. Docker 部署（可选启用 Kronos）

默认构建仍保持纯轻量 `.[web]` 镜像（不含 PyTorch 与 Qt）；如需在容器内直接启用 CPU 版 Kronos，可传入构建参数 `INSTALL_KRONOS=true`：

```bash
# 1. （推荐）在 docker-compose.yml 中取消以下两项注释以开启镜像加速与权重持久化缓存：
#    - HF_ENDPOINT: "${HF_ENDPOINT:-https://hf-mirror.com}"
#    - ./cache/huggingface:/root/.cache/huggingface

# 2. 构建并启动
INSTALL_KRONOS=true PA_WEB_PASSWORD="your-strong-password" docker compose up -d --build
```

> 若仅需轻量 PA Web 平台（不装 PyTorch），直接运行 `PA_WEB_PASSWORD="your-strong-password" docker compose up -d --build` 即可。

---

## 8. API 接口速查（`/api/kronos/*`）

所有接口与 Web 平台其他路由一致，受自适应鉴权中间件保护（设置 `PA_WEB_PASSWORD` 时需登录后带 Session Cookie 访问）：

| Method | Path | 说明 |
|---|---|---|
| `GET` | `/api/kronos/status` | 查询 `[kronos]` 依赖状态、可用/已解析设备、当前已加载模型与生效参数（下载/推理期间非阻塞） |
| `POST` | `/api/kronos/preload` | 预加载模型权重（支持传入草稿参数与 `timeout_s`，默认超时 300s 返回 `504`） |
| `POST` | `/api/kronos/unload` | 释放内存中缓存的 Kronos 模型与显存 |
| `POST` | `/api/kronos/forecasts` | 提交异步预测任务（或命中精确缓存直接返回） |
| `GET` | `/api/kronos/forecasts/{job_id}/stream` | SSE 实时进度流（`queued / fetching_bars / loading_model / predicting / completed / cancelled / failed`，支持断线重连补发） |
| `GET` | `/api/kronos/forecasts/{job_id}` | 获取预测任务状态与完整 `KronosForecastResult` 结果 |
| `POST` | `/api/kronos/forecasts/{job_id}/cancel` | 中止排队中或运行中的预测任务 |

---

## 9. 实机冒烟验证与常见问题

### 9.1 命令行实机冒烟测试
安装 `.[kronos]` 后，可用以下 opt-in 实机测试验证真实权重加载与端到端前向推理（默认 CI 不执行该用例）：

```bash
# 国内网络建议指定镜像（默认测试 Kronos-mini；可通过 KRONOS_LIVE_MODEL_SIZE=small 指定）
HF_ENDPOINT=https://hf-mirror.com ./scripts/ci_test.sh -m live tests/integration/test_kronos_live.py
```

### 9.2 常见问题排查
1. **前端提示缺少 Kronos 依赖 / `503 kronos_dependencies_missing`**：
   运行 `uv pip install --python .venv/bin/python -e ".[web,kronos]"`（或 `pip install -e ".[web,kronos]"`）后重启服务即可。
2. **首次预加载超时（`504 kronos_preload_timeout`）或下载卡住**：
   在 **设置 → Kronos K 线预测** 中点击 `hf-mirror.com` 快捷按钮保存后再试，或提前下载权重并配置 `local_model_dir` 离线目录。
3. **指定 `cuda` / `mps` 报设备不可用**：
   将 `device` 改回 `auto`（程序会自动回退到当前机器可用设备）。
4. **TradingView 品种（如 `BINANCE:BTCUSDT`）历史根数少于 `lookback`**：
   属于正常现象，Kronos 会自动降级使用实际拉取到的全部已收盘 K 线（最少需 10 根已收盘 K 线）。
5. **切换标的或新 K 线收盘后，图上的预测叠加消失**：
   为避免把旧 `K1` 或其他标的的预测错位画在最新行情上，系统会校验标的、周期、交易所与 `K1` 时间戳一致；点击 **「Kronos 预测」** 即可按最新收盘生成新预测。

---

## 10. 开源协议与致谢

Kronos 模型推理架构与预训练权重源自 [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)（`Copyright (c) 2025 ShiYu`，MIT License）；PA Agent 项目整体遵循 [AGPL-3.0](LICENSE) 协议。
