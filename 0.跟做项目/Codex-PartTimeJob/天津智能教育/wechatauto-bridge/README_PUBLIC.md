# wechatauto-bridge

WeChatauto（本机微信只读数据库）→ PhysFlow Stage 1 的桥接与本地管理端。

> 本文件是公开说明。真实群 ID、成员 wxid、密钥、聊天记录、日报正文与运行日志均不提交；本机 `README.md` 可能包含实际测试记录，因此未纳入版本库。

## 模块

| 文件 | 作用 |
|---|---|
| `wechatauto_bridge.py` | 读取本机微信 DB → 规范化 → 回环 HTTP 喂给 Stage 1；游标/摘要账本；`capture` / `replay-capture` / `live`；语义首响门 |
| `physflow_harness.py` | 隔离 Stage 1 测试实例（临时 SQLite + 临时端口），显示标签映射与清理演示数据 |
| `semantic_service.py` / `semantic_verifier.py` | 本地 BGE-small-zh-v1.5 语义服务与客户端：判断老师文字是否在回答当前提问 |
| `daily_report.py` | 群聊日报：按天过滤群消息、每群单独调用 PomoAI、保存 Markdown + JSON、Web API、每日定时 |
| `daily_report_pdf.py` | 老板端 PDF 渲染：从 Markdown/结构化元数据生成一页式简洁 PDF（按需，内存返回） |
| `daily_report_ui.html` | 群聊日报工作台：搜索/勾选群聊、生成、内嵌 PDF 查看/下载、模型配置 |
| `boss_console.py` | 一键启动实时监控 + 日报工作台 |
| `setup_boss.ps1` / `启动老板端.cmd` | 准备运行环境与双击启动入口 |
| `test_bridge.py` / `test_daily_report.py` | 自动化测试 |

## 数据流

### 首响监督

```text
本机微信 SQLCipher DB
  → Wechatauto 只读 / 规范化
  → 本地 BGE 语义门（老师文字先判是否回答当前提问）
  → Stage 1 只读管理端（首响任务、超时、非答案消息）
```

### 群聊日报

```text
本机微信 DB
  → 按天过滤（每群单独转写）
  → PomoAI / OpenAI 兼容 /chat/completions
  → 结构化 JSON（一句话、要点、问答、跟进、风险）
  → 保存 Markdown（reports/daily/YYYY-MM-DD/<hash>.md + .json）
  → 老板端请求 /api/report-pdf
  → ReportLab 按需渲染一页 PDF（不落盘）→ 内嵌查看/下载
```

## 本地配置

复制模板并替换占位符：

```powershell
Copy-Item config.example.json config.json
Copy-Item .env.example .env
```

- `config.json`：`source_account`、`groups`（稳定群 username、成员 username、学生/老师角色、`physflow_sender_id`）、可选 `display`（管理端真实显示名）。
- `.env`：`POMOAI_API_KEY`、`POMOAI_BASE_URL`、`POMOAI_MODEL`、`DAILY_REPORT_ADMIN_KEY`、`PHYSFLOW_BRIDGE_ADMIN_KEY`。
- 默认模型：`deepseek-v4.1-flash-1214`，默认 Base URL：`https://www.pomoai.ai/v1`。
- 真实 `config.json`、`.env`、`daily_report_config.json` 均被 `.gitignore` 忽略。

## 运行

```powershell
# 群聊日报工作台（默认 127.0.0.1:8766；口令来自 .env）
.\.venv\Scripts\python.exe daily_report.py serve --port 8766

# 手动生成某天日报（默认用已保存勾选；--groups 可覆盖）
.\.venv\Scripts\python.exe daily_report.py generate --date 2026-12-23

# 一键启动实时监控 + 日报工作台
.\.venv\Scripts\python.exe boss_console.py
```

- 日报 API：`/api/bootstrap`、`/api/selection`、`/api/generate`、`/api/reports`、`/api/report`、`/api/report-pdf`、`/api/llm-config`。
- 仅监听回环地址；单用户本机模式。
- 依赖上游 WeChatauto：<https://github.com/fanyuantaier/wechatauto-replica>，放在 `wechatauto-bridge` 同级目录。
- 依赖 `reportlab` 生成 PDF；本地需有中文字体（Windows 默认微软雅黑）。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest test_daily_report.py test_bridge.py
```

当前：**24/24 通过**（日报 4 + 桥接/语义/管理端映射 20）。

## 隐私边界

- 不提交：`.env`、`config.json`、`daily_report_config.json`、`state/`、`captures/`、`reports/`、`report/`、`models/`、`.venv/`、`wechatauto_db/`、`wechatauto_logs/`、临时 `physflow_wechatauto_*/`。
- 日报会把所选群当天转写发送到 PomoAI；模型输出可能包含推断，需人工复核。
- 不包含真实聊天记录或 API Key；示例配置仅使用占位符。
