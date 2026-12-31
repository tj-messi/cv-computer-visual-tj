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
| `boss_cockpit.html` | 老板驾驶舱（Vme 风格三栏工作台）：今日概览、群聊项目、日/周/月复盘、应用连接、消息通道、模型引擎、右侧 AI 助理 |
| `boss_cockpit_api.py` | 驾驶舱数据：项目概览、日/周/月聚合复盘、本地 CLI 检测、基于工作台上下文的助理问答 |
| `reminder_engine.py` | 从未回复问答生成提醒队列、去重、静默时段、冷却、状态管理 |
| `wecom_client.py` | 企业微信官方自建应用消息发送（gettoken + message/send）；凭据只读本机 `.env` |
| `boss_bot.py` | 老板 Bot：轮询当前登录账号的本人聊天框，处理“今日复盘/本周复盘/本月复盘/待跟进/提醒/状态”指令 |
| `wechat_sender.py` | 老板 Bot 的本地微信回复发送：只允许发送到本人聊天框，按昵称精确搜索，不向好友/群聊发送（Wechatauto 路线，需与微信同权限上下文） |
| `daily_report_ui.html` | 群聊日报工作台：搜索/勾选群聊、生成、内嵌 PDF 查看/下载、模型配置 |
| `boss_console.py` | 一键启动实时监控 + 老板驾驶舱 |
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

本地 BGE 语义门支持两种后端：源仓库默认使用 PyTorch/transformers；当模型目录存在 `model.onnx` 时，`semantic_service.py` 自动切换到 ONNX Runtime + tokenizers（便携发布包即采用此方式，不依赖 torch）。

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

- 老板驾驶舱：<http://127.0.0.1:8766/>；完整日报工作台：<http://127.0.0.1:8766/daily>。
- 日报 API：`/api/bootstrap`、`/api/selection`、`/api/generate`、`/api/reports`、`/api/report`、`/api/report-pdf`、`/api/llm-config`。
- 驾驶舱 API：`/api/cockpit/overview`、`/api/cockpit/review?period=daily|weekly|monthly`、`/api/cockpit/assistant`。
- 提醒 API：`/api/cockpit/reminders`、`/api/cockpit/reminders/send`、`/api/cockpit/reminders/resolve`。
- 仅监听回环地址；单用户本机模式。
- 依赖上游 WeChatauto：<https://github.com/fanyuantaier/wechatauto-replica>，放在 `wechatauto-bridge` 同级目录。
- 依赖 `reportlab` 生成 PDF；本地需有中文字体（Windows 默认微软雅黑）。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest test_daily_report.py test_bridge.py
```

当前：**29/29 通过**（日报 4 + 桥接/语义/管理端映射 20 + 提醒/企微客户端/Bot 5）。

## M2 提醒中心（基础版）

- 从最近有效复盘的 `未回复` 问答生成提醒队列，自动去重。
- 支持“生成待发队列”（dry-run）与“发送企微提醒”；默认开关关闭、老师 userid 为空，不会误发。
- 企业微信发送走**官方自建应用消息 API**；需要本机 `.env` 配置 `WECOM_CORP_ID`、`WECOM_AGENT_ID`、`WECOM_CORP_SECRET`，并在 `reminder_config.json` 配置老师姓名 → 企微 userid。
- 官方应用消息是企微应用通知，不冒充老板个人账号的 1:1 聊天；如需后者需另做本地客户端自动化。
- 企微本地聊天记录读取未默认启用（本地加密库解密涉及合规/条款风险）；当前先用官方发送完成提醒闭环。

## 老板 Bot（Wechatauto 路线）

- 轮询当前登录账号的**本人聊天框**（`WeChatDB.wxid`）：老板在手机上给“自己”发“本周复盘”“待跟进”等指令，本机读取后处理并回复。
- 发送目标由 `WeChatDB.get_self_info()` 动态解析为本人微信昵称，并通过精确昵称搜索打开；**不向任何好友/群聊/文件传输助手发送**。
- 可用指令：`今日复盘 / 日报`、`本周复盘 / 周报`、`本月复盘 / 月报`、`待跟进`、`提醒`、`状态`、`帮助`。
- 读取走 `Wechatauto` 本地 DB；回复通过 `wechatauto.sender` 的本地窗口坐标路线发送，需要与微信相同的高权限上下文，因此启动脚本会请求管理员权限。
- 首次启动会以当前本人聊天框最新消息为基线，不回复历史消息；Bot 回复不会命中指令关键词，会被忽略，避免自回复循环。
- 启动：双击 `启动老板Bot.cmd`（或 `.\.venv\Scripts\python.exe boss_bot.py --once --dry-run` 测试）。

## 企业微信本地读取 POC 记录

- GitHub 调研到只读解密工具 [`99Gaoxiaoqi/wecom-alert-suite`](https://github.com/99Gaoxiaoqi/wecom-alert-suite)（vendored MIT `wecom-reader`，wxSQLite3 分页解密 + 内存取 key）。
- 本机 WXWork 5.0.16.6016 数据目录存在，但非提权下 `tasklist`/内存取 key 未成功；提权 POC 未完成（需 WXWork 已登录并确认 UAC）。
- 因此当前默认不启用企微本地读取；提醒发送先走官方应用消息 API。若后续确认允许本地读取，可基于该工具做只读适配，但需注意企业数据政策/服务条款风险。

## 隐私边界

- 不提交：`.env`、`config.json`、`daily_report_config.json`、`state/`、`captures/`、`reports/`、`report/`、`models/`、`.venv/`、`wechatauto_db/`、`wechatauto_logs/`、临时 `physflow_wechatauto_*/`。
- 日报会把所选群当天转写发送到 PomoAI；模型输出可能包含推断，需人工复核。
- 不包含真实聊天记录或 API Key；示例配置仅使用占位符。
