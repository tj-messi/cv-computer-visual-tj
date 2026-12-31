# PhysFlow × WeChatauto：微信群首响监督与群聊日报

本目录是“微信群教学服务监督”原型的可公开代码部分，包含：

- [`fde-workflow-prototype/`](fde-workflow-prototype/)：PhysFlow Stage 1 工作流原型（FastAPI + SQLite + 原生前端），含首响任务、审批、交接与只读管理端。
- [`wechatauto-bridge/`](wechatauto-bridge/)：WeChatauto → PhysFlow 测试桥、本地语义首响核对、群聊日报工作台与老板端启动器。
- 老板驾驶舱：本地三栏工作台，聚合今日概览、群聊项目、今日/本周/本月复盘、个人微信连接、模型引擎与右侧 AI 助理。
- 提醒中心：从“未回复”问答生成提醒队列；企业微信官方应用消息发送适配器已预留（需要管理员凭据与老师 userid 映射），当前按决定暂缓启用。
- 老板 Bot：基于 Wechatauto 读取当前登录账号的**本人聊天框**指令并回复今日/本周/本月复盘；发送范围仅限本人聊天框，启动脚本 `启动老板Bot.cmd`。

> 真实的微信账号、群 ID、聊天记录、状态账本、日报正文、模型密钥和本地模型文件均不提交到仓库。

## 主要能力

### 1. 实时首响监督

- 从本机微信只读读取群消息，规范化后写入 PhysFlow Stage 1。
- 老师文本先经过本地语义核对（`BAAI/bge-small-zh-v1.5`）：只有针对当前学生提问的回答才关闭首响；寒暄、忙碌、灰区或服务异常记为 `teacher_nonanswer`。
- 支持多群隔离、游标/摘要账本、重启恢复与历史账本回放。

### 2. 群聊日报

- 老板端可搜索/勾选微信群；**勾选几个群，就分别生成几份独立日报**。
- 日报通过 PomoAI（OpenAI 兼容接口）按群汇总；模型返回受约束的结构化结果。
- **保存为 Markdown**（`reports/daily/YYYY-MM-DD/<hash>.md` + 同名 JSON 元数据）；**老板端查看/下载时按需渲染 PDF**，PDF 不落盘。
- PDF 为简洁一页式：一句话总结、四个数字、今日要点、学生提问/老师回复表、需要跟进与需要留意。
- 支持每日定时生成、群聊勾选持久化、模型配置页面（Key 只保存在本机 `.env`）。

### 3. 老板端

- `boss_console.py` 可同时启动实时监控和老板驾驶舱（`/daily` 保留完整日报工作台）。
- 单用户、本机回环、不做多端；适合先在一台管理电脑上使用。

## 快速开始

需要 Windows、Python 3.10+（推荐 3.12）。实时读取微信数据依赖上游 WeChatauto 的本地数据库能力。

```powershell
cd wechatauto-bridge
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-boss.txt
# 将上游 WeChatauto 克隆到同级目录 wechatauto-replica 后安装
.\.venv\Scripts\python.exe -m pip install -e ..\wechatauto-replica

Copy-Item .env.example .env          # 填入 POMOAI_API_KEY 等本地配置
Copy-Item config.example.json config.json  # 按实际群/成员替换占位符
.\.venv\Scripts\python.exe daily_report.py serve --port 8766
# 或启动老板端（实时监控 + 日报工作台）
.\.venv\Scripts\python.exe boss_console.py
```

- 日报工作台：<http://127.0.0.1:8766/>（访问口令在 `.env` 或启动时生成）。
- Stage 1 原型：见 [`fde-workflow-prototype/README.md`](fde-workflow-prototype/README.md)。

上游依赖：

- WeChatauto：<https://github.com/fanyuantaier/wechatauto-replica>
- 题库原型参考：<https://github.com/dylan514/reverse>

## 测试

```powershell
cd wechatauto-bridge
.\.venv\Scripts\python.exe -m unittest test_daily_report.py test_bridge.py
```

当前测试覆盖：消息规范化、账本/重启、语义非答案不关闭、本地 BGE 分类、管理端显示映射、三群隔离 harness、Stage1 HTTP 集成、日报过滤/前缀清理/独立日报/空群/模型错误/Markdown 存储/按需 PDF。

Stage 1 原回归：

```powershell
cd fde-workflow-prototype
python scripts/replay_test.py
```

## 隐私与安全

- `.env`、`config.json`、`daily_report_config.json`、`state/`、`captures/`、`reports/`、`report/`、模型文件与本地微信数据库缓存均已忽略。
- 日报会把所选群当天转写发送到配置的 PomoAI 接口；请按实际数据合规要求使用。
- 示例配置只含占位符，不包含真实 wxid、群 ID 或密钥。
