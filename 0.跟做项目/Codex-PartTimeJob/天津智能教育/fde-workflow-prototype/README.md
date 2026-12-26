# PhysFlow · 私人微信群管理员进度监督（Stage 1）

这是仅在本机运行的合成数据回放。没有微信 Hook、微信群发送接口或外部通知通道。只记录首响，不推断问题是否解决，不做绩效。

在 `apps/fde-workflow-prototype/` 中执行（Python 3.10+，依赖见 `requirements.txt`）：

```powershell
python scripts/replay.py --speed 5
```

设置一次性管理员口令（至少 8 位可见 ASCII，不回显），打开 `http://127.0.0.1:8765/` 输入同一口令。`python start_server.py` 是原速入口。端口占用可传 `--port 8766`。口令仅在进程与页面内存中，刷新需重新输入。关页面不停止回放，终端 Ctrl+C 退出并清理本次临时目录。

| 回放秒数（从启动开始） | 5 倍速约用时 | 观察点 |
|---|---|---|
| 0 / 35 | 0 / 7 秒 | A、B 两群同一老师。B 追问不重置首响。C 是未建群的独立咨询线索。 |
| 30 / 60 | 6 / 12 秒 | C 回访和 A 学习计划独立到期；A 的第 60 秒回复只出现在源账本，采集器漏报。 |
| 120 | 24 秒 | 心跳正常，A 已收 1、水位 2，待核不定责；B 超时。未提前处理时，三个到期单合并为一份预览。 |
| 150 / 210 | 30 / 42 秒 | 补回 A 的回复，随后 B 首响。群回复不核销回访和计划，后两者需手填独立凭证。 |

可在「登记待办」新增回访或计划。超时后先审核预览再模拟投递，仅写本地收件箱；预览集合、绑定、归档或完成状态变化需重新审核。演示交接/归档后，原脚本若仍按旧身份上报会触发停采，属预期保护。重新演示使用新的临时目录。

**存储与安全**

- 默认每次新建临时 `PHYSFLOW_DATA_DIR`；需要重启复测时用 `python scripts/replay.py --directory <专用空目录绝对路径>`，原速运行，两次指定同一路径即可。不要使用任何已有业务库或 `client_data/`。同一目录只允许一个巡检实例。目录下 `.env` 可设置 `PHYSFLOW_SLA_SECONDS`（建库时生效，默认 120）与 `PHYSFLOW_SCAN_SECONDS`（默认 15）。回放剧本的相对时间固定。
- 普通 `uvicorn backend.main:app` 未显式启用 `PHYSFLOW_MODE=replay` 时拒绝启动，本阶段不提供生产库初始化或迁移。独立 API 测试时还需绝对路径 `PHYSFLOW_DATA_DIR`，在其 `.env` 设独立 `PHYSFLOW_ADMIN_KEY`、`PHYSFLOW_A_KEY`（A 群只读）、`PHYSFLOW_COLLECTOR_KEY`、`PHYSFLOW_AUDIT_KEY`，只绑定回环，关闭代理头。不向仓库、日志和浏览器持久存储写入密钥。内置回放器使用进程内临时凭据。
- `GET /api/state` 按角色返回。`POST /api/people/{gid}/tasks`、`PATCH /api/tasks/{id}`、`PATCH /api/people/{gid}` 均校验版本。`POST /api/approve` 绑定接收人、任务版本和模板，`POST /api/local-inbox` 在同一写事务中重验并消费审批。无全量 PUT、重置或网络发送。

**只读上报协议**

所有接口使用 Bearer 认证。`scripts/replay.py` 提供构造示例。采集及对账只返回 `receipt`；单一来源 `replay-admin`，绑定见 `backend/monitor.py`。身份以稳定 ID 校验，禁止昵称归属。

- 采集：`POST /api/wechat/webhook` 字段 `source_account, group_id, message_id, sender_id, sender_role, event_ts, cursor, event, text`。时间为 Unix 整秒；每群游标从 1 连续递增。事件 `question / teacher_reply / other` 由脚本明确标注；按来源、群、消息 ID 去重。缺字段、冲突、无效绑定或已归档返回 422 并停用该来源，后续请求 409。
- 心跳：`POST /api/wechat/heartbeat` 仅带 `source_account`，按服务端接收时间判活。对账：独立凭证 `POST /api/wechat/watermark` 提供 `source_account, group_id, cursor, through_ts, digest`。摘要为按游标排序的源事件数组（UTF-8、JSON 键排序、无额外空白）的 SHA-256。水位未覆盖截止时间、摘要或序列不符、心跳或对账超过 20 秒，只转待核。回放器从预设剧本取源账本，不从已收消息反推完整性。此测试不能证明任何第三方 CLI 可用、获准或具备独立对账能力。

**隔离回归**

```powershell
python scripts/replay_test.py
python scripts/replay_ui.py
python scripts/smoke_test.py
python scripts/ui_smoke.py msedge
```

前两项验证 Stage 1；后两项使用一次性 `legacy-test` 隔离环境回归旧八页和 409/422 约束。浏览器测试使用本机 Playwright + Edge。下列 v4 内容仅供历史对照，不能作为 Stage 1 部署指引。

## 历史原型 v4

本系统结合 PR #1 新版交互重构规范（详见 [docs/业务改进总结.md](docs/业务改进总结.md)）及 **`ai-edu-workflow-kb` 教培 AI 落地 SOP 与合规规范**构建，采用 **“代码与客户数据物理隔离（我方建流程、客户自持数据）”** 架构：

- **前端工作台**：零构建纯原生前端（普鲁士蓝 `#0F4C81` 设计系统，`index.html` + `styles.css` + `app.js`），已移除外网 CDN 字体依赖，无需 Node.js / npm，内网离线秒开。
- **后端引擎**：Python `FastAPI` + 9 表规范化 `SQLite`（支持通过 `PHYSFLOW_DATA_DIR` 挂载独立客户数据目录 `client_data/`）。
- **核心能力（已实现 v4）**：
  1. **3 导航组 / 8 模块业务工作台**：覆盖运营闭环（总览驾驶舱、3 阶段学生业务流看板、双栏微信群监控收件箱）、主数据资产（成绩与结果学生库、在岗/离职交接保护教师库、物理考研择校库）与系统自动化（超时规则与告警中心、WeChat CLI 与 SOP 同步）。
  2. **微信群只读监控**：总结使用本地规则。`POST /api/wecom/remind` 只记录模拟企微提醒，`POST /api/hitl/{id}/approve` 仅记录人工复核。两者均拦截违规承诺（422），不写入聊天镜像、不外发。`POST /api/wechat/webhook` 可模拟提问与老师回复清零 SLA。
  3. **交接与归档**：在读带生未交接不能离职，重复学号不能归档（409）。从看板关联归档会移出在读列表，保留来源渠道、介绍人和教师关联。旧版 v4 库启动时补充成果表两列，历史未知值留空。

旧版重置和全量保存仅供临时回归脚本使用。不得用客户库演示、重置或测试升级。

> 全系统架构蓝图见：[docs/架构图_全系统蓝图与零碰数据部署.png](docs/架构图_全系统蓝图与零碰数据部署.png)
>
> 历史说明：[DEPLOY_AND_HOSTING.md](DEPLOY_AND_HOSTING.md)
