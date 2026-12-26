# PhysFlow 离线回放验证

在应用目录运行，使用 Python 3.12、应用依赖、psutil、Playwright 和已安装的 Edge。仅回环 HTTP、临时 SQLite 和合成数据，不需要微信、外部模型或通知凭据。输出目录必须不存在。旧结构的演示库不做迁移，请另选空目录。

```powershell
$env:PYTHONFAULTHANDLER = '1'
python -B -X faulthandler scripts/approval_test.py
python -B -X faulthandler scripts/scale_replay.py all --out "$env:TEMP/physflow-$([guid]::NewGuid())"
python -B -X faulthandler scripts/replay_test.py
python -B -X faulthandler scripts/replay_ui.py
python -B -X faulthandler scripts/smoke_test.py
python -B -X faulthandler scripts/ui_smoke.py msedge
```

`all` 等于 A、B、C 各三次，UI 一次。可将 `all` 换成 `A`、`B`、`C` 或 `UI`，`--runs 1` 做单轮诊断。各轮生成 `result.json`，根目录有 `machine.json`。保留 Python 断言。最后两个命令只验证旧版回归，不支持新引擎结论。交互演示仍用 `python scripts/replay.py --speed 5`。

## 协议

- `backend/main.py` 注册 `backend/workflow.py` 的管理员命令。先 `POST /api/staff`、`/api/schools`，再 `/api/leads`（预留唯一群 ID，尚不采集）。`PATCH /api/people/{gid}/payment` 全款进入建群，`/setup` 的 `bound` 独立于三项进度，全部完成才转服务。调用样例及版本见 `scripts/scale_cases.py`。
- `POST /api/wechat/{webhook,heartbeat,watermark}` 仅接收。默认 `job=tutor`，可选 `planner`、`dean`。`collector/audit` 对应 `replay-admin`，`collector2/audit2` 对应 `replay-secondary`。凭据分别在隔离目录 `.env` 的 `PHYSFLOW_<ROLE>_KEY` 中设置，教师只读权限用 `PHYSFLOW_STAFF_<工号>`。交接按 `[since,until)`；发生于切换秒的消息按新岗位校验。`POST /api/resume` 要求管理员核验凭证。水位摘要按游标排序的精简 JSON 数组计算，字段按键排序，保留是否显式提交 job 的差别。
- `GET /api/state?page=0&size=6&task_page=0` 最多 25 人，队列每页 50 项，按当前学生页筛选；SLA 和人数是权限范围总数。`GET /api/people/{gid}?page=0` 按时间倒序每页 20 条，原文仅对授权角色可见。聊天摘要只做本地规则掩码，不用于真实外发。提醒只含脱敏工单和类型，管理员预览按教师每批最多 100 单，本地投递事务性消费一次。
- `r1/r2/r3` 控制答疑、规划教务、建群滞留告警。默认阈值依次为 120 秒、240 秒、5 天。禁用不删除原始计时。`rounds` 记录每轮截止、状态、超时和凭证；`merged` 是追问，不计有效轮次。回复时间等于截止视为准时。超时后补到早于截止的凭证会纠正误判，真实迟回保留 `late=1`。

## 数据与计时

- `approval_test.py` 单独跑临时库专项，不计入 A 的分母。同师双群批准后，心跳和水位均在 20 秒有效期内的暂时对账缺口只挂起整批，不能另批子集或投递；无关闲聊对账完毕可沿用原票。批准时 `approvals.content` 保存脱敏预览和成员快照，版本绑定任务、内容、截止、岗位和人员版本。每次写入核验快照，超时续报前先撤销失联票；隔离、停用、有效回复、交接、归档、改期或批次变化后须重审。旧版纯文本预览没有成员快照，启动时作废。另测待核中重启和消费后重启。规划、教务各以 239/240/255 秒独立核对真超时、迟回与第 60 秒回复补采三例。
- A：种子 2718。虚拟 7 天每天 4 个抽样窗口，100 个合成群，同一库另有咨询、回访、规划与物料推进。消息直接走 `Monitor.ingest`，业务操作走 HTTP。心跳、水位、重复投递不计入 11,200 条唯一消息。`rounds.csv` 是源剧本预先指定的轮次、首个观察点、补采后的实得；每轮在提问后 120 秒观察，再过 15 秒复核。规划教务在 120 秒前已回复。`reply_gap` 待核，`question_gap` 仅能定位群，`blind` 的源端水位也漏了末条回复，误判必须分列。`none` 才是首观察点可判定分母。报告不是连续在线 7 天的证明。总耗时包括初始化、逐轮比对和独立的 `contract()` 临时库 HTTP 专项。
- B：每次 8 个独立服务进程依次跑，固定 100 群同一答疑老师，短/长历史每群 0/100 条（历史是预装的合成闲聊，不计入写入吞吐）。19 时起四波，每波固定 300 请求/秒的开放式计划到达，8/16 个客户端线程；开看板额外每 60 个请求加一次 `/state`。每波 100 个事件、100 个水位、10 个同版本竞争、10 次详情、3 次违规审批，另加一次心跳。波间虚拟来源断线 45 秒，等真实后台巡检将 100 群全部降为待核才补采。末波 100 条迟回全核销。不是物理断网演练。
- B 的 `rps` 从首波至末波排空，含波间等待及 4 次心跳，不含建库和进程启停。`codes` 不含 4 次独立心跳。CSV 中 `queue_ms` 从计划到达到客户端线程接单；`service_roundtrip_ms` 从接单到读完响应。分位数为最近秩 P95/P99，`webhook` 单列，`writes` 含水位和成功的规划写，`read` 含详情和看板。`scan` 为后台 150 ms 定时间隔之外至巡检完成的滞后。Windows 取服务进程峰值工作集，其他平台取 25 ms 采样 RSS 峰值。参考值只作标定，不能把计划到达率当成可持续吞吐。
- C：真实墙钟下登记 2 秒、5 秒两单，停止 HTTP 后直接只读核库。第一单由后台巡检到期，第二单在进程停止时跨截止，换新进程在首个 HTTP 请求前检查补扫。无加速。
- UI：100 群、10,100 条，1440×900 和 390×844 两端分别验证管理员正控、A 群与其他在岗教师负控、翻页和存储。没有真实微信、真实外发或飞书未直读项目的验收结论。
