# PhysFlow 测试、部署与后台挂起指南

> 历史 v4 指引，仅供对照。Stage 1 只运行 [README.md](README.md) 中的本机回放，不运行下列部署、升级、重置或外网转发命令。

> **适用对象**：协作开发人员（GitHub 分支联调）与教培机构本地管理员（本地主机常驻挂起）。  
> **核心原则**：代码目录与客户数据目录物理隔离（`PHYSFLOW_DATA_DIR`），**不上阿里云、数据 100% 留本地、升级更新绝不覆盖客户数据库**。

---

## 一、 环境准备（仅需 Python 3.10+）

本系统前端采用零构建原生 ES Module（**不需要安装 Node.js / npm**），只需安装 3 个 Python 依赖包：

```bash
cd apps/fde-workflow-prototype
pip install -r requirements.txt
```

---

## 二、 测试方法（交付前必跑）

### 1. 一键自动化冒烟测试（零侵入，不影响线上库）
脚本会自动启动一个临时随机端口和临时隔离 9 表数据库，完整校验静态资源（无外部字体 CDN）、8 个在读学生 / 12 个往届成果 / 8 名教师 / 8 所院校初始状态、`PUT /api/state` 往返落库、学员建档归档（含学号重复 409 拦截）、教师离职在读学员交接保护（HTTP 409 + 一键交接）、企微手动提醒 PII 脱敏与红线拦截、WeChat Webhook 提问与老师回复清零，以及 `/api/reset` 重置：

```bash
python scripts/smoke_test.py
```

看到输出 **`ALL_SMOKE_TESTS_PASSED`** 且退出码为 `0` 即表示全栈接口与逻辑正常。

### 2. 人工前端功能验收清单
启动服务后打开 `http://127.0.0.1:8765/index.html`：
1. **3 阶段学生业务流看板**：查看 `1 咨询缴费` → `2 建群（择校/课程开通/快递物料）` → `3 服务（规划+答疑）` 看板与列表切换，点击卡片打开右侧学生档案抽屉测试保存及阶段推进。
2. **微信群监控收件箱**：在双栏收件箱查看 AI 聊天总结与只读群消息流；点击 **「刷新总结」** 与底部 **「通过企业微信提醒答疑」**（验证 PII 自动脱敏并持久化至数据库）。
3. **主数据资产库**：切换 **「学生数据库（往届结果）」「教师数据库（在岗/离职交接）」「择校数据库」**，测试将教师设为离职时在读学员一键交接给在岗同事。
4. **顶栏「PII 脱敏」与「模拟学生提问」**：开启 PII 脱敏并刷新页面确认状态持久化，点击模拟提问查看超时待回复状态与告警日志联动。

---

## 三、 本地后台挂起常驻方法（4 种方式任选）

### 方式 1：Windows 本地主机一键后台挂起（推荐办公室电脑使用）

关掉命令行窗口也不会退出，进程 PID 与日志统一落在 `client_data/`：

```powershell
# 启动并后台挂起（默认监听 0.0.0.0:8765，局域网同事也能打开）
powershell -ExecutionPolicy Bypass -File scripts\start_background.ps1

# 查看运行状态与实时日志
Get-Content client_data\logs\server.err.log -Tail 20

# 停止后台服务
powershell -ExecutionPolicy Bypass -File scripts\stop_background.ps1
```

> **局域网访问提示**：同 Wi-Fi 下其他老师访问 `http://主机内网IP:8765/index.html`。若被 Windows 防火墙拦截，在管理员 PowerShell 放行 8765 端口一次即可：  
> `New-NetFirewallRule -DisplayName "PhysFlow-8765" -Direction Inbound -Protocol TCP -LocalPort 8765 -Action Allow`

#### Windows 开机自启（防重启断服）
打开 `Win + R` 输入 `taskschd.msc`（任务计划程序）→ 创建基本任务 → 触发器选 **「计算机启动时」** → 操作选启动程序：
- 程序：`powershell.exe`
- 参数：`-ExecutionPolicy Bypass -WindowStyle Hidden -File "D:\你的路径\fde-workflow-prototype\scripts\start_background.ps1"`

---

### 方式 2：Linux / macOS 本地服务器 `nohup` 挂起

```bash
chmod +x scripts/start_background.sh scripts/stop_background.sh

# 后台挂起（默认端口 8765，可通过 PORT=9000 ./scripts/start_background.sh 自定义）
./scripts/start_background.sh

# 查看日志
tail -f client_data/logs/server.err.log

# 停止服务
./scripts/stop_background.sh
```

---

### 方式 3：Linux 生产级 `systemd` 服务挂起（推荐独立本地服务器）

创建 `/etc/systemd/system/physflow.service`（替换其中的路径与用户名）：

```ini
[Unit]
Description=PhysFlow FDE 5.4 Workflow & WeChat Monitor
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/opt/physflow-deploy/app
Environment="PHYSFLOW_DATA_DIR=/opt/physflow-deploy/client_data/db"
ExecStart=/usr/bin/python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8765
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

启用并常驻运行：
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now physflow
sudo systemctl status physflow
```

---

### 方式 4：Docker Compose 一键挂起（代码与数据卷隔离）

```bash
docker compose up -d --build
# 查看日志：docker compose logs -f
# 停止服务：docker compose down
```
所有数据库会自动保存在宿主机 `./client_data/db/physflow.db`，容器重建数据不丢。

---

## 四、 外出 / 跨校区“转接出网页”（不用阿里云存数据）

1. **纯内部低成本方案（¥0/年）**：在本地主机和老师手机/分校区电脑安装 `Tailscale` 或 `蒲公英` 异地组网，直接用虚拟内网 IP 访问 `:8765/index.html`。
2. **标准公网 HTTPS 域名方案（约 ¥100/年）**：
   - 本地主机运行 [deploy/frpc.toml](deploy/frpc.toml)（将 `127.0.0.1:8765` 加密映射到极简转发节点，云端零数据落盘）；
   - 极简转发节点运行 `frps` + [deploy/Caddyfile](deploy/Caddyfile) 自动申请 HTTPS 证书，即可通过 `https://ai.机构域名.com` 在手机浏览器直接打开。

---

## 五、 零碰数据更新升级方法

1. **联网主机一键更新（Windows）**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\update.ps1
   ```
   脚本会自动：**① 备份 `physflow.db` 到 `client_data/backups/` → ② 停服务 → ③ 拉取最新 `app` 代码 → ④ 重启挂起**，全程绝不覆盖 `client_data/`。
2. **纯断网内网主机**：把新版代码压缩包覆盖解压到代码目录（不要删 `client_data/`），再重新执行后台启动脚本即可，后端启动时会自动检测并平滑迁移 SQLite 字段。
