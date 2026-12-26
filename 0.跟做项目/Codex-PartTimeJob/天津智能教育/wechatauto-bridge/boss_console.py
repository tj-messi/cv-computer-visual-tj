"""One-click boss console: daily report UI + live WeChat group monitor."""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_dotenv() -> dict[str, str]:
    try:
        from dotenv import dotenv_values
        return {k: (v or "") for k, v in dotenv_values(HERE / ".env").items()}
    except Exception:
        return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766, help="daily report UI port")
    parser.add_argument("--sla", type=int, default=120)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--no-monitor", action="store_true")
    args = parser.parse_args(argv)

    env = os.environ.copy()
    env.update(load_dotenv())
    env["PYTHONUTF8"] = "1"
    env.setdefault("DAILY_REPORT_ADMIN_KEY", "PhysFlowLive2026!")
    env.setdefault("PHYSFLOW_BRIDGE_ADMIN_KEY", env["DAILY_REPORT_ADMIN_KEY"])
    semantic_python = HERE / ".semantic-venv" / "Scripts" / "python.exe"
    if semantic_python.exists():
        env.setdefault("PHYSFLOW_SEMANTIC_PYTHON", str(semantic_python))

    children: list[subprocess.Popen] = []
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        daily = subprocess.Popen(
            [sys.executable, "-u", str(HERE / "daily_report.py"), "serve", "--port", str(args.port)],
            cwd=str(HERE), env=env,
        )
        children.append(daily)
        print(f"群聊日报工作台：http://127.0.0.1:{args.port}/", flush=True)
        print("日报工作台访问口令：" + env["DAILY_REPORT_ADMIN_KEY"], flush=True)
        if not args.no_monitor:
            monitor = subprocess.Popen(
                [sys.executable, "-u", str(HERE / "wechatauto_bridge.py"),
                 "--config", str(HERE / "config.json"), "live",
                 "--sla", str(args.sla), "--interval", "1.0",
                 "--state", str(HERE / "state" / "live-boss.json")],
                cwd=str(HERE), env=env,
            )
            children.append(monitor)
            print("PhysFlow 实时监控口令：" + env["PHYSFLOW_BRIDGE_ADMIN_KEY"], flush=True)
        if not args.no_open:
            time.sleep(1.5)
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
        print("老板端已启动；按 Ctrl+C 可同时停止两个服务。", flush=True)
        while True:
            time.sleep(1)
            if any(p.poll() is not None for p in children):
                print("有一个子服务已退出；老板端停止。", flush=True)
                return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=8)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
