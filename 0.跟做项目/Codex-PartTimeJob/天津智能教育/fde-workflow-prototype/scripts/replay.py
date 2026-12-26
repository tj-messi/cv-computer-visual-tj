"""Launch an isolated two-group simulation. All requests go to our own bound socket."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import secrets
import sys
import tempfile
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.main import create_app
from backend.monitor import Monitor, SOURCE, digest


def event(gid, cursor, at, text, kind="question", teacher="t1"):
    reply = kind == "teacher_reply"
    return dict(source_account=SOURCE, group_id=gid, message_id=f"msg-{cursor}", cursor=cursor,
                event_ts=at, event=kind, text=text, sender_role="teacher" if reply else "student",
                sender_id=teacher if reply else {"A": "PF27001", "B": "PF27002"}[gid])


def mark(gid, history, now):
    return dict(source_account=SOURCE, group_id=gid, through_ts=now,
                cursor=len(history), digest=digest(history))


def timeline(start):
    # Source truth is independent of what has reached the collector.
    return {
        "A": [(0, event("A", 1, start, "微扰展开时，简并态的基底怎么选？")),
              (150, event("A", 2, start + 60, "先在简并子空间内对角化，再选取基底。", "teacher_reply"))],
        "B": [(0, event("B", 1, start, "老师，电势的边界条件该怎么确定？")),
              (35, event("B", 2, start + 35, "导体表面是不是等势面？")),
              (210, event("B", 3, start + 210, "是的，静电平衡时同一导体为等势体。", "teacher_reply"))],
    }


def report(post, schedule, start, now, sent):
    post("heartbeat", {"source_account": SOURCE})
    for gid, stream in schedule.items():
        history = [msg for _, msg in stream if msg["event_ts"] <= now]
        for delay, msg in stream:
            key = gid, msg["message_id"]
            if now >= start + delay and key not in sent:
                post("webhook", msg)
                sent.add(key)
        post("watermark", mark(gid, history, now))


def serve(folder, port, speed, admin, *, on_ready=None):
    os.environ.update(PHYSFLOW_MODE="replay", PHYSFLOW_DATA_DIR=str(folder))
    origin = int(time.time())
    wall = time.monotonic()
    monitor = Monitor(time.time if speed == 1 else lambda: origin + int((time.monotonic() - wall) * speed))
    keys = {role: secrets.token_hex(32) for role in ("collector", "audit")}
    keys["admin"] = admin
    app = create_app(monitor, keys)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                            proxy_headers=False, access_log=False)
    sock = config.bind_socket()
    port = sock.getsockname()[1]
    server = uvicorn.Server(config)
    stop = threading.Event()

    def post(channel, data):
        client = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            key = keys["audit" if channel == "watermark" else "collector"]
            client.request("POST", "/api/wechat/" + channel, body=json.dumps(data),
                           headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
            response = client.getresponse()
            response.read()
            if response.status != 200:
                raise RuntimeError("采集已转待核")
        finally:
            client.close()

    def run():
        while not server.started:
            if stop.wait(0.05):
                return
        if on_ready:
            on_ready(server, port)
        print(f"PhysFlow · http://127.0.0.1:{port}/ · {speed}x · Ctrl+C 退出", flush=True)
        with monitor.transaction() as (c, _):
            start = c.execute("SELECT started FROM runtime").fetchone()[0]
        schedule, sent = timeline(start), set()
        while not stop.is_set():
            try:
                report(post, schedule, start, int(monitor.clock()), sent)
            except (OSError, RuntimeError):
                if not stop.is_set():
                    print("回放暂停，请核对来源及绑定。", flush=True)
                return
            stop.wait(3 / speed)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        server.run(sockets=[sock])
    finally:
        stop.set()
        worker.join()
        sock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--speed", type=int, choices=[1, 5, 10], default=1)
    parser.add_argument("--directory", type=Path, help="Dedicated replay directory; real time only")
    args = parser.parse_args()
    if args.directory and args.speed != 1:
        parser.error("Accelerated runs must use disposable data")
    password = getpass.getpass("设置本次管理员口令（至少 8 位可见 ASCII，不回显）：")
    if len(password) < 8 or not all(33 <= ord(ch) <= 126 for ch in password):
        parser.error("Use at least eight visible ASCII characters")
    try:
        if args.directory:
            serve(args.directory.resolve(), args.port, args.speed, password)
        else:
            with tempfile.TemporaryDirectory(prefix="physflow_replay_") as folder:
                serve(Path(folder), args.port, args.speed, password)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
