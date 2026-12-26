"""Stage 1 adversarial acceptance tests. Runs only on disposable loopback servers."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
import tempfile
import threading
import time
import unittest
from queue import Queue
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import uvicorn
from replay import SOURCE, Monitor, create_app, event, mark, report, serve, timeline

START = 1800000000
MARKER = "B_PRIVATE_" + secrets.token_hex(8)


class Scenario:
    def __init__(self):
        self.now = START
        self.keys = {k: secrets.token_hex(24) for k in ("admin", "collector", "audit", "A")}
        self.stream = timeline(START)
        self.stream["B"][0][1]["text"] = MARKER
        self.sent = set()

    @contextmanager
    def running(self, directory):
        with patch.dict(os.environ, PHYSFLOW_MODE="replay", PHYSFLOW_DATA_DIR=directory):
            self.monitor = Monitor(lambda: self.now)
            config = uvicorn.Config(create_app(self.monitor, self.keys), host="127.0.0.1", port=0,
                                    log_level="error", proxy_headers=False)
            sock = config.bind_socket()
            self.port = sock.getsockname()[1]
            self.base = f"http://127.0.0.1:{self.port}"
            server = uvicorn.Server(config)
            worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
            worker.start()
            try:
                for _ in range(120):
                    if server.started or not worker.is_alive():
                        break
                    time.sleep(0.05)
                assert server.started
                yield self
            finally:
                server.should_exit = True
                worker.join(8)
                sock.close()
                assert not worker.is_alive()

    def request(self, path="state", body=None, method=None, role="admin", status=200, headers=None):
        client = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            client.request(method or ("POST" if body is not None else "GET"), "/api/" + path,
                           body=None if body is None else json.dumps(body),
                           headers={"Content-Type": "application/json",
                                    "Authorization": "Bearer " + self.keys.get(role, ""), **(headers or {})})
            response = client.getresponse()
            raw = response.read()
            assert response.status == status, (path, response.status, raw[:120])
            if role != "admin":
                assert MARKER.encode() not in raw
            if status == 200:
                assert response.headers.get("Cache-Control") == "no-store"
                return json.loads(raw)
        finally:
            client.close()

    def post(self, channel, body, status=200):
        result = self.request("wechat/" + channel, body, role="audit" if channel == "watermark"
                              else "collector", status=status)
        if status == 200:
            assert set(result) == {"receipt"}
            return result["receipt"]

    def advance(self, delta):
        self.now = START + delta
        report(self.post, self.stream, START, self.now, self.sent)

    def batch(self):
        item, = self.request()["batches"]
        assert MARKER not in item["content"]
        return {k: v for k, v in item.items() if k != "ids"}


def tasks(state, kind="first"):
    rows = [t for t in state["tasks"] if t["kind"] == kind]
    assert len(rows) == len({t["gid"] for t in rows}), "Use round keys for multi-round cases"
    return {t["gid"]: t["status"] for t in rows}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="physflow_test_")
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name
        self.s = Scenario()

    def test_shutdown_drains_active_scan(self):
        Path(self.folder,".env").write_text("PHYSFLOW_SCAN_SECONDS=0.1\n",encoding="utf8")
        engine=Monitor()
        app=create_app(engine,self.s.keys)
        started=threading.Event()
        finished=threading.Event()

        def slow_scan():
            with engine.transaction() as (c,_):
                started.set()
                time.sleep(.2)
                c.execute("SELECT scanned FROM runtime").fetchone()
                finished.set()

        async def stop_while_scanning():
            async with app.router.lifespan_context(app):
                engine.tick=slow_scan
                self.assertTrue(await asyncio.to_thread(started.wait,3))
            self.assertTrue(finished.is_set())
            self.assertIsNone(engine.connection)

        with patch.dict(os.environ, PHYSFLOW_MODE="replay",PHYSFLOW_DATA_DIR=self.folder):
            asyncio.run(stop_while_scanning())

    def test_safety(self):
        folder = Path(self.folder)
        db = folder / "physflow.db"
        for invalid in ("relative", str(Path(__file__).resolve().parents[1]),str(folder/"client_data")):
            with patch.dict(os.environ, PHYSFLOW_MODE="replay", PHYSFLOW_DATA_DIR=invalid):
                with self.assertRaises(RuntimeError), Monitor().open():
                    pass
        with patch.dict(os.environ, PHYSFLOW_MODE="live", PHYSFLOW_DATA_DIR=self.folder):
            with self.assertRaises(RuntimeError), Monitor().open():
                pass
            self.assertFalse(db.exists())
            with sqlite3.connect(db) as c:
                c.execute("CREATE TABLE customer_stub(id)")
            c.close()
            before = db.read_bytes()
            for mode in ("live", "replay"):
                os.environ["PHYSFLOW_MODE"] = mode
                with self.assertRaises(RuntimeError), Monitor().open():
                    pass
                self.assertEqual(before, db.read_bytes())

    def test_untrusted_order(self):
        q = event("A",1,START,"同秒")
        reply = event("A",2,START,"答复","teacher_reply")
        for mode in ("hole","digest","before_due"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, Scenario().running(tmp) as s:
                s.now+=120
                s.post("heartbeat",dict(source_account=SOURCE))
                msgs=[q]
                if mode!="before_due":
                    msgs.append(dict(reply,cursor=3 if mode=="hole" else 2))
                for m in msgs:
                    s.post("webhook",m)
                proof=mark("A",msgs,s.now-1 if mode=="before_due" else s.now)
                if mode=="digest":
                    proof["digest"]="0"*64
                s.post("watermark",proof)
                self.assertEqual(tasks(s.request()),{"A":"review"})
                self.assertEqual(len(s.request()["batches"][0]["ids"]),2)

    def test_real_launcher_no_browser(self):
        ready = Queue()
        with patch.dict(os.environ):
            worker = threading.Thread(target=serve, args=(Path(self.folder), 0, 10, self.s.keys["admin"]),
                                      kwargs={"on_ready": lambda server, port: ready.put((server, port))})
            worker.start()
            server, self.s.port = ready.get(timeout=10)
            try:
                time.sleep(13)
                state = self.s.request()
                self.assertTrue(0 <= state["now"] - state["runtime"]["beat"] <= 10)
                self.assertEqual(tasks(state), {"A": "review", "B": "overdue"})
                self.assertEqual(len(state["batches"][0]["ids"]), 3)
                self.assertFalse(state["inbox"])
            finally:
                server.should_exit = True
                worker.join(8)
                self.assertFalse(worker.is_alive())

    def test_api(self):
        with self.s.running(self.folder) as s:
            s.request(role="unknown", status=401)
            s.request(headers={"Origin": "http://other.invalid"}, status=403)
            s.request(role="collector", status=403)
            s.request("state", {}, "PUT", status=405)
            s.request("reset", {}, status=404)
            s.request("wechat/watermark", {}, role="collector", status=403)
            s.request("people/A", {}, "PATCH", role="A", status=403)
            s.advance(0)
            self.assertIn(MARKER, json.dumps(s.request("people/B")))
            self.assertNotIn(MARKER, json.dumps(s.request()))
            s.request("people/B", role="A", status=403)
            s.request(headers={"Host":"other.invalid"}, status=400)
            self.assertEqual([p["gid"] for p in s.request(role="A")["people"]], ["A"])
            cmd = {"version": 1, "kind": "plan", "title": "周测复盘", "seconds": 10}
            s.request("people/B/tasks", cmd)
            s.request("people/B/tasks", cmd, status=409)
            s.request("people/C/tasks", dict(cmd, kind="call"))
            self.assertEqual(len(s.request()["tasks"]), 6)
            with self.assertRaises(OSError), Monitor().open():
                pass

    def test_invalid_source(self):
        base = event("A", 1, START, "同名")
        for body in [{k: v for k, v in base.items() if k != attr} for attr in base] + [
                dict(base, sender_id="同名"), dict(base, group_id="同名群"),
                dict(base, sender_role="teacher"), dict(base, source_account="unbound"),
                dict(base, group_id="B"), dict(base,extra="unknown"), dict(base, event="teacher_reply")]:
            with self.subTest(fields=body.keys()), tempfile.TemporaryDirectory() as path, self.s.running(path) as s:
                s.post("webhook", body, 422)
                target = body.get("group_id")
                s.post("webhook", dict(base,group_id=target or "A"), 409)
                state = s.request()
                self.assertEqual(state["runtime"]["paused"], int(target not in ("A","B")))
                if target in ("A","B"):
                    self.assertTrue(next(p["paused"] for p in state["people"] if p["gid"] == target))
                self.assertFalse(tasks(s.request()))
        with self.s.running(self.folder) as s:
            s.advance(0)
            s.request("people/A", {"action": "archive", "version": 1}, "PATCH")
            s.post("webhook", base, 422)
            self.assertEqual(tasks(s.request()), {"A": "archived", "B": "pending"})

    def test_heartbeat_is_not_evidence(self):
        with self.s.running(self.folder) as s:
            s.advance(0)
            s.now += 120
            s.post("heartbeat", {"source_account": SOURCE})
            self.assertEqual(tasks(s.request()), {"A": "review", "B": "review"})
            s.advance(120)
            state = s.request()
            self.assertEqual(state["runtime"]["beat"], s.now)
            self.assertEqual(tasks(state), {"A": "review", "B": "overdue"})
            self.assertEqual(len(state["batches"][0]["ids"]), 3)
            self.assertEqual(len(state["tasks"]), 4)
            s.advance(150)
            self.assertEqual(tasks(s.request()), {"A": "done", "B": "overdue"})
            s.advance(210)
            state = s.request()
            self.assertEqual(tasks(state), {"A": "done", "B": "done"})
            for kind in ("call", "plan"):
                task, = [t for t in state["tasks"] if t["kind"] == kind]
                self.assertEqual(task["status"], "overdue")
                body = dict(version=task["version"], kind=kind, evidence="已核对")
                path = "tasks/" + task["id"]
                s.request(path, dict(body, kind="call" if kind == "plan" else "plan"), "PATCH", status=409)
                s.request(path, body, "PATCH")
                s.request(path, body, "PATCH", status=409)
            self.assertFalse(s.request()["batches"])
            print("T120 heartbeat=live A=review B=1_overdue merged=3->1 T150 A=done T210 independent=2")

    def test_order_and_restart(self):
        stream = [event("A", 1, START, "同名"), event("A", 2, START+1, "追问"),
                  event("A", 3, START+5, "旧回复", "teacher_reply"),
                  event("A", 4, START+6, "新一轮"), event("A", 5, START+7, "闲聊", "other")]
        with self.s.running(self.folder) as s:
            s.now += 130
            s.post("heartbeat", {"source_account": SOURCE})
            for n in (4, 3, 1, 2, 0):
                s.post("webhook", stream[n])
            s.post("watermark", mark("A", stream, s.now))
            b = event("B", 1, START, "同名")
            s.post("webhook", b)
            s.post("watermark", mark("B", [b], s.now))
            state = s.request()
            self.assertCountEqual([(t["gid"], t["status"]) for t in state["tasks"] if t["kind"]=="first"],
                                  [("A", "done"), ("B", "overdue"), ("A", "overdue")])
            self.assertEqual(len(state["batches"][0]["ids"]), 4)
            s.request("approve", s.batch())
            approved = s.batch()
            s.request("local-inbox", approved)
        with self.s.running(self.folder) as s:
            self.assertEqual(s.post("webhook", stream[0]), "duplicate")
            self.assertFalse(s.request()["batches"])
            s.request("local-inbox", approved, status=409)
            self.assertEqual(len(s.request()["inbox"]), 1)
            s.post("webhook", dict(stream[0], text="冲突"), 422)
            self.assertTrue(s.request()["people"][0]["paused"])

    def test_local_receiver(self):
        for action in ("handover", "archive", "reply", "disconnect"):
            self.s = Scenario()
            with self.subTest(action=action), tempfile.TemporaryDirectory() as path, self.s.running(path) as s:
                s.sent.clear()
                s.advance(150)
                batch = s.batch()
                s.request("local-inbox", batch, status=409)
                s.request("approve", dict(batch, content="保 分"), status=422)
                s.request("approve", batch)
                approved = s.batch()
                s.request("local-inbox", dict(approved, content="保过"), status=422)
                s.request("local-inbox", dict(approved, content="changed"), status=409)
                if action == "reply":
                    s.advance(210)
                elif action == "disconnect":
                    s.now += 30
                else:
                    s.request("people/B", dict(action=action, owner="t2", version=1), "PATCH")
                s.request("local-inbox", approved, status=409)
                self.assertEqual(s.request()["inbox"], [])
                if action == "disconnect":
                    self.assertEqual(tasks(s.request())["B"], "review")
                    s.advance(180)
                    self.assertIsNone(s.batch()["ticket"])
                    s.request("local-inbox", approved, status=409)
        self.s = Scenario()
        with self.s.running(self.folder) as s:
            s.sent.clear()
            s.advance(150)
            s.request("approve", s.batch())
            approved = s.batch()
            s.request("local-inbox", approved)
            s.request("local-inbox", approved, status=409)
            inbox = s.request()["inbox"]
            self.assertEqual(len(inbox), 1)
            self.assertNotIn(MARKER, json.dumps(inbox))
        print("LOCAL_INBOX unauthorized=0 stale=0 redline=0 approved=1 duplicate=0 marker_leak=0")

    def test_no_browser_tick(self):
        # Test configuration, not an application credential.
        Path(self.folder, ".env").write_text("PHYSFLOW_SCAN_SECONDS=0.15\nPHYSFLOW_SLA_SECONDS=2\n", encoding="utf8")
        with self.s.running(self.folder) as s:
            s.advance(0)
            self.assertEqual(s.request()["runtime"]["sla"], 2)
            s.now += 30
            time.sleep(.55)
            with s.monitor.transaction() as (c, _):
                self.assertEqual(c.execute("SELECT scanned FROM runtime").fetchone()[0], s.now)
                self.assertEqual(c.execute("SELECT status FROM tasks WHERE kind='call'").fetchone()[0], "overdue")
            self.assertEqual(tasks(s.request(), "call"), {"C": "overdue"})
            self.assertEqual(tasks(s.request()), {"A": "review", "B": "review"})
        self.s.now += 40
        with self.s.running(self.folder) as s:
            self.assertEqual(tasks(s.request(), "plan"), {"A": "overdue"})
            self.assertFalse(s.request()["inbox"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
