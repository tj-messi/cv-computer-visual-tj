"""Isolated, loopback-only PhysFlow Stage 1 server for WeChatauto fixtures.

This does not change the production/replay validation rules. It only starts the
existing ``create_app`` on a dedicated temporary directory so a collector can
be exercised over real HTTP without touching ``client_data/``.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import tempfile
import threading
import time
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1] / "fde-workflow-prototype"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


class PhysFlowHarness:
    """Run the unmodified Stage 1 app with fresh keys and an isolated directory."""

    def __init__(self, *, sla_seconds: int = 3, scan_seconds: float = 0.1, clock=None,
                 admin_key: str | None = None, enable_group_c: bool = False):
        if not (1 <= sla_seconds <= 86400):
            raise ValueError("sla_seconds must be 1..86400")
        if not (0.1 <= scan_seconds <= 60):
            raise ValueError("scan_seconds must be 0.1..60")
        self.sla_seconds = sla_seconds
        self.scan_seconds = scan_seconds
        self.clock = clock or time.time
        self.admin_key = admin_key
        self.enable_group_c = enable_group_c
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._server = None
        self._thread: threading.Thread | None = None
        self._sock = None
        self._old_env: dict[str, str | None] = {}
        self.port: int | None = None
        self.monitor = None
        self.keys: dict[str, str] = {}

    def __enter__(self) -> "PhysFlowHarness":
        from backend.main import create_app
        from backend.monitor import Monitor
        import uvicorn

        self._tmp = tempfile.TemporaryDirectory(prefix="physflow_wechatauto_")
        folder = Path(self._tmp.name)
        (folder / ".env").write_text(
            f"PHYSFLOW_SLA_SECONDS={self.sla_seconds}\n"
            f"PHYSFLOW_SCAN_SECONDS={self.scan_seconds}\n",
            encoding="utf-8",
        )
        for key, value in {
            "PHYSFLOW_MODE": "replay",
            "PHYSFLOW_DATA_DIR": str(folder.resolve()),
        }.items():
            self._old_env[key] = os.environ.get(key)
            os.environ[key] = value
        self.monitor = Monitor(self.clock)
        self.keys = {
            "admin": self.admin_key or secrets.token_hex(24),
            "collector": secrets.token_hex(24),
            "audit": secrets.token_hex(24),
        }
        app = create_app(self.monitor, dict(self.keys))
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=0,
            log_level="error",
            proxy_headers=False,
            access_log=False,
        )
        self._sock = config.bind_socket()
        self.port = self._sock.getsockname()[1]
        self._server = uvicorn.Server(config)
        server = self._server
        sock = self._sock
        self._thread = threading.Thread(
            target=lambda: asyncio.run(server.serve(sockets=[sock])),
            name="physflow-wechatauto-harness", daemon=True,
        )
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                self.stop()
                raise RuntimeError("PhysFlow test server did not start")
            time.sleep(0.02)
        if self.enable_group_c:
            # The stock Stage 1 seed treats C as an unbound lead. For a
            # three-group test only, turn it into a third bound group in this
            # disposable DB. The production/replay validation rules are untouched.
            with self.monitor.transaction() as (c, now):
                c.execute(
                    "UPDATE roster SET name=?, student=?, bound=?, entered=?, stage=3, "
                    "version=version+1 WHERE gid='C' AND bound IS NULL",
                    ("测试群C", "PF27003", now, now),
                )
                c.execute(
                    "DELETE FROM tasks WHERE gid='C' AND kind='call' AND status='pending'"
                )
        return self

    def apply_test_view(self, config) -> None:
        """Map the disposable Stage 1 display/student IDs to the real test groups.

        This only edits the temporary test database created by this harness. It
        removes unrelated seeded groups (e.g. the unbound C lead) and sets the
        roster/staff labels from config.display so the admin UI reflects the
        actual WeChat test groups, student and teacher.
        """
        active = [group.group_id for group in config.groups]
        marks = ",".join("?" for _ in active)
        with self.monitor.transaction() as (c, now):
            for table, column in (
                ("changes", "gid"), ("tasks", "gid"), ("rounds", "gid"),
                ("events", "group_id"), ("marks", "gid"), ("bindings", "gid"),
                ("drafts", "gid"), ("roster", "gid"),
            ):
                c.execute(f"DELETE FROM {table} WHERE {column} NOT IN ({marks})", tuple(active))
            # The Stage 1 seed creates unrelated plan/call demo tasks; hide them
            # so the admin only shows first-response tasks for the real groups.
            c.execute("DELETE FROM tasks WHERE kind IN ('call','plan')")
            for gid, view in getattr(config, "display", {}).items():
                group = config.group(gid)
                c.execute("UPDATE roster SET name=?, student=?, version=version+1 WHERE gid=?",
                          (view.name, view.student, gid))
                for member in group.members.values():
                    if member.sender_role == "teacher":
                        c.execute("UPDATE staff SET name=? WHERE id=?",
                                  (view.teacher, member.physflow_sender_id))

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise RuntimeError("PhysFlow test server did not stop")
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._server = self._thread = self._sock = None
        for key, old in self._old_env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._old_env.clear()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    @property
    def url(self) -> str:
        if self.port is None:
            raise RuntimeError("harness not started")
        return f"http://127.0.0.1:{self.port}"

    def request(self, method: str, path: str, payload: Any = None,
                token: str | None = None) -> tuple[int, Any]:
        if self.port is None:
            raise RuntimeError("harness not started")
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            headers = {"Content-Type": "application/json"}
            if token is not None:
                headers["Authorization"] = "Bearer " + token
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read()
            try:
                data = json.loads(raw) if raw else None
            except ValueError:
                data = raw.decode("utf-8", "replace")
            return response.status, data
        finally:
            conn.close()

    def state(self) -> dict:
        status, data = self.request("GET", "/api/state", token=self.keys["admin"])
        if status != 200:
            raise RuntimeError(f"state failed: {status} {data}")
        return data


class VirtualClock:
    """Monotonic virtual seconds so a capture can be replayed faster than real time."""

    def __init__(self, *, speed: float = 1.0, origin: int | None = None):
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.speed = float(speed)
        self.origin = int(time.time() if origin is None else origin)
        self._started = time.monotonic()

    def __call__(self) -> int:
        return self.origin + int((time.monotonic() - self._started) * self.speed)

    def wait_until(self, timestamp: int) -> None:
        while self() < timestamp:
            remaining = timestamp - self()
            time.sleep(max(0.005, min(0.05, remaining / self.speed)))
