"""Bridge-side client that starts and talks to the local semantic service."""
from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVICE = HERE / "semantic_service.py"
DEFAULT_MODEL = HERE / "models" / "bge-small-zh-v1.5"


class SemanticVerifier:
    def __init__(self, *, python: str | None = None, model_path: str | None = None,
                 answer_threshold: float = 0.50, uncertain_threshold: float = 0.36):
        self.python = python or os.environ.get("PHYSFLOW_SEMANTIC_PYTHON") or str(
            Path(sys.base_prefix) / "python.exe")
        self.model_path = model_path or str(DEFAULT_MODEL)
        self.answer_threshold = float(answer_threshold)
        self.uncertain_threshold = float(uncertain_threshold)
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.stderr = ""

    def __enter__(self) -> "SemanticVerifier":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        if self.port is not None:
            return
        if not Path(self.python).exists():
            raise RuntimeError(f"semantic Python not found: {self.python}")
        if not Path(self.model_path).exists():
            raise RuntimeError(f"semantic model not found: {self.model_path}")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [self.python, "-u", str(SERVICE), "--port", "0", "--model", self.model_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            errors="replace", bufsize=1, creationflags=flags,
        )
        line_queue: queue.Queue[str] = queue.Queue(maxsize=1)

        def read_first() -> None:
            try:
                line_queue.put((self.proc.stdout.readline() if self.proc.stdout else ""))
            except Exception as exc:  # pragma: no cover - defensive
                line_queue.put("")

        threading.Thread(target=read_first, daemon=True).start()
        try:
            line = line_queue.get(timeout=90)
        except queue.Empty:
            self.stop()
            raise RuntimeError("semantic service did not become ready in 90s")
        if not line:
            code = self.proc.poll()
            try:
                self.stderr = self.proc.stderr.read() if self.proc.stderr else ""
            except Exception:
                self.stderr = ""
            self.stop()
            raise RuntimeError(f"semantic service failed to start (exit {code}): {self.stderr[:500]}")
        try:
            ready = json.loads(line)
            self.port = int(ready["port"])
        except Exception as exc:
            self.stop()
            raise RuntimeError(f"bad semantic service ready line: {line!r} ({exc})")

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        self.port = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        finally:
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()
                except Exception:
                    pass

    def classify(self, questions: list[str], reply: str) -> dict:
        if self.port is None:
            raise RuntimeError("semantic verifier not started")
        payload = {
            "questions": questions,
            "reply": reply,
            "answer_threshold": self.answer_threshold,
            "uncertain_threshold": self.uncertain_threshold,
        }
        conn = HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.request("POST", "/classify", body=body,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            data = json.loads(raw) if raw else None
            if response.status != 200:
                raise RuntimeError(f"semantic service HTTP {response.status}: {data}")
            return data
        finally:
            conn.close()


def open_semantic_verifier(config):
    """Return a context manager yielding a verifier, or None when disabled."""
    if getattr(config, "provider", "off") == "off":
        return contextlib.nullcontext(None)
    if config.provider != "local":
        raise ValueError(f"unsupported semantic provider: {config.provider}")
    return SemanticVerifier(
        python=getattr(config, "python", None),
        model_path=getattr(config, "model_path", None),
        answer_threshold=config.answer_threshold,
        uncertain_threshold=config.uncertain_threshold,
    )
