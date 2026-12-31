"""Local open-source semantic relevance service for PhysFlow.

Run with the base Python that has torch/transformers (not the bridge venv):

    D:\Anaconda3\python.exe semantic_service.py --port 0

The model is BAAI/bge-small-zh-v1.5 (open source, MIT), downloaded locally from
ModelScope. It never sends chat text off this machine. The service exposes only
loopback HTTP endpoints /health and /classify.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "models" / "bge-small-zh-v1.5"

# Pure pleasantries / acknowledgements / "busy" messages carry no answer.
_ACK = re.compile(
    r"^(好的?|好吧|嗯+|哦+|噢+|收到|知道了|明白了?|了解|行|可以|稍等|等会|等一下|"
    r"马上|在忙|刚刚在忙|刚在忙|刚看到|回头|待会|晚点|马上来|马上回|现在忙|"
    r"现在不方便|谢谢|辛苦|ok|okay)[啊呀吧呢哈。.!！?？~～\s]*$", re.I)
_BUSY = re.compile(r"(在忙|稍等|等一下|等会儿|等一会|待会|回头|刚看到|马上来|马上回|晚点回|现在不方便)")
_CJK_ALNUM = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
_STOP_CHARS = set("的老师吗呢吧啊呀请问题怎么什么是不是可以这个那个有和与及在时")


def _clean(text: str) -> str:
    return _CJK_ALNUM.sub("", (text or "").lower())


def _bigrams(text: str) -> set[str]:
    s = _clean(text)
    return {s[i:i + 2] for i in range(len(s) - 1)
            if not (s[i] in _STOP_CHARS and s[i + 1] in _STOP_CHARS)}


def lexical_overlap(question: str, reply: str) -> float:
    qb = _bigrams(question)
    if not qb:
        return 0.0
    return len(qb & _bigrams(reply)) / len(qb)


def rule_non_answer(reply: str) -> tuple[bool, str]:
    text = (reply or "").strip()
    clean = _clean(text)
    if len(clean) < 2:
        return True, "无实质文字内容"
    if _ACK.fullmatch(text):
        return True, "寒暄/确认/忙碌等无答案内容"
    if _BUSY.search(text) and len(clean) < 24:
        return True, "寒暄/确认/忙碌等无答案内容"
    return False, ""


class SemanticVerifier:
    def __init__(self, model_path: str | os.PathLike[str] = DEFAULT_MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self._model = AutoModel.from_pretrained(str(model_path), local_files_only=True).eval()
        self.model_path = str(model_path)

    def _embed(self, texts: list[str]):
        torch = self._torch
        batch = self._tokenizer(texts, padding=True, truncation=True, max_length=512,
                                return_tensors="pt")
        with torch.no_grad():
            out = self._model(**batch)
        # BGE v1.5 uses the CLS representation; normalize for cosine similarity.
        v = out.last_hidden_state[:, 0]
        return torch.nn.functional.normalize(v, dim=-1)

    def classify(self, questions: list[str], reply: str,
                 answer_threshold: float = 0.50, uncertain_threshold: float = 0.36) -> dict:
        questions = [q for q in (questions or []) if isinstance(q, str) and q.strip()]
        reply = reply if isinstance(reply, str) else ""
        if not questions:
            return {"label": "not_applicable", "score": None,
                    "embedding": None, "lexical": None,
                    "reason": "当前没有未关闭的学生提问"}
        rule, why = rule_non_answer(reply)
        vectors = self._embed(questions + [reply])
        qvec, rvec = vectors[:-1], vectors[-1]
        sims = (qvec @ rvec).tolist()
        best = max(range(len(questions)), key=lambda i: sims[i])
        lex = lexical_overlap(questions[best], reply)
        # Hybrid semantic + domain-keyword score.  The rule check is applied
        # after scoring so the returned reason still carries useful evidence.
        score = max(0.8 * float(sims[i]) + 0.2 * lexical_overlap(questions[i], reply)
                    for i in range(len(questions)))
        if rule:
            label = "non_answer"
            reason = why
        elif score >= answer_threshold:
            label = "answer"
            reason = f"语义相关度 {float(sims[best]):.2f}，关键词重合 {lex:.2f}"
        elif score < uncertain_threshold:
            label = "non_answer"
            reason = f"与当前提问语义无关（相关度 {score:.2f}）"
        else:
            label = "uncertain"
            reason = f"相关度 {score:.2f} 处于灰区，暂不计首响"
        return {"label": label, "score": round(float(score), 4),
                "embedding": round(float(sims[best]), 4),
                "lexical": round(float(lex), 4), "reason": reason,
                "best_question": questions[best]}


class OnnxSemanticVerifier(SemanticVerifier):
    """Portable backend: BGE ONNX + tokenizers + onnxruntime (no torch)."""

    def __init__(self, model_path: str | os.PathLike[str] = DEFAULT_MODEL):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(model_path)
        onnx_path = folder / "model.onnx"
        if not onnx_path.exists():
            raise RuntimeError(f"ONNX model not found: {onnx_path}")
        self._np = np
        self._sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tok.enable_truncation(max_length=512)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self._tokenizer = tok
        self.model_path = str(folder)

    def _embed(self, texts: list[str]):
        np = self._np
        enc = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        tt = np.array([e.type_ids for e in enc], dtype=np.int64)
        out = self._sess.run(["last_hidden_state"], {
            "input_ids": ids, "attention_mask": mask, "token_type_ids": tt,
        })[0]
        v = out[:, 0, :]
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_handler(verifier: SemanticVerifier, thresholds: dict | None = None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PhysFlowSemantic/1.0"

        def _send(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": verifier.model_path})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/classify":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                result = verifier.classify(
                    data.get("questions", []), data.get("reply", ""),
                    float(data.get("answer_threshold", (thresholds or {}).get("answer", 0.50))),
                    float(data.get("uncertain_threshold", (thresholds or {}).get("uncertain", 0.36))),
                )
                self._send(200, result)
            except Exception as exc:  # keep the service alive; caller fails closed
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()
    model_dir = Path(args.model)
    verifier = OnnxSemanticVerifier(args.model) if (model_dir / "model.onnx").exists() else SemanticVerifier(args.model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(verifier))
    port = server.server_address[1]
    print(json.dumps({"ready": True, "port": port, "model": args.model}, ensure_ascii=False), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
