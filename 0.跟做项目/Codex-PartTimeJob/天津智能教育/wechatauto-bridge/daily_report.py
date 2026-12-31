"""Selected-group local daily reports, using PomoAI (OpenAI-compatible).

- Reads local WeChat group messages through Wechatauto's WeChatDB (read-only).
- Sends each selected group's day transcript separately to PomoAI for a report.
- Saves Markdown + metadata locally under reports/daily/YYYY-MM-DD/.
- Optional local web UI for ticking groups, generating and viewing reports.
- Optional once-a-day scheduler in `serve` mode.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date as date_cls, datetime, time as dtime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from daily_report_pdf import build_report_pdf_bytes, parse_structured_report

HERE = Path(__file__).resolve().parent
ENV_PATH = HERE / ".env"
CONFIG_PATH = HERE / "daily_report_config.json"
UI_PATH = HERE / "daily_report_ui.html"
COCKPIT_PATH = HERE / "boss_cockpit.html"

DEFAULT_MODEL = "deepseek-v4.1-flash-1214"
DEFAULT_BASE_URL = "https://www.pomoai.ai/v1"
DEFAULT_REPORT_DIR = "reports/daily"


def _load_env() -> dict[str, str]:
    try:
        from dotenv import dotenv_values
        raw = dotenv_values(ENV_PATH)
    except Exception:
        raw = {}
    env = {k: (v or "") for k, v in raw.items()}
    for key in ("POMOAI_API_KEY", "POMOAI_BASE_URL", "POMOAI_MODEL",
                "DAILY_REPORT_ADMIN_KEY", "PHYSFLOW_BRIDGE_ADMIN_KEY"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def _update_env(updates: Mapping[str, str]) -> None:
    """Update selected keys in the local .env without exposing them in logs."""
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    remaining = dict(updates)
    out: list[str] = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in remaining:
            out.append(f"{key}={remaining.pop(key)}")
        else:
            out.append(line)
    out.extend(f"{k}={v}" for k, v in remaining.items())
    tmp = ENV_PATH.with_name(ENV_PATH.name + ".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    os.replace(tmp, ENV_PATH)


@dataclass
class DailyConfig:
    selected_groups: list[str] = field(default_factory=list)
    report_dir: str = DEFAULT_REPORT_DIR
    schedule_time: str = "23:50"
    auto_generate: bool = True
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    max_prompt_chars: int = 60000
    max_tokens: int = 4000


def load_config(path: str | os.PathLike[str] = CONFIG_PATH, env: Mapping[str, str] | None = None) -> DailyConfig:
    env = env or _load_env()
    data: dict[str, Any] = {}
    if Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    return DailyConfig(
        selected_groups=list(data.get("selected_groups", [])),
        report_dir=str(data.get("report_dir", DEFAULT_REPORT_DIR)),
        schedule_time=str(data.get("schedule_time", "23:50")),
        auto_generate=bool(data.get("auto_generate", True)),
        model=str(data.get("model", env.get("POMOAI_MODEL") or DEFAULT_MODEL)),
        base_url=str(data.get("base_url", env.get("POMOAI_BASE_URL") or DEFAULT_BASE_URL)),
        max_prompt_chars=int(data.get("max_prompt_chars", 60000)),
        max_tokens=int(data.get("max_tokens", 4000)),
    )


def save_config(config: DailyConfig, path: str | os.PathLike[str] = CONFIG_PATH) -> None:
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _report_id(username: str) -> str:
    return hashlib.sha1(username.encode("utf-8")).hexdigest()[:16]


def _strip_sender_prefix(text: str, sender: str) -> str:
    prefix = (sender or "") + ":"
    if prefix and text.startswith(prefix):
        text = text[len(prefix):].lstrip()
    return text


def _card_title(content: str) -> str:
    m = re.search(r"<title>(.*?)</title>", content or "", re.S | re.I)
    if m:
        title = m.group(1).replace("<![CDATA[", "").replace("]]>", "").strip()
        return f"[卡片] {title[:120]}"
    return "[卡片]"


def structured_to_markdown(group_name: str, date_str: str, data: dict) -> str:
    lines = [f"# {group_name} 群聊日报｜{date_str}", "", f"> {data.get('one_liner','')}", "", "## 今天聊了什么"]
    lines += [f"- {x}" for x in data.get("overview", [])] or ["- 无"]
    lines += ["", "## 学生提问 & 老师回复"]
    if data.get("qa"):
        lines += ["| 学生 | 问题 | 老师回复 | 状态 |", "|---|---|---|---|"]
        for q in data["qa"]:
            lines.append(f"| {q['student']} | {q['question']} | {q['answer']} | {q['status']} |")
    else:
        lines.append("今天没有明确的学生提问记录。")
    if data.get("followups"):
        lines += ["", "## 需要跟进"] + [f"- {x}" for x in data["followups"]]
    if data.get("risks"):
        lines += ["", "## 需要留意"] + [f"- {x}" for x in data["risks"]]
    return "\n".join(lines) + "\n"


def normalize_message_for_report(m: Mapping[str, Any], self_id: str) -> str | None:
    """Return a human-readable transcript line body, or None for system noise."""
    typ = m.get("type")
    if typ == "系统消息" or not m.get("sender_username"):
        return None
    content = m.get("content")
    if typ == "文本":
        text = content.strip() if isinstance(content, str) else ""
        text = _strip_sender_prefix(text, str(m.get("sender_username", "")))
        return text if text else "[空文本]"
    if typ == "文件/链接/卡片":
        return _card_title(content if isinstance(content, str) else "")
    if typ == "动画表情":
        return "[动画表情]"
    return f"[{typ or '消息'}]"


class DailyReporter:
    def __init__(self, config: DailyConfig | None = None, env: Mapping[str, str] | None = None,
                 llm_call: Callable[..., dict] | None = None):
        self.env = dict(env or _load_env())
        self.config = config or load_config(env=self.env)
        self.report_root = (HERE / self.config.report_dir).resolve()
        self.llm_call = llm_call or self._call_pomoai
        self._lock = threading.Lock()
        self._generate_lock = threading.Lock()

    # ------------------------------- groups / messages
    def list_groups(self, db) -> list[dict]:
        groups = []
        for g in db.get_groups():
            groups.append({
                "username": g["username"],
                "name": g.get("name", ""),
                "member_count": g.get("member_count", 0),
            })
        groups.sort(key=lambda g: (g["name"] or g["username"]))
        return groups

    def group_name_map(self, db) -> dict[str, str]:
        return {g["username"]: g.get("name") or g["username"] for g in self.list_groups(db)}

    def _messages_for_day(self, db, username: str, date_str: str, self_id: str,
                          name_cache: dict[str, str] | None = None) -> list[str]:
        day = datetime.strptime(date_str, "%Y-%m-%d").date()
        start = int(time.mktime(datetime.combine(day, dtime.min).timetuple()))
        end = int(time.mktime(datetime.combine(day + timedelta(days=1), dtime.min).timetuple()))
        now = int(time.time())
        if start <= now < end:
            end = now + 1
        rows = db.get_messages(username, limit=5000)
        rows = [m for m in rows if start <= int(m.get("create_time", 0)) < end]
        rows.sort(key=lambda m: (int(m.get("create_time", 0)), int(m.get("sort_seq", 0))))
        cache = name_cache if name_cache is not None else {}
        lines: list[str] = []
        for m in rows:
            body = normalize_message_for_report(m, self_id)
            if body is None:
                continue
            sender = m.get("sender_username") or ""
            if sender == self_id:
                who = "老板"
            else:
                if sender not in cache:
                    cache[sender] = db.get_nickname(sender) or sender
                who = cache[sender]
            ts = datetime.fromtimestamp(int(m.get("create_time", 0))).strftime("%H:%M:%S")
            lines.append(f"[{ts}] {who}: {body}")
        return lines

    def _role_legend(self, username: str) -> str:
        try:
            raw = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
            display = raw.get("display", {})
            for gid, view in display.items():
                group = next((g for g in raw.get("groups", []) if g.get("group_id") == gid), None)
                if group and group.get("wechat_username") == username:
                    return (f"角色说明：当前登录账号在转写中记作“老板”；"
                            f"学生是{view.get('student')}；老师是{view.get('teacher')}。"
                            "请据此区分学生提问、老师回答和老板发言。")
        except Exception:
            pass
        return "角色说明：转写中的“老板”是当前登录账号，其他发言人以微信昵称为准。"

    # ------------------------------- prompt / LLM
    def _final_prompt(self, group_name: str, date_str: str, transcript: str, legend: str) -> list[dict]:
        system = (
            "你是教培机构的群聊日报整理助手。只根据当天群聊转写整理，不得编造。"
            "只输出一个 JSON 对象，不要 Markdown、不要代码围栏。格式："
            '{"one_liner":"一句话概括今天，最多50字",'
            '"overview":["今天聊了什么，2到4条，每条最多60字"],'
            '"qa":[{"student":"提问学生名","question":"学生问题要点，最多60字",'
            '"answer":"老师回复要点，最多70字；没有就写暂无回复",'
            '"status":"已回复|部分回复|未回复"}],'
            '"followups":["需要谁跟进什么，0到4条，每条最多60字"],'
            '"risks":["需要留意什么，0到3条，每条最多60字"]}'
            "要求：简洁易懂，优先保留学生提问、老师是否回复、未解决问题；"
            "qa 最多8条，按时间顺序；没有内容用空数组[]；保留关键时间或人名；"
            "不要把闲聊当答案；不要输出 API Key、wxid 或与群聊无关的内容；只做整理，不代替老师回答。"
        )
        user = (
            f"群名：{group_name}\n日期：{date_str}\n{legend}\n\n"
            "当天群聊转写如下（时间为 HH:MM:SS）：\n" + transcript
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _chunk_prompt(self, group_name: str, date_str: str, part: int, total: int,
                      transcript: str, legend: str) -> list[dict]:
        return [
            {"role": "system", "content":
             "你负责把一段群聊转写压缩成事实要点，不编造。用中文简洁列点，保留时间、发言人和关键问题；"
             "重点保留学生提问、老师回答、决定、通知、待办、风险。"},
            {"role": "user", "content":
             f"群名：{group_name}\n日期：{date_str}\n{legend}\n"
             f"这是第 {part}/{total} 段转写，请提取要点：\n{transcript}"},
        ]

    def _call_pomoai(self, messages: list[dict], max_tokens: int = 4000) -> dict:
        api_key = self.env.get("POMOAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("POMOAI_API_KEY is not configured in .env")
        base = (self.env.get("POMOAI_BASE_URL") or self.config.base_url).rstrip("/")
        url = base + "/chat/completions"
        last_error: Exception | None = None
        for budget in (max_tokens, max(max_tokens, 6000)):
            payload = {
                "model": self.env.get("POMOAI_MODEL") or self.config.model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": budget,
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            })
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                content = (choice.get("message", {}).get("content") or "").strip()
                if choice.get("finish_reason") == "length" and not content:
                    raise RuntimeError("PomoAI returned an empty/truncated answer")
                if not content:
                    raise RuntimeError("PomoAI returned empty content")
                content = re.sub(r"^```(?:markdown|md)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content).strip()
                return {"content": content, "usage": data.get("usage", {}),
                        "model": data.get("model", payload["model"])}
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:400]
                last_error = RuntimeError(f"PomoAI HTTP {exc.code}: {detail}")
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"PomoAI request failed: {last_error}")

    # ------------------------------- generation / storage
    def _date_dir(self, date_str: str) -> Path:
        return self.report_root / date_str

    def _paths(self, date_str: str, username: str) -> tuple[Path, Path]:
        base = self._date_dir(date_str) / _report_id(username)
        return base.with_suffix(".md"), base.with_suffix(".json")

    @staticmethod
    def _write_atomic(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _summarize(self, group_name: str, date_str: str, lines: list[str], legend: str) -> tuple[str, dict]:
        transcript = "\n".join(lines)
        if len(transcript) <= self.config.max_prompt_chars:
            result = self.llm_call(self._final_prompt(group_name, date_str, transcript, legend),
                                   max_tokens=self.config.max_tokens)
            return result["content"], result
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for line in lines:
            if current and current_len + len(line) + 1 > self.config.max_prompt_chars // 2:
                chunks.append("\n".join(current))
                current, current_len = [], 0
            current.append(line)
            current_len += len(line) + 1
        if current:
            chunks.append("\n".join(current))
        partials = []
        usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for i, chunk in enumerate(chunks, 1):
            part = self.llm_call(self._chunk_prompt(group_name, date_str, i, len(chunks), chunk, legend),
                                 max_tokens=1500)
            partials.append(f"### 片段 {i}/{len(chunks)}\n{part['content']}")
            for k in usage_total:
                usage_total[k] += int((part.get("usage") or {}).get(k, 0) or 0)
        final_input = ("以下是大群聊按时间分段提炼的要点，请合并为一份完整的当日日报；"
                       "不要遗漏待跟进事项和未回答的问题。\n\n" + "\n\n".join(partials))
        result = self.llm_call(self._final_prompt(group_name, date_str, final_input, legend),
                               max_tokens=self.config.max_tokens)
        for k in usage_total:
            usage_total[k] += int((result.get("usage") or {}).get(k, 0) or 0)
        result["usage"] = usage_total
        return result["content"], result

    def generate_group(self, db, username: str, date_str: str, group_name: str | None = None) -> dict:
        self._date_dir(date_str).mkdir(parents=True, exist_ok=True)
        md_path, meta_path = self._paths(date_str, username)
        pdf_path = md_path.with_suffix(".pdf")
        generated = datetime.now().isoformat(timespec="seconds")
        name = group_name or db.group_id_to_name(username) or username
        meta: dict[str, Any] = {
            "group_username": username, "group_name": name, "date": date_str,
            "generated_at": generated, "model": self.env.get("POMOAI_MODEL") or self.config.model,
            "message_count": 0, "status": "ok", "usage": {},
        }
        try:
            self_id = getattr(db, "wxid", "")
            lines = self._messages_for_day(db, username, date_str, self_id)
            meta["message_count"] = len(lines)
            if not lines:
                report = (f"# {name} 群聊日报｜{date_str}\n\n"
                          "本日该群没有需要汇总的文本或非系统消息，未调用大模型。\n")
                meta["status"] = "empty"
            else:
                content, result = self._summarize(name, date_str, lines, self._role_legend(username))
                structured = parse_structured_report(content)
                meta["usage"] = result.get("usage", {})
                meta["model"] = result.get("model", meta["model"])
                meta["structured"] = structured
                report = structured_to_markdown(name, date_str, structured)
        except Exception as exc:
            meta["status"] = "error"
            meta["error"] = f"{type(exc).__name__}: {exc}"[:500]
            report = (f"# {name} 群聊日报｜{date_str}\n\n"
                      f"> 本次日报生成失败：{meta['error']}\n")
        # Markdown is the saved source of truth. Any old PDF copy is removed;
        # the boss-facing PDF is rendered on demand from Markdown/JSON.
        if pdf_path.exists():
            try:
                pdf_path.unlink()
            except OSError:
                pass
        meta["report_file"] = md_path.name
        meta["report_format"] = "markdown"
        self._write_atomic(md_path, report)
        self._write_atomic(meta_path, json.dumps(meta, ensure_ascii=False, indent=2))
        return meta

    def generate(self, date_str: str, usernames: Iterable[str] | None = None, db=None) -> list[dict]:
        with self._generate_lock:
            if db is None:
                from wechatauto import WeChatDB
                db = WeChatDB()
            names = self.group_name_map(db)
            selected = list(usernames if usernames is not None else self.config.selected_groups)
            results = []
            for username in selected:
                if username not in names:
                    continue
                results.append(self.generate_group(db, username, date_str, names[username]))
            return results

    def list_reports(self, date_str: str | None = None) -> list[dict]:
        if not self.report_root.exists():
            return []
        pattern = (date_str + "/*.json") if date_str else "*/*.json"
        out = []
        for p in self.report_root.glob(pattern):
            try:
                meta = json.loads(p.read_text(encoding="utf-8"))
                meta["_path"] = str(p)
                meta["report_format"] = "markdown"
                meta["has_pdf"] = meta.get("status") in ("ok", "empty")
                out.append(meta)
            except Exception:
                continue
        out.sort(key=lambda m: (m.get("date", ""), m.get("generated_at", "")), reverse=True)
        return out

    def get_report(self, date_str: str, username: str) -> dict | None:
        md_path, meta_path = self._paths(date_str, username)
        if not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["markdown"] = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
        meta["has_pdf"] = meta.get("status") in ("ok", "empty")
        meta["report_format"] = "markdown"
        return meta


# ------------------------------- web UI / API
class _ReportHandler(BaseHTTPRequestHandler):
    server_version = "PhysFlowDailyReport/1.0"

    def _json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args):
        return

    def _authorized(self) -> bool:
        token = self.headers.get("Authorization", "")
        return hmac.compare_digest(token, "Bearer " + self.server.access_key)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html", "/cockpit"):
            raw = COCKPIT_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path in ("/daily", "/daily/"):
            raw = UI_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if not path.startswith("/api/"):
            self._json(404, {"error": "not found"})
            return
        if not self._authorized():
            return self._json(401, {"error": "口令无效"})
        reporter: DailyReporter = self.server.reporter
        if path == "/api/bootstrap":
            db = self.server.get_db()
            groups = reporter.list_groups(db)
            return self._json(200, {
                "groups": groups, "selected_groups": reporter.config.selected_groups,
                "config": {"model": reporter.env.get("POMOAI_MODEL") or reporter.config.model,
                           "base_url": reporter.config.base_url,
                           "schedule_time": reporter.config.schedule_time,
                           "auto_generate": reporter.config.auto_generate,
                           "report_dir": str(reporter.report_root)},
                "reports": reporter.list_reports(),
            })
        if path == "/api/cockpit/overview":
            from boss_cockpit_api import build_overview
            return self._json(200, build_overview(reporter, self.server.get_db()))
        if path == "/api/cockpit/review":
            q = urllib.parse.parse_qs(parsed.query)
            period = (q.get("period") or ["daily"])[0]
            if period not in ("daily", "weekly", "monthly"):
                return self._json(400, {"error": "period must be daily/weekly/monthly"})
            try:
                from boss_cockpit_api import build_review
                return self._json(200, build_review(reporter, period, (q.get("date") or [None])[0]))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
        if path == "/api/cockpit/reminders":
            from reminder_engine import sync_candidates, list_items, summary, load_config as load_reminder_config
            from wecom_client import WeComClient
            sync_candidates(reporter)
            cfg = load_reminder_config()
            return self._json(200, {
                "items": list_items(), "summary": summary(),
                "config": {"enabled": cfg.enabled, "quiet_start": cfg.quiet_start,
                           "quiet_end": cfg.quiet_end, "cooldown_minutes": cfg.cooldown_minutes,
                           "pending_statuses": cfg.pending_statuses},
                "wecom": WeComClient().status(),
            })
        if path == "/api/reports":
            q = urllib.parse.parse_qs(parsed.query)
            return self._json(200, {"reports": reporter.list_reports(q.get("date", [None])[0])})
        if path == "/api/report":
            q = urllib.parse.parse_qs(parsed.query)
            date_str = (q.get("date") or [""])[0]
            username = (q.get("username") or [""])[0]
            item = reporter.get_report(date_str, username)
            return self._json(200, item) if item else self._json(404, {"error": "report not found"})
        if path == "/api/report-pdf":
            q = urllib.parse.parse_qs(parsed.query)
            date_str = (q.get("date") or [""])[0]
            username = (q.get("username") or [""])[0]
            item = reporter.get_report(date_str, username)
            if not item:
                return self._json(404, {"error": "日报不存在，请先生成"})
            if item.get("status") not in ("ok", "empty"):
                return self._json(409, {"error": "该日报生成失败，无法渲染 PDF"})
            try:
                raw = build_report_pdf_bytes(
                    group_name=item.get("group_name") or username, date_str=date_str,
                    meta=item, data=item.get("structured"),
                    empty=item.get("status") == "empty")
            except Exception as exc:
                return self._json(500, {"error": f"PDF 渲染失败：{type(exc).__name__}: {exc}"})
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", 'inline; filename="daily-report.pdf"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/api/llm-config":
            key = reporter.env.get("POMOAI_API_KEY", "")
            return self._json(200, {
                "base_url": reporter.env.get("POMOAI_BASE_URL") or reporter.config.base_url,
                "model": reporter.env.get("POMOAI_MODEL") or reporter.config.model,
                "api_key_set": bool(key), "api_key_hint": ("…" + key[-4:]) if key else "",
            })
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if not path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        if not self._authorized():
            return self._json(401, {"error": "口令无效"})
        reporter: DailyReporter = self.server.reporter
        try:
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception:
            return self._json(400, {"error": "bad json"})
        if path == "/api/selection":
            groups = data.get("groups", [])
            if not isinstance(groups, list) or not all(isinstance(x, str) for x in groups):
                return self._json(400, {"error": "groups must be a list of usernames"})
            with reporter._lock:
                reporter.config.selected_groups = list(dict.fromkeys(groups))
                save_config(reporter.config)
            return self._json(200, {"selected_groups": reporter.config.selected_groups})
        if path == "/api/cockpit/assistant":
            from boss_cockpit_api import ask_assistant
            try:
                return self._json(200, ask_assistant(reporter, self.server.get_db(), str(data.get("message", ""))))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            except Exception as exc:
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        if path == "/api/cockpit/reminders/send":
            from reminder_engine import send_pending
            from wecom_client import WeComClient
            try:
                result = send_pending(WeComClient(), dry_run=bool(data.get("dry_run", True)))
                return self._json(200, result)
            except Exception as exc:
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        if path == "/api/cockpit/reminders/resolve":
            from reminder_engine import set_state
            item_id = str(data.get("id") or "")
            if not item_id or not set_state(item_id, "resolved"):
                return self._json(404, {"error": "reminder not found"})
            return self._json(200, {"ok": True})
        if path == "/api/generate":
            date_str = str(data.get("date") or datetime.now().strftime("%Y-%m-%d"))
            try:
                datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                return self._json(400, {"error": "date must be YYYY-MM-DD"})
            groups = data.get("groups")
            if groups is None:
                groups = reporter.config.selected_groups
            if not groups:
                return self._json(400, {"error": "请先勾选至少一个群聊"})
            try:
                results = reporter.generate(date_str, groups, self.server.get_db())
                return self._json(200, {"results": results})
            except Exception as exc:
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        if path == "/api/llm-config":
            updates: dict[str, str] = {}
            if data.get("api_key") and str(data["api_key"]).strip():
                updates["POMOAI_API_KEY"] = str(data["api_key"]).strip()
            if data.get("base_url"):
                base = str(data["base_url"]).strip().rstrip("/")
                if not (base.startswith("https://") or base.startswith("http://")):
                    return self._json(400, {"error": "base_url 必须以 http:// 或 https:// 开头"})
                updates["POMOAI_BASE_URL"] = base
            if data.get("model"):
                updates["POMOAI_MODEL"] = str(data["model"]).strip()
            if not updates:
                return self._json(400, {"error": "没有可保存的配置"})
            _update_env(updates)
            reporter.env.update(updates)
            reporter.config.model = reporter.env.get("POMOAI_MODEL") or reporter.config.model
            reporter.config.base_url = reporter.env.get("POMOAI_BASE_URL") or reporter.config.base_url
            save_config(reporter.config)
            return self._json(200, {"ok": True})
        return self._json(404, {"error": "not found"})


class DailyReportServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, reporter: DailyReporter, access_key: str):
        super().__init__(addr, _ReportHandler)
        self.reporter = reporter
        self.access_key = access_key
        self._db = None
        self._db_lock = threading.Lock()

    def get_db(self):
        with self._db_lock:
            if self._db is None:
                from wechatauto import WeChatDB
                self._db = WeChatDB()
            return self._db


def _scheduler_loop(reporter: DailyReporter, stop: threading.Event) -> None:
    state_file = reporter.report_root / "schedule_state.json"
    while not stop.is_set():
        try:
            cfg = load_config(env=reporter.env)
            reporter.config = cfg
            if cfg.auto_generate:
                now = datetime.now()
                today = now.strftime("%Y-%m-%d")
                state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
                if now.strftime("%H:%M") >= cfg.schedule_time and state.get("last_date") != today:
                    if cfg.selected_groups:
                        reporter.generate(today, cfg.selected_groups)
                    state = {"last_date": today, "last_run": datetime.now().isoformat(timespec="seconds")}
                    state_file.parent.mkdir(parents=True, exist_ok=True)
                    state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[daily-report scheduler] {type(exc).__name__}: {exc}", file=sys.stderr)
        stop.wait(20)


def cmd_generate(args) -> int:
    reporter = DailyReporter()
    date_str = args.date or datetime.now().strftime("%Y-%m-%d")
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        print("date must be YYYY-MM-DD", file=sys.stderr)
        return 2
    usernames = args.groups if args.groups else None
    results = reporter.generate(date_str, usernames)
    if not results:
        print("没有匹配的已选/指定群聊；请先运行 serve 并在页面勾选，或传 --groups <username>")
        return 1
    for r in results:
        print(f"{r['group_name']} | {r['status']} | messages={r['message_count']} | {r['date']} | tokens={r.get('usage',{}).get('total_tokens','-')}")
        if r.get("error"):
            print("  ERROR:", r["error"])
    return 0


def cmd_serve(args) -> int:
    env = _load_env()
    reporter = DailyReporter(env=env)
    key = env.get("DAILY_REPORT_ADMIN_KEY") or env.get("PHYSFLOW_BRIDGE_ADMIN_KEY") or secrets.token_urlsafe(12)
    server = DailyReportServer((args.host, args.port), reporter, key)
    stop = threading.Event()
    if not args.no_schedule:
        threading.Thread(target=_scheduler_loop, args=(reporter, stop), daemon=True).start()
    print(f"老板驾驶舱 · http://{args.host}:{server.server_address[1]}/", flush=True)
    print("访问口令：" + key, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    p_gen = sub.add_parser("generate", help="generate selected/all specified groups' daily reports")
    p_gen.add_argument("--date", default=None)
    p_gen.add_argument("--groups", nargs="*", default=None, help="WeChat group usernames; omit to use saved selection")
    p_gen.set_defaults(func=cmd_generate)
    p_srv = sub.add_parser("serve", help="local web UI + optional daily scheduler")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8766)
    p_srv.add_argument("--no-schedule", action="store_true")
    p_srv.set_defaults(func=cmd_serve)
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
