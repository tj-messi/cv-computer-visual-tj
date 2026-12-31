"""Reminder queue for unanswered student questions, with WeCom delivery."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any, Mapping

from daily_report import DailyReporter
from wecom_client import WeComClient

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "reminder_config.json"
STATE_PATH = HERE / "state" / "reminders.json"


@dataclass
class ReminderConfig:
    teacher_map: dict[str, dict] = field(default_factory=lambda: {"DG": {"wecom_userid": "", "enabled": False}})
    enabled: bool = False
    quiet_start: str = "22:00"
    quiet_end: str = "08:00"
    cooldown_minutes: int = 60
    pending_statuses: list[str] = field(default_factory=lambda: ["未回复"])


def load_config(path: str | os.PathLike[str] = CONFIG_PATH) -> ReminderConfig:
    p = Path(path)
    if not p.exists():
        return ReminderConfig()
    data = json.loads(p.read_text(encoding="utf-8"))
    defaults = ReminderConfig()
    reminder = data.get("reminder", {}) if isinstance(data.get("reminder"), dict) else {}
    return ReminderConfig(
        teacher_map=data.get("teacher_map", defaults.teacher_map),
        enabled=bool(reminder.get("enabled", False)),
        quiet_start=str(reminder.get("quiet_start", "22:00")),
        quiet_end=str(reminder.get("quiet_end", "08:00")),
        cooldown_minutes=int(reminder.get("cooldown_minutes", 60)),
        pending_statuses=list(reminder.get("pending_statuses", ["未回复"])),
    )


def _load_state(path: str | os.PathLike[str] = STATE_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {"version": 1, "updated_at": None, "items": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), dict):
            return data
    except Exception:
        pass
    return {"version": 1, "updated_at": None, "items": {}}


def _save_state(state: dict, path: str | os.PathLike[str] = STATE_PATH) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _teacher_map() -> dict[str, str]:
    """Map display teacher names to WeCom userids (only from local config)."""
    try:
        cfg = json.loads((HERE / "reminder_config.json").read_text(encoding="utf-8"))
        out = {}
        for name, item in (cfg.get("teacher_map") or {}).items():
            if isinstance(item, dict) and item.get("enabled") and item.get("wecom_userid"):
                out[name] = str(item["wecom_userid"])
        return out
    except Exception:
        return {}


def _teacher_name_for(username: str) -> str:
    try:
        raw = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
        display = raw.get("display", {})
        for gid, view in display.items():
            group = next((g for g in raw.get("groups", []) if g.get("group_id") == gid), None)
            if group and group.get("wechat_username") == username:
                return str(view.get("teacher") or "老师")
    except Exception:
        pass
    return "老师"


def _id_for(group_username: str, date: str, student: str, question: str) -> str:
    raw = f"{group_username}|{date}|{student}|{question}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def candidates(reporter: DailyReporter, config: ReminderConfig | None = None) -> list[dict]:
    config = config or load_config()
    latest: dict[str, dict] = {}
    for report in reporter.list_reports():
        if report.get("status") == "ok":
            latest.setdefault(report.get("group_username", ""), report)
    out = []
    for username, report in latest.items():
        data = report.get("structured") or {}
        teacher = _teacher_name_for(username)
        for q in data.get("qa", []):
            if q.get("status") not in config.pending_statuses:
                continue
            out.append({
                "id": _id_for(username, report.get("date", ""), q.get("student", ""), q.get("question", "")),
                "group": report.get("group_name", ""),
                "group_username": username,
                "date": report.get("date", ""),
                "student": q.get("student", "学生"),
                "question": q.get("question", ""),
                "answer": q.get("answer", ""),
                "source_status": q.get("status", ""),
                "teacher": teacher,
            })
    return out


def sync_candidates(reporter: DailyReporter, config: ReminderConfig | None = None,
                    state_path: str | os.PathLike[str] = STATE_PATH) -> dict:
    config = config or load_config()
    state = _load_state(state_path)
    items = state["items"]
    mapping = _teacher_map()
    current = candidates(reporter, config)
    now = datetime.now().isoformat(timespec="seconds")
    for cand in current:
        rec = items.get(cand["id"])
        if not rec:
            rec = {
                **cand,
                "state": "pending",
                "wecom_userid": mapping.get(cand["teacher"], ""),
                "attempts": 0,
                "last_attempt": None,
                "last_error": "",
                "sent_at": None,
                "created_at": now,
            }
            items[cand["id"]] = rec
        else:
            rec.update({k: cand[k] for k in ("group", "group_username", "date", "student", "question", "answer", "source_status", "teacher")})
            rec["wecom_userid"] = mapping.get(cand["teacher"], rec.get("wecom_userid", ""))
    _save_state(state, state_path)
    return state


def list_items(state_path: str | os.PathLike[str] = STATE_PATH) -> list[dict]:
    state = _load_state(state_path)
    return sorted(state["items"].values(), key=lambda r: (r.get("date", ""), r.get("id", "")), reverse=True)


def summary(state_path: str | os.PathLike[str] = STATE_PATH) -> dict:
    items = list_items(state_path)
    counts: dict[str, int] = {}
    for item in items:
        counts[item.get("state", "pending")] = counts.get(item.get("state", "pending"), 0) + 1
    return {"total": len(items), "counts": counts}


def _in_quiet_hours(now: dtime, start: str, end: str) -> bool:
    try:
        sh, sm = [int(x) for x in start.split(":")]
        eh, em = [int(x) for x in end.split(":")]
        s, e, cur = sh * 60 + sm, eh * 60 + em, now.hour * 60 + now.minute
        if s == e:
            return False
        if s < e:
            return s <= cur < e
        return cur >= s or cur < e
    except Exception:
        return False


def message_for(item: dict) -> str:
    return (
        "【PhysFlow 群聊提醒】\n"
        f"群：{item.get('group', '')}\n"
        f"学生：{item.get('student', '')}\n"
        f"问题：{item.get('question', '')}\n"
        f"状态：{item.get('source_status', '未回复')}\n"
        "请回个人微信查看并处理。"
    )


def send_pending(client: WeComClient | None = None, *, config: ReminderConfig | None = None,
                 state_path: str | os.PathLike[str] = STATE_PATH, dry_run: bool = False,
                 now: datetime | None = None) -> dict:
    config = config or load_config()
    state = _load_state(state_path)
    items = state["items"]
    client = client or WeComClient()
    now = now or datetime.now()
    mapping = _teacher_map()
    results = []
    for item in items.values():
        if item.get("state") not in ("pending", "blocked", "queued"):
            continue
        if dry_run:
            item["state"] = "queued"
            item["last_error"] = ""
            item["last_attempt"] = now.isoformat(timespec="seconds")
            results.append({"id": item["id"], "state": "queued", "teacher": item.get("teacher"),
                            "userid": mapping.get(item.get("teacher", "")) or item.get("wecom_userid", "")})
            continue
        if not config.enabled:
            item["state"] = "blocked"
            item["last_error"] = "提醒开关未开启（reminder_config.json enabled=false）"
            results.append({"id": item["id"], "state": item["state"], "error": item["last_error"]})
            continue
        if _in_quiet_hours(now.time(), config.quiet_start, config.quiet_end):
            item["state"] = "blocked"
            item["last_error"] = f"静默时段 {config.quiet_start}-{config.quiet_end}"
            results.append({"id": item["id"], "state": item["state"], "error": item["last_error"]})
            continue
        userid = mapping.get(item.get("teacher", "")) or item.get("wecom_userid", "")
        if not userid:
            item["state"] = "blocked"
            item["last_error"] = f"未配置老师 {item.get('teacher', '')} 的企业微信 userid"
            results.append({"id": item["id"], "state": item["state"], "error": item["last_error"]})
            continue
        if item.get("last_attempt"):
            try:
                elapsed = (now - datetime.fromisoformat(item["last_attempt"])).total_seconds()
                if elapsed < config.cooldown_minutes * 60 and item.get("state") == "blocked":
                    results.append({"id": item["id"], "state": item["state"], "error": "冷却中"})
                    continue
            except Exception:
                pass
        item["last_attempt"] = now.isoformat(timespec="seconds")
        item["attempts"] = int(item.get("attempts", 0)) + 1
        try:
            resp = client.send_text(userid, message_for(item))
            item["state"] = "sent"
            item["last_error"] = ""
            item["sent_at"] = now.isoformat(timespec="seconds")
            item["wecom_msgid"] = resp.get("msgid", "")
            results.append({"id": item["id"], "state": "sent", "msgid": item.get("wecom_msgid", "")})
        except Exception as exc:
            item["state"] = "blocked"
            item["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
            results.append({"id": item["id"], "state": "blocked", "error": item["last_error"]})
    _save_state(state, state_path)
    return {"dry_run": dry_run, "enabled": config.enabled, "results": results, "summary": summary(state_path)}


def set_state(item_id: str, state: str, state_path: str | os.PathLike[str] = STATE_PATH) -> bool:
    data = _load_state(state_path)
    item = data["items"].get(item_id)
    if not item:
        return False
    item["state"] = state
    if state == "resolved":
        item["last_error"] = ""
    _save_state(data, state_path)
    return True
