"""Read-only boss cockpit data for the local PhysFlow workbench."""
from __future__ import annotations

import calendar
import shutil
from datetime import date as date_cls, datetime, timedelta
from typing import Any

from daily_report import DailyReporter
from reminder_engine import summary as reminder_summary
from wecom_client import WeComClient

CLI_LABELS = {
    "claude": "Claude Code",
    "codex": "Codex CLI",
    "kimi": "Kimi Code",
    "agy": "Antigravity CLI",
    "dsh": "DeepSeek Harness",
}


def _parse_date(value: str | None) -> date_cls:
    if not value:
        return date_cls.today()
    return datetime.strptime(value, "%Y-%m-%d").date()


def _selected(reporter: DailyReporter, db) -> list[dict]:
    groups = {g["username"]: g for g in reporter.list_groups(db)}
    return [groups[u] for u in reporter.config.selected_groups if u in groups]


def _latest(reports: list[dict], status: str | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for report in reports:
        if status and report.get("status") != status:
            continue
        out.setdefault(report.get("group_username", ""), report)
    return out


def _compact_report(r: dict | None) -> dict | None:
    if not r:
        return None
    data = r.get("structured") or {}
    return {
        "date": r.get("date"), "status": r.get("status"),
        "message_count": r.get("message_count", 0),
        "generated_at": r.get("generated_at"),
        "one_liner": data.get("one_liner", ""),
        "overview": data.get("overview", []),
        "followups": data.get("followups", []),
        "risks": data.get("risks", []),
        "qa_count": len(data.get("qa", [])),
        "replied_count": sum(1 for q in data.get("qa", []) if q.get("status") in ("已回复", "部分回复")),
    }


def _local_clis() -> list[dict]:
    out = []
    for name, label in CLI_LABELS.items():
        path = shutil.which(name)
        out.append({"name": name, "label": label, "found": bool(path), "path": path or ""})
    return out


def build_overview(reporter: DailyReporter, db) -> dict:
    today = date_cls.today().strftime("%Y-%m-%d")
    reports = reporter.list_reports()
    latest_any = _latest(reports)
    latest_ok = _latest(reports, "ok")
    groups = reporter.list_groups(db)
    selected = _selected(reporter, db)
    self_info = db.get_self_info() or {}

    projects = []
    today_messages = 0
    followups: list[dict] = []
    for g in selected:
        username = g["username"]
        try:
            lines = reporter._messages_for_day(db, username, today, getattr(db, "wxid", ""))
        except Exception:
            lines = []
        today_messages += len(lines)
        latest = latest_any.get(username)
        content = latest_ok.get(username)
        data = content.get("structured") or {} if content else {}
        for text in data.get("followups", []):
            followups.append({"group": g["name"], "date": content.get("date"), "text": text})
        projects.append({
            "username": username, "name": g.get("name") or username,
            "member_count": g.get("member_count", 0),
            "today_messages": len(lines),
            "latest_report": _compact_report(latest),
            "latest_content": _compact_report(content),
            "latest_qa": (data.get("qa") or [])[:3],
        })

    suggested = next((r.get("date") for r in reports if r.get("status") == "ok"), today)
    model = reporter.env.get("POMOAI_MODEL") or reporter.config.model
    base_url = reporter.env.get("POMOAI_BASE_URL") or reporter.config.base_url
    api_key = reporter.env.get("POMOAI_API_KEY", "")
    wecom = WeComClient().status()
    return {
        "now": datetime.now().isoformat(timespec="seconds"),
        "today": today,
        "suggested_review_date": suggested,
        "stats": {
            "projects": len(projects),
            "today_messages": today_messages,
            "reports": len(reports),
            "pending_followups": len(followups),
            "last_review_date": suggested,
        },
        "projects": projects,
        "followups": followups[:8],
        "recent_reports": [_compact_report(r) | {"group_name": r.get("group_name"), "group_username": r.get("group_username")}
                           for r in reports[:8]],
        "wechat": {
            "connected": True,
            "account": self_info.get("nick_name") or self_info.get("username") or "本机微信",
            "groups": len(groups),
        },
        "wecom": {"connected": False, "configured": wecom["configured"],
                  "status": "已配置 · 待发送测试" if wecom["configured"] else "待配置",
                  "mode": wecom["mode"], "missing": wecom["missing"]},
        "reminders": reminder_summary(),
        "model": {"provider": "PomoAI", "model": model, "base_url": base_url,
                  "api_key_set": bool(api_key)},
        "local_clis": _local_clis(),
    }


def _period_range(period: str, anchor: date_cls) -> tuple[date_cls, date_cls, str]:
    if period == "weekly":
        start = anchor - timedelta(days=anchor.weekday())
        return start, start + timedelta(days=6), "本周复盘"
    if period == "monthly":
        start = anchor.replace(day=1)
        end = anchor.replace(day=calendar.monthrange(anchor.year, anchor.month)[1])
        return start, end, "本月复盘"
    return anchor, anchor, "今日复盘"


def build_review(reporter: DailyReporter, period: str, date_value: str | None) -> dict:
    anchor = _parse_date(date_value)
    start, end, label = _period_range(period, anchor)
    selected = set(reporter.config.selected_groups)
    reports = [
        r for r in reporter.list_reports()
        if r.get("group_username") in selected and start.isoformat() <= r.get("date", "") <= end.isoformat()
    ]
    reports.sort(key=lambda r: (r.get("date", ""), r.get("group_name", "")))

    qa_items: list[dict] = []
    followups: list[dict] = []
    risks: list[dict] = []
    overview_points: list[dict] = []
    per_group: dict[str, dict] = {}
    message_count = 0
    ok_reports = 0
    for r in reports:
        if r.get("status") != "ok":
            continue
        ok_reports += 1
        message_count += int(r.get("message_count", 0) or 0)
        data = r.get("structured") or {}
        name = r.get("group_name") or r.get("group_username")
        g = per_group.setdefault(name, {
            "name": name, "report_dates": [], "message_count": 0, "qa_count": 0,
            "replied_count": 0, "one_liners": [], "followups": [], "risks": [],
        })
        g["report_dates"].append(r.get("date"))
        g["message_count"] += int(r.get("message_count", 0) or 0)
        if data.get("one_liner"):
            g["one_liners"].append(data["one_liner"])
            overview_points.append({"group": name, "date": r.get("date"), "text": data["one_liner"]})
        for q in data.get("qa", []):
            item = {"group": name, "date": r.get("date"), **q}
            qa_items.append(item)
            g["qa_count"] += 1
            if q.get("status") in ("已回复", "部分回复"):
                g["replied_count"] += 1
        for text in data.get("followups", []):
            item = {"group": name, "date": r.get("date"), "text": text}
            followups.append(item)
            g["followups"].append(text)
        for text in data.get("risks", []):
            item = {"group": name, "date": r.get("date"), "text": text}
            risks.append(item)
            g["risks"].append(text)

    return {
        "period": period, "label": label,
        "anchor": anchor.isoformat(), "start": start.isoformat(), "end": end.isoformat(),
        "report_count": len(reports), "content_report_count": ok_reports,
        "message_count": message_count, "qa_count": len(qa_items),
        "replied_count": sum(1 for q in qa_items if q.get("status") in ("已回复", "部分回复")),
        "pending_count": len(followups), "groups": list(per_group.values()),
        "qa_items": qa_items, "followups": followups, "risks": risks,
        "overview_points": overview_points,
        "reports": [_compact_report(r) | {"group_name": r.get("group_name"), "group_username": r.get("group_username")}
                    for r in reports],
        "has_data": bool(reports),
    }


def _assistant_context(reporter: DailyReporter, db) -> tuple[str, list[str]]:
    reports = reporter.list_reports()
    latest_ok = _latest(reports, "ok")
    selected = _selected(reporter, db)
    parts = []
    names = []
    for g in selected:
        r = latest_ok.get(g["username"])
        if not r:
            parts.append(f"群：{g['name']}｜暂无有效复盘")
            names.append(g["name"])
            continue
        data = r.get("structured") or {}
        names.append(g["name"])
        block = [f"群：{g['name']}｜最近有效复盘：{r.get('date')}｜消息 {r.get('message_count', 0)} 条",
                 f"一句话：{data.get('one_liner', '')}"]
        block += [f"要点：{x}" for x in data.get("overview", [])]
        for q in data.get("qa", []):
            block.append(f"问答：{q.get('student')} 问“{q.get('question')}” → {q.get('answer')}（{q.get('status')}）")
        block += [f"待跟进：{x}" for x in data.get("followups", [])]
        block += [f"风险：{x}" for x in data.get("risks", [])]
        parts.append("\n".join(block))
    return "\n\n".join(parts), names


def ask_assistant(reporter: DailyReporter, db, message: str) -> dict:
    message = (message or "").strip()
    if not message:
        raise ValueError("消息不能为空")
    context, names = _assistant_context(reporter, db)
    system = (
        "你是 PhysFlow 老板的本地 AI 助理，服务于教培机构的微信群监督与复盘。"
        "只根据提供的工作台数据回答，不得编造数据；数据不足时明确说明。"
        "回答用中文、简洁、可执行，优先给结论和 1-3 条行动建议；不要输出 Markdown 表格。"
        "你可以提醒老板查看待跟进事项，但不要声称你已经发送了任何消息。"
    )
    user = (
        f"当前工作台群项目：{', '.join(names) or '无'}\n\n"
        f"【本地工作台数据】\n{context}\n\n"
        f"【老板的问题】\n{message}"
    )
    result = reporter._call_pomoai([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ], max_tokens=1800)
    return {"reply": result["content"], "model": result.get("model", ""), "usage": result.get("usage", {})}
