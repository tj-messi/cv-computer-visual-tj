"""Boss bot over the local WeChat account (Wechatauto read + local sender).

The boss sends a command from their phone to WeChat's File Transfer Assistant
(or any chat configured as bot chat). The bridge reads new messages from the
local WeChat DB, handles the command, and replies through the desktop client.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date as date_cls, datetime
from pathlib import Path

from daily_report import DailyReporter
from boss_cockpit_api import build_overview, build_review
from reminder_engine import sync_candidates, summary as reminder_summary, list_items

HERE = Path(__file__).resolve().parent
STATE_PATH = HERE / "state" / "boss-bot.json"
COMMANDS = ("帮助", "help", "今日复盘", "日报", "今天", "本周复盘", "周报", "本月复盘", "月报", "待跟进", "提醒", "状态")


def _normalize(text: str) -> str:
    return (text or "").strip().lstrip("/#").strip()


def bot_chat(db) -> str:
    """Use the logged-in user's own chat, never filehelper or a friend."""
    wxid = getattr(db, "wxid", None)
    if wxid:
        return str(wxid)
    info = db.get_self_info() or {}
    if info.get("username"):
        return str(info["username"])
    raise RuntimeError("无法确定本人微信聊天框，拒绝轮询")


def is_command(text: str) -> bool:
    t = _normalize(text)
    return any(t == k or t.startswith(k + " ") for k in COMMANDS)


def _review_text(reporter: DailyReporter, period: str) -> str:
    today = date_cls.today()
    reports = reporter.list_reports()
    anchor = today
    fallback = ""
    if period == "daily":
        if not any(r.get("date") == today.isoformat() and r.get("status") == "ok" for r in reports):
            latest_ok = next((r.get("date") for r in reports if r.get("status") == "ok"), None)
            if latest_ok:
                anchor = datetime.strptime(latest_ok, "%Y-%m-%d").date()
                fallback = f"（今日暂无有效复盘，展示最近有效复盘 {latest_ok}）\n"
    d = build_review(reporter, period, anchor.isoformat())
    if not d["has_data"]:
        return f"【{d['label']}】{d['start']} ~ {d['end']}\n还没有复盘数据，请先在老板驾驶舱生成日报。"
    lines = [f"【{d['label']}】{d['start']} ~ {d['end']}", fallback.strip(),
             f"消息 {d['message_count']} 条 · 学生提问 {d['qa_count']} 个 · 已回复 {d['replied_count']} 个 · 待跟进 {d['pending_count']} 项"]
    for g in d["groups"][:6]:
        line = g["one_liners"][-1] if g["one_liners"] else "暂无摘要"
        lines.append(f"· {g['name']}：{line}")
    if d["followups"]:
        lines.append("待跟进：")
        for f in d["followups"][:5]:
            lines.append(f"· {f['text']}（{f['group']}）")
    lines.append("回复“待跟进 / 提醒 / 帮助”查看更多。")
    return "\n".join(x for x in lines if x)


def handle_command(reporter: DailyReporter, db, text: str) -> str:
    t = _normalize(text)
    if t in ("帮助", "help"):
        return ("PhysFlow 老板助理指令：\n"
                "· 今日复盘 / 日报\n· 本周复盘 / 周报\n· 本月复盘 / 月报\n· 待跟进\n· 提醒\n· 状态\n"
                "直接回复关键词即可；本机器人只读取本地工作台数据。")
    if t in ("今日复盘", "日报", "今天"):
        return _review_text(reporter, "daily")
    if t in ("本周复盘", "周报"):
        return _review_text(reporter, "weekly")
    if t in ("本月复盘", "月报"):
        return _review_text(reporter, "monthly")
    if t == "待跟进":
        d = build_review(reporter, "weekly", date_cls.today().isoformat())
        if not d["followups"]:
            return "当前没有待跟进事项。"
        return "当前待跟进：\n" + "\n".join(f"· {f['text']}（{f['group']}）" for f in d["followups"][:8])
    if t == "提醒":
        sync_candidates(reporter)
        s = reminder_summary()
        items = list_items()
        if not items:
            return "当前没有提醒队列。"
        lines = [f"提醒队列 {s['total']} 条：" + "，".join(f"{k} {v}" for k, v in s["counts"].items())]
        for it in items[:6]:
            lines.append(f"· [{it['state']}] {it['group']} / {it['student']}：{it['question'][:50]}")
        return "\n".join(lines)
    if t == "状态":
        o = build_overview(reporter, db)
        s = o["stats"]
        return (f"本地工作台状态：\n群项目 {s['projects']} 个 · 今日消息 {s['today_messages']} 条 · "
                f"最近有效复盘 {s['last_review_date']} · 待跟进 {s['pending_followups']} 项\n"
                f"个人微信已连接；企业微信 {o['wecom']['status']}。")
    return "未识别指令。回复“帮助”查看可用指令。"


def _load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_seq": None}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def poll_once(reporter: DailyReporter, db, *, dry_run: bool = False,
              send_fn=None, state_path: Path = STATE_PATH, baseline: bool = False) -> list[dict]:
    rows = sorted(db.get_messages(bot_chat(db), limit=100), key=lambda m: m.get("sort_seq", 0))
    state = _load_state(state_path)
    if state.get("last_seq") is None or baseline:
        if state.get("last_seq") is None:
            state["last_seq"] = max([m.get("sort_seq", 0) for m in rows] or [0])
            _save_state(state_path, state)
            return []
    last = int(state.get("last_seq") or 0)
    new_rows = [m for m in rows if int(m.get("sort_seq", 0)) > last]
    results = []
    for m in new_rows:
        if m.get("type") != "文本":
            continue
        text = str(m.get("content") or "").strip()
        # Ignore the bot's own replies (avoid a self-reply loop).
        if not text or text.startswith("【PhysFlow") or not is_command(text):
            continue
        reply = handle_command(reporter, db, text)
        sent = False
        if dry_run:
            sent = True
        elif send_fn:
            send_fn(reply)
            sent = True
        results.append({"seq": m.get("sort_seq"), "command": text, "reply": reply, "sent": sent})
    state["last_seq"] = max([m.get("sort_seq", 0) for m in rows] or [last])
    _save_state(state_path, state)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test-command", default=None)
    parser.add_argument("--reset", action="store_true", help="reset cursor to latest (baseline)")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args(argv)
    from wechatauto import WeChatDB
    reporter = DailyReporter()
    db = WeChatDB()
    if args.test_command:
        print(handle_command(reporter, db, args.test_command))
        return 0
    if args.reset:
        state = _load_state(STATE_PATH)
        rows = db.get_messages(bot_chat(db), limit=1)
        state["last_seq"] = rows[0]["sort_seq"] if rows else 0
        _save_state(STATE_PATH, state)
        print("bot cursor reset:", state["last_seq"])
        return 0
    send_fn = None
    if not args.dry_run:
        from wechat_sender import send_to_self
        send_fn = send_to_self
    if args.once:
        results = poll_once(reporter, db, dry_run=args.dry_run, send_fn=send_fn)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    print(f"PhysFlow boss bot listening on self chat {bot_chat(db)} (dry_run={args.dry_run})", flush=True)
    while True:
        try:
            results = poll_once(reporter, db, dry_run=args.dry_run, send_fn=send_fn)
            for r in results:
                print(f"[{r['seq']}] {r['command']} -> {len(r['reply'])} chars sent={r['sent']}", flush=True)
        except KeyboardInterrupt:
            return 0
        except Exception as exc:
            print("bot error:", type(exc).__name__, str(exc), flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
