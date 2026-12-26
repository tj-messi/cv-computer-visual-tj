"""Elevated, read-only discovery helper for the WeChatauto pilot.

Writes group/member metadata (no message bodies) to a local ignored JSON file.
Run this only on an authorized account. It never sends messages.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "state" / "discovery.json"))
    parser.add_argument("--account", default=None)
    args = parser.parse_args()
    try:
        from wechatauto import WeChatDB

        db = WeChatDB(account=args.account) if args.account else WeChatDB()
        self_info = db.get_self_info()
        result = {
            "version": 1,
            "discovered_at": int(time.time()),
            "self": {"username": self_info.get("username", "")},
            "groups": [],
        }
        for group in db.get_groups():
            recent = db.get_messages(group["username"], limit=50)
            members = [
                {"username": m.get("username", ""), "nick_name": m.get("nick_name", ""),
                 "remark": m.get("remark", "")}
                for m in group.get("members", [])
            ]
            result["groups"].append({
                "username": group["username"], "name": group.get("name", ""),
                "member_count": group.get("member_count", len(members)),
                "members": members,
                "recent_50": len(recent),
                "last_message_ts": recent[0]["create_time"] if recent else None,
            })
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"discovered {len(result['groups'])} groups -> {out}")
        return 0
    except Exception as exc:
        print(f"discover failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
