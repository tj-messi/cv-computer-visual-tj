from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from reminder_engine import ReminderConfig, candidates, send_pending, sync_candidates, summary  # noqa: E402
from wecom_client import WeComClient  # noqa: E402
from boss_bot import handle_command, is_command, poll_once  # noqa: E402


class FakeReporter:
    def __init__(self, reports):
        self.reports = reports
        self.config = SimpleNamespace(selected_groups=["g1@chatroom"])

    def list_reports(self):
        return self.reports


REPORTS = [
    {
        "group_username": "g1@chatroom", "group_name": "测试群A", "date": "2026-12-23",
        "status": "ok", "message_count": 10,
        "structured": {"qa": [
            {"student": "同学A", "question": "第一题", "answer": "已答", "status": "已回复"},
            {"student": "同学B", "question": "第二题", "answer": "暂无回复", "status": "未回复"},
        ]},
    },
    {
        "group_username": "g2@chatroom", "group_name": "测试群B", "date": "2026-12-23",
        "status": "ok", "message_count": 5,
        "structured": {"qa": [
            {"student": "同学C", "question": "第三题", "answer": "部分", "status": "部分回复"},
        ]},
    },
]


class ReminderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / "reminders.json"
        self.cfg = ReminderConfig(teacher_map={"老师B": {"wecom_userid": "u1", "enabled": True}},
                                  enabled=True, quiet_start="00:00", quiet_end="00:00",
                                  cooldown_minutes=0)

    def test_only_unanswered_questions_become_candidates(self):
        items = candidates(FakeReporter(REPORTS), ReminderConfig())
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["student"], "同学B")
        self.assertEqual(items[0]["question"], "第二题")

    def test_sync_is_idempotent_and_dry_run_queues(self):
        rep = FakeReporter(REPORTS)
        sync_candidates(rep, self.cfg, self.state)
        sync_candidates(rep, self.cfg, self.state)
        self.assertEqual(summary(self.state)["total"], 1)
        result = send_pending(config=self.cfg, state_path=self.state, dry_run=True)
        self.assertEqual(result["summary"]["counts"], {"queued": 1})

    def test_disabled_reminder_blocks_without_sending(self):
        rep = FakeReporter(REPORTS)
        sync_candidates(rep, self.cfg, self.state)
        result = send_pending(config=ReminderConfig(enabled=False), state_path=self.state, dry_run=False)
        self.assertEqual(result["summary"]["counts"], {"blocked": 1})
        self.assertIn("提醒开关未开启", result["results"][0]["error"])

    def test_wecom_client_token_and_send(self):
        calls = []

        def transport(url, payload=None):
            calls.append((url, payload))
            if "gettoken" in url:
                return {"errcode": 0, "access_token": "tok", "expires_in": 7200}
            return {"errcode": 0, "errmsg": "ok", "msgid": "m1"}

        client = WeComClient(env={"WECOM_CORP_ID": "corp", "WECOM_AGENT_ID": "100",
                                  "WECOM_CORP_SECRET": "secret"}, transport=transport)
        self.assertTrue(client.configured())
        resp = client.send_text("user1", "提醒内容")
        self.assertEqual(resp["msgid"], "m1")
        self.assertEqual(len(calls), 2)
        self.assertIn("message/send", calls[1][0])
        self.assertEqual(calls[1][1]["touser"], "user1")
        self.assertEqual(calls[1][1]["text"]["content"], "提醒内容")

    def test_boss_bot_commands_and_polling(self):
        rep = FakeReporter(REPORTS)
        self.assertTrue(is_command("本周复盘"))
        self.assertTrue(is_command("/帮助"))
        self.assertIn("本周复盘", handle_command(rep, None, "本周复盘"))
        self.assertIn("待跟进", handle_command(rep, None, "待跟进"))

        class FakeDB:
            wxid = "self"
            def __init__(self):
                self.rows = []
            def get_messages(self, username, limit=100):
                return list(self.rows)

        db = FakeDB()
        state = Path(self.tmp.name) / "bot.json"
        self.assertEqual(poll_once(rep, db, dry_run=True, state_path=state), [])
        db.rows = [{"sort_seq": 2, "type": "文本", "content": "本周复盘"}]
        sent = []
        results = poll_once(rep, db, dry_run=False, send_fn=sent.append, state_path=state)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["sent"])
        self.assertIn("本周复盘", sent[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
