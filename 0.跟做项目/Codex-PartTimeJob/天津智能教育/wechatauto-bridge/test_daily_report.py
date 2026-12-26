from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from daily_report import (  # noqa: E402
    DailyConfig, DailyReporter, normalize_message_for_report, save_config, load_config,
)
from daily_report_pdf import build_report_pdf_bytes  # noqa: E402


class FakeDB:
    wxid = "wxid_me"

    def __init__(self):
        self.messages = {}
        self.names = {"wxid_me": "我", "wxid_student": "同学A", "wxid_teacher": "老师B"}

    def get_groups(self):
        return [
            {"username": "111@chatroom", "name": "测试群A", "member_count": 3},
            {"username": "222@chatroom", "name": "测试群B", "member_count": 4},
        ]

    def group_id_to_name(self, username):
        return {g["username"]: g["name"] for g in self.get_groups()}.get(username)

    def get_nickname(self, username):
        return self.names.get(username, username)

    def get_messages(self, username, limit=20, offset=0):
        return list(reversed(self.messages.get(username, [])))[offset:offset + limit]


def ts(y, m, d, hh, mm, ss=0):
    return int(datetime(y, m, d, hh, mm, ss).timestamp())


class DailyReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = FakeDB()
        self.db.messages["111@chatroom"] = [
            {"create_time": ts(2026, 12, 23, 9, 0), "sort_seq": 1, "type": "文本",
             "sender_username": "wxid_me", "content": "测试开始"},
            {"create_time": ts(2026, 12, 23, 9, 1), "sort_seq": 2, "type": "文本",
             "sender_username": "wxid_student", "content": "wxid_student:\n老师，什么是布儒斯特角？"},
            {"create_time": ts(2026, 12, 23, 9, 2), "sort_seq": 3, "type": "图片",
             "sender_username": "wxid_teacher", "content": "<img/>"},
            {"create_time": ts(2026, 12, 23, 9, 3), "sort_seq": 4, "type": "文件/链接/卡片",
             "sender_username": "wxid_teacher", "content": "<msg><appmsg><title>布儒斯特角讲解</title></appmsg></msg>"},
            {"create_time": ts(2026, 12, 23, 9, 4), "sort_seq": 5, "type": "系统消息",
             "sender_username": "", "content": "x"},
            {"create_time": ts(2026, 12, 24, 0, 0), "sort_seq": 6, "type": "文本",
             "sender_username": "wxid_student", "content": "第二天的消息"},
        ]
        self.db.messages["222@chatroom"] = []
        self.calls = []

    def reporter(self, llm=None, **overrides):
        cfg = DailyConfig(selected_groups=["111@chatroom", "222@chatroom"],
                          report_dir=str(Path(self.tmp.name) / "daily"),
                          auto_generate=False, **overrides)
        if llm is None:
            def llm(messages, max_tokens=4000):
                self.calls.append(messages)
                payload = {
                    "one_liner": "今日围绕布儒斯特角进行了一次问答。",
                    "overview": ["学生询问布儒斯特角是什么。", "老师用文字和卡片作了回复。"],
                    "qa": [{"student": "同学A", "question": "什么是布儒斯特角？",
                            "answer": "布儒斯特角讲解", "status": "已回复"}],
                    "followups": [], "risks": [],
                }
                return {"content": json.dumps(payload, ensure_ascii=False),
                        "usage": {"total_tokens": 12}, "model": "fake-model"}
        return DailyReporter(config=cfg, env={"POMOAI_API_KEY": "test-key"}, llm_call=llm)

    def test_normalize_messages_cleans_prefix_and_nontext(self):
        self.assertEqual(normalize_message_for_report(self.db.messages["111@chatroom"][1], "wxid_me"),
                         "老师，什么是布儒斯特角？")
        self.assertEqual(normalize_message_for_report(self.db.messages["111@chatroom"][2], "wxid_me"), "[图片]")
        self.assertEqual(normalize_message_for_report(self.db.messages["111@chatroom"][3], "wxid_me"),
                         "[卡片] 布儒斯特角讲解")
        self.assertIsNone(normalize_message_for_report(self.db.messages["111@chatroom"][4], "wxid_me"))

    def test_generate_two_selected_groups_saves_independent_reports(self):
        reporter = self.reporter()
        results = reporter.generate("2026-12-23", db=self.db)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(results[0]["message_count"], 4)  # 老板 + 学生 + 图片 + 卡片
        self.assertEqual(results[1]["status"], "empty")
        self.assertEqual(len(self.calls), 1)  # empty group must not call model
        self.assertIn("布儒斯特角", self.calls[0][1]["content"])
        self.assertIn("老板", self.calls[0][1]["content"])
        reports = reporter.list_reports("2026-12-23")
        self.assertEqual(len(reports), 2)
        md1 = Path(reports[0]["_path"]).with_suffix(".md")
        self.assertTrue(md1.exists())
        pdf1 = md1.with_suffix(".pdf")
        self.assertFalse(pdf1.exists())  # saved source is Markdown only
        self.assertNotIn("pdf_file", results[0])
        item = reporter.get_report("2026-12-23", "111@chatroom")
        self.assertIn("布儒斯特角", item["markdown"])
        self.assertEqual(item["model"], "fake-model")
        self.assertTrue(item["has_pdf"])
        self.assertEqual(item["report_format"], "markdown")
        self.assertEqual(item["structured"]["qa"][0]["status"], "已回复")
        pdf_bytes = build_report_pdf_bytes(group_name=item["group_name"], date_str="2026-12-23",
                                           meta=item, data=item.get("structured"))
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        empty_item = reporter.get_report("2026-12-23", "222@chatroom")
        self.assertFalse(Path(reports[1]["_path"]).with_suffix(".pdf").exists())
        empty_bytes = build_report_pdf_bytes(group_name=empty_item["group_name"], date_str="2026-12-23",
                                             meta=empty_item, empty=True)
        self.assertTrue(empty_bytes.startswith(b"%PDF"))

    def test_model_error_is_saved_without_crashing_other_groups(self):
        def bad(messages, max_tokens=4000):
            raise RuntimeError("simulated API failure")
        reporter = self.reporter(llm=bad)
        results = reporter.generate("2026-12-23", ["111@chatroom", "222@chatroom"], db=self.db)
        self.assertEqual([r["status"] for r in results], ["error", "empty"])
        self.assertIn("simulated API failure", results[0]["error"])
        self.assertTrue(reporter.get_report("2026-12-23", "111@chatroom")["markdown"].startswith("# "))

    def test_config_roundtrip_selection(self):
        p = Path(self.tmp.name) / "daily_report_config.json"
        cfg = DailyConfig(selected_groups=["111@chatroom"], schedule_time="23:50")
        save_config(cfg, p)
        loaded = load_config(p, env={})
        self.assertEqual(loaded.selected_groups, ["111@chatroom"])
        self.assertEqual(loaded.schedule_time, "23:50")


if __name__ == "__main__":
    unittest.main(verbosity=2)
