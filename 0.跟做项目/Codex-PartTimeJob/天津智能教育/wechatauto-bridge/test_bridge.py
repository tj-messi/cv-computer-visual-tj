"""Offline tests for the WeChatauto -> PhysFlow Stage 1 bridge.

No real WeChat account, real group content, or external network is needed.
The integration test runs the unmodified Stage 1 FastAPI app over loopback HTTP.
"""
from __future__ import annotations

import json
import io
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physflow_harness import PhysFlowHarness
from wechatauto_bridge import (
    Ledger, PhysFlowClient, WechatautoBridge, capture, digest, normalize_message,
    main as cli_main, open_questions, parse_config,
)


class FakeSemantic:
    def classify(self, questions, reply):
        if "忙" in reply:
            return {"label": "non_answer", "score": 0.21, "reason": "测试：忙碌不是答案"}
        if "不确定" in reply:
            return {"label": "uncertain", "score": 0.41, "reason": "测试：灰区"}
        return {"label": "answer", "score": 0.81, "reason": "测试：语义命中"}


class FakeWeChatDB:
    """Mirror the shape/ordering of WeChatauto WeChatDB's public read methods."""

    def __init__(self):
        self.rows: dict[str, list[dict]] = {}
        self._ids: dict[str, int] = {}

    def add(self, chat: str, *, sender: str, content: str, seq: int | None = None,
            ts: int | None = None, mtype: str = "文本", local_id: int | None = None,
            shard: str = "message_0.db") -> int:
        self._ids[chat] = self._ids.get(chat, 0) + 1
        local_id = self._ids[chat] if local_id is None else local_id
        seq = self._ids[chat] if seq is None else seq
        row = {
            "local_id": local_id, "type": mtype, "sender_id": 1,
            "sender_username": sender, "create_time": int(time.time()) if ts is None else int(ts),
            "content": content, "sort_seq": seq, "shard": shard,
        }
        self.rows.setdefault(chat, []).append(row)
        return local_id

    def get_new_messages(self, user: str, since_seq: int = 0, limit: int = 200) -> list[dict]:
        rows = sorted((r for r in self.rows.get(user, []) if r["sort_seq"] > since_seq),
                      key=lambda r: r["sort_seq"])
        return [dict(r) for r in rows[:limit]]

    def get_messages(self, user: str, limit: int = 20, offset: int = 0) -> list[dict]:
        rows = sorted(self.rows.get(user, []), key=lambda r: r["sort_seq"], reverse=True)
        return [dict(r) for r in rows[offset:offset + limit]]


def make_config_dict():
    return {
        "source_account": "replay-admin",
        "groups": [
            {
                "group_id": "A", "wechat_username": "10001@chatroom", "labeling": "markers",
                "members": [
                    {"wechat_username": "wxid_student_a", "sender_role": "student",
                     "physflow_sender_id": "PF27001", "job": "tutor"},
                    {"wechat_username": "wxid_teacher", "sender_role": "teacher",
                     "physflow_sender_id": "t1", "job": "tutor"},
                ],
            },
            {
                "group_id": "B", "wechat_username": "10002@chatroom", "labeling": "markers",
                "members": [
                    {"wechat_username": "wxid_student_b", "sender_role": "student",
                     "physflow_sender_id": "PF27002", "job": "tutor"},
                    {"wechat_username": "wxid_teacher", "sender_role": "teacher",
                     "physflow_sender_id": "t1", "job": "tutor"},
                ],
            },
        ],
    }


def wait_for(predicate, timeout: float = 4.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(0.05)
    raise AssertionError(f"condition not reached in {timeout}s; last={last!r}")


class ConfigAndNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.config = parse_config(make_config_dict())
        self.group = self.config.group("A")

    def raw(self, **overrides):
        raw = {"local_id": 7, "type": "文本", "sender_id": 1, "sender_username": "wxid_student_a",
               "create_time": 1800000000, "content": "[Q] 这题怎么做？", "sort_seq": 99,
               "shard": "message_1.db"}
        raw.update(overrides)
        return raw

    def test_config_rejects_duplicate_groups_and_missing_student(self):
        bad = make_config_dict()
        bad["groups"][1]["group_id"] = "A"
        with self.assertRaises(ValueError):
            parse_config(bad)
        bad = make_config_dict()
        bad["groups"][0]["members"] = [bad["groups"][0]["members"][1]]
        with self.assertRaises(ValueError):
            parse_config(bad)

    def test_multiple_students_share_one_group_level_student_id(self):
        data = make_config_dict()
        data["groups"][0]["members"].append({
            "wechat_username": "wxid_second_student", "sender_role": "student",
            "physflow_sender_id": "PF27001", "job": "tutor",
        })
        group = parse_config(data).group("A")
        self.assertEqual(sum(m.sender_role == "student" for m in group.members.values()), 2)
        data["groups"][0]["members"][-1]["physflow_sender_id"] = "PF99999"
        with self.assertRaises(ValueError):
            parse_config(data)

    def test_multiple_teachers_map_to_one_stage1_teacher_slot(self):
        data = make_config_dict()
        data["groups"][0]["members"].append({
            "wechat_username": "wxid_second_teacher", "sender_role": "teacher",
            "physflow_sender_id": "t1", "job": "tutor",
        })
        group = parse_config(data).group("A")
        self.assertEqual(sum(m.sender_role == "student" for m in group.members.values()), 1)
        self.assertEqual(sum(m.sender_role == "teacher" for m in group.members.values()), 2)

    def test_student_question_marker_and_teacher_reply_marker(self):
        event, reason = normalize_message(self.raw(), self.group, 1)
        self.assertEqual(reason, "question")
        self.assertEqual(event["event"], "question")
        self.assertEqual(event["text"], "这题怎么做？")
        self.assertEqual(event["sender_id"], "PF27001")
        self.assertEqual(event["sender_role"], "student")
        self.assertEqual(event["message_id"], "wx:message_1.db:7")
        event, reason = normalize_message(self.raw(
            sender_username="wxid_teacher", content="[A] 先化简再代入。",
            local_id=8, sort_seq=100), self.group, 2)
        self.assertEqual(reason, "teacher_reply")
        self.assertEqual(event["event"], "teacher_reply")
        self.assertEqual(event["text"], "先化简再代入。")
        self.assertEqual(event["sender_id"], "t1")
        self.assertEqual(event["job"], "tutor")

    def test_unlabelled_chatter_is_other_not_question(self):
        event, reason = normalize_message(self.raw(content="收到，谢谢老师"), self.group, 1)
        self.assertEqual(reason, "other")
        self.assertEqual(event["event"], "other")
        self.assertEqual(event["text"], "收到，谢谢老师")

    def test_transport_sender_prefix_is_removed(self):
        event, _ = normalize_message(
            self.raw(content="wxid_student_a:\n[Q] 前缀不是正文"), self.group, 1)
        self.assertEqual(event["event"], "question")
        self.assertEqual(event["text"], "前缀不是正文")

    def test_non_text_is_ordered_other_and_never_a_reply(self):
        event, reason = normalize_message(self.raw(type="图片", content="some md5"), self.group, 1)
        self.assertEqual(reason, "other")
        self.assertEqual(event["event"], "other")
        self.assertEqual(event["text"], "[图片]")

    def test_unknown_sender_is_skipped_not_guessed(self):
        event, reason = normalize_message(self.raw(sender_username="wxid_unknown"), self.group, 1)
        self.assertIsNone(event)
        self.assertEqual(reason, "unmapped_sender")

    def test_long_text_is_capped_to_protocol_limit(self):
        event, _ = normalize_message(self.raw(content="[Q] " + "题" * 2500), self.group, 1)
        self.assertEqual(len(event["text"]), 2000)

    def test_all_text_mode_counts_every_known_text(self):
        data = make_config_dict()
        data["groups"][0]["labeling"] = "all_text"
        group = parse_config(data).group("A")
        event, reason = normalize_message(self.raw(content="没有标记的提问"), group, 1)
        self.assertEqual(reason, "question")
        self.assertEqual(event["event"], "question")

    def test_digest_matches_stage1_server_contract(self):
        from backend.monitor import Event, digest as server_digest

        event, _ = normalize_message(self.raw(), self.group, 1)
        event["source_account"] = "replay-admin"
        validated = Event.model_validate(event)
        self.assertEqual(digest([event]), server_digest([validated.model_dump(exclude_unset=True)]))
        self.assertEqual(digest([]), server_digest([]))

    def test_capture_is_ascending_and_assigns_contiguous_cursors(self):
        db = FakeWeChatDB()
        base = 1800000000
        db.add("10001@chatroom", sender="wxid_student_a", content="[Q] 一", seq=30, ts=base, local_id=3)
        db.add("10001@chatroom", sender="wxid_unknown", content="忽略", seq=31, ts=base + 1, local_id=4)
        db.add("10001@chatroom", sender="wxid_teacher", content="[A] 二", seq=32, ts=base + 2, local_id=5)
        shot = capture(db, self.config, limit=20)
        events = shot["groups"]["A"]["events"]
        self.assertEqual([e["cursor"] for e in events], [1, 2])
        self.assertEqual([e["event"] for e in events], ["question", "teacher_reply"])
        self.assertEqual(shot["groups"]["A"]["skipped"], {"unmapped_sender": 1})
        self.assertEqual(shot["groups"]["B"]["events"], [])
        later = capture(db, self.config, limit=20, since_ts=base + 1)
        self.assertEqual([(e["cursor"], e["event"]) for e in later["groups"]["A"]["events"]],
                         [(1, "teacher_reply")])

    def test_ledger_roundtrip_and_source_check(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            ledger = Ledger(self.config, path)
            event, _ = normalize_message(self.raw(), self.group, 1)
            event["source_account"] = "replay-admin"
            ledger.group("A").events.append(event)
            ledger.group("A").cursor = 1
            ledger.group("A").last_sort_seq = 99
            ledger.save()
            loaded = Ledger(self.config, path)
            self.assertEqual(loaded.group("A").events, [event])
            self.assertEqual(loaded.group("A").cursor, 1)
            self.assertEqual(loaded.group("A").last_sort_seq, 99)


class Stage1HttpIntegrationTests(unittest.TestCase):
    def test_admin_view_uses_real_group_student_and_teacher_labels(self):
        data = make_config_dict()
        data["display"] = {
            "A": {"name": "测试群A", "student": "同学A", "teacher": "老师B"},
            "B": {"name": "测试群B", "student": "同学C", "teacher": "老师B"},
        }
        for gid, student in (("A", "同学A"), ("B", "同学C")):
            group = next(g for g in data["groups"] if g["group_id"] == gid)
            for member in group["members"]:
                if member["sender_role"] == "student":
                    member["physflow_sender_id"] = student
        config = parse_config(data)
        with PhysFlowHarness(sla_seconds=120) as harness:
            harness.apply_test_view(config)
            state = harness.state()
            self.assertEqual([(p["gid"], p["name"], p["student"]) for p in state["people"]],
                             [("A", "测试群A", "同学A"),
                              ("B", "测试群B", "同学C")])
            self.assertEqual(state["teachers"]["t1"], "老师B")
            self.assertEqual(state["tasks"], [])

    def test_non_answer_does_not_close_round_until_real_answer(self):
        config = parse_config(make_config_dict())
        db = FakeWeChatDB()
        with PhysFlowHarness(sla_seconds=3) as harness:
            client = PhysFlowClient(harness.url, harness.keys)
            bridge = WechatautoBridge(config, client, Ledger(config), semantic=FakeSemantic())
            bridge.tick(db, baseline=True)

            def task():
                for item in harness.state()["tasks"]:
                    if item["gid"] == "A" and item["kind"] == "first":
                        return item
                return None

            db.add("10001@chatroom", sender="wxid_student_a", content="[Q] 这道题怎么做？",
                   seq=1, local_id=1, ts=int(time.time()))
            self.assertEqual(bridge.tick(db), 1)
            wait_for(lambda: task() is not None and task()["status"] == "pending")

            db.add("10001@chatroom", sender="wxid_teacher", content="[A] 刚刚在忙",
                   seq=2, local_id=2, ts=int(time.time()))
            bridge.tick(db)
            time.sleep(0.25)
            self.assertEqual(task()["status"], "pending")
            self.assertEqual(task()["evidence"], "")

            db.add("10001@chatroom", sender="wxid_teacher", content="[A] 不确定",
                   seq=3, local_id=3, ts=int(time.time()))
            bridge.tick(db)
            time.sleep(0.25)
            self.assertEqual(task()["status"], "pending")

            db.add("10001@chatroom", sender="wxid_teacher", content="[A] 先化简再代入",
                   seq=4, local_id=4, ts=int(time.time()))
            bridge.tick(db)
            wait_for(lambda: task()["status"] == "done")
            self.assertEqual(task()["late"], 0)
            self.assertEqual(task()["evidence"], "wx:message_0.db:4")
            self.assertEqual(bridge.semantic_counts["non_answer"], 1)
            self.assertEqual(bridge.semantic_counts["uncertain"], 1)
            self.assertEqual(bridge.semantic_counts["answer"], 1)

    def test_local_bge_service_judges_actual_examples(self):
        from semantic_verifier import SemanticVerifier

        with SemanticVerifier() as verifier:
            answer = verifier.classify(
                ["老师，布儒斯特角入射时，反射光和折射光的偏振方向分别是什么？"],
                "反射光垂直于入射面偏振 折射光是部分偏振光。",
            )
            self.assertEqual(answer["label"], "answer")
            busy = verifier.classify(
                ["老师，光栅缺级条件怎么用？"], "刚刚在忙")
            self.assertEqual(busy["label"], "non_answer")
            wrong = verifier.classify(
                ["老师，光栅缺级条件怎么用？",
                 "是不是主极大和单缝暗纹条件同时满足时就会缺级？"],
                "s光是反射，垂直于偏振面",
            )
            self.assertNotEqual(wrong["label"], "answer")
            right = verifier.classify(
                ["老师，光栅缺级条件怎么用？",
                 "是不是主极大和单缝暗纹条件同时满足时就会缺级？"],
                "对，同时满足 d sinθ = kλ 和 a sinθ = k′λ 时，这个 k 级主极大缺级。",
            )
            self.assertEqual(right["label"], "answer")

    def test_open_questions_ignore_nonanswers_and_reset_only_on_valid_reply(self):
        events = [
            {"event": "question", "text": "q1"},
            {"event": "teacher_nonanswer", "text": "在忙"},
            {"event": "question", "text": "q2"},
            {"event": "teacher_reply", "text": "a1"},
            {"event": "teacher_nonanswer", "text": "收到"},
        ]
        self.assertEqual([e["text"] for e in open_questions(events)], [])
        self.assertEqual([e["text"] for e in open_questions(events[:3])], ["q1", "q2"])

    def test_third_bound_group_c_can_receive_events_in_isolated_harness(self):
        data = make_config_dict()
        data["groups"].append({
            "group_id": "C", "wechat_username": "10003@chatroom", "labeling": "markers",
            "members": [
                {"wechat_username": "wxid_student_c", "sender_role": "student",
                 "physflow_sender_id": "PF27003", "job": "tutor"},
                {"wechat_username": "wxid_teacher", "sender_role": "teacher",
                 "physflow_sender_id": "t1", "job": "tutor"},
            ],
        })
        config = parse_config(data)
        db = FakeWeChatDB()
        with PhysFlowHarness(sla_seconds=3, enable_group_c=True) as harness:
            client = PhysFlowClient(harness.url, harness.keys)
            bridge = WechatautoBridge(config, client, Ledger(config))
            bridge.tick(db, baseline=True)
            db.add("10003@chatroom", sender="wxid_student_c", content="[Q] 第三组提问",
                   seq=1, local_id=1, ts=int(time.time()))
            db.add("10003@chatroom", sender="wxid_teacher", content="[A] 第三组回复",
                   seq=2, local_id=2, ts=int(time.time()))
            self.assertEqual(bridge.tick(db), 2)

            def c_task():
                for item in harness.state()["tasks"]:
                    if item["gid"] == "C" and item["kind"] == "first":
                        return item
                return None

            wait_for(lambda: c_task() is not None and c_task()["status"] == "done")
            self.assertEqual(c_task()["late"], 0)
            c_person = next(p for p in harness.state()["people"] if p["gid"] == "C")
            self.assertEqual(c_person["student"], "PF27003")
            self.assertEqual(c_person["count"], 2)

    def test_wechatauto_shaped_fixture_drives_stage1_over_http(self):
        config = parse_config(make_config_dict())
        db = FakeWeChatDB()
        with tempfile.TemporaryDirectory() as folder:
            state_path = Path(folder) / "bridge-state.json"
            with PhysFlowHarness(sla_seconds=3, scan_seconds=0.1) as harness:
                client = PhysFlowClient(harness.url, harness.keys)
                ledger = Ledger(config, state_path)
                bridge = WechatautoBridge(config, client, ledger)

                # First tick establishes heartbeats/empty marks and a baseline sort_seq.
                self.assertEqual(bridge.tick(db, baseline=True), 0)
                wait_for(lambda: all(p["complete"] for p in harness.state()["people"]
                                     if p["gid"] in {"A", "B"}))

                # Group A: unmapped chatter is skipped; a marked student question opens a round.
                q_a = db.add("10001@chatroom", sender="wxid_unknown", content="[Q] 不应进入",
                             seq=10, local_id=10, ts=int(time.time()))
                q_a = db.add("10001@chatroom", sender="wxid_student_a", content="[Q] A 的提问",
                             seq=11, local_id=11, ts=int(time.time()))
                # Group B: on-time reply is processed in the same tick as its question.
                db.add("10002@chatroom", sender="wxid_student_b", content="[Q] B 的提问",
                       seq=20, local_id=20, ts=int(time.time()))
                db.add("10002@chatroom", sender="wxid_teacher", content="[A] B 的回复",
                       seq=21, local_id=21, ts=int(time.time()))
                self.assertEqual(bridge.tick(db), 3)

                def task(gid):
                    for item in harness.state()["tasks"]:
                        if item["gid"] == gid and item["kind"] == "first":
                            return item
                    return None

                wait_for(lambda: task("B") is not None and task("B")["status"] == "done")
                self.assertEqual(task("B")["late"], 0)
                self.assertEqual(task("B")["evidence"], "wx:message_0.db:21")
                wait_for(lambda: task("A") is not None and task("A")["status"] == "pending")

                # Wait past SLA, heartbeat+mark again, and let the real inspector scan.
                due = task("A")["due"]
                while time.time() < due + 0.15:
                    time.sleep(0.05)
                bridge.tick(db)
                wait_for(lambda: task("A")["status"] == "overdue")
                self.assertEqual(task("A")["late"], 1)

                # A late but valid teacher reply closes the same round as late=1.
                # Stage 1 treats reply time == due as timely, so use the next second.
                while time.time() < due + 1.1:
                    time.sleep(0.05)
                db.add("10001@chatroom", sender="wxid_teacher", content="[A] A 的迟回",
                       seq=12, local_id=12, ts=int(time.time()))
                self.assertEqual(bridge.tick(db), 1)
                wait_for(lambda: task("A")["status"] == "done")
                self.assertEqual(task("A")["late"], 1)
                self.assertEqual(task("A")["evidence"], "wx:message_0.db:12")

                wait_for(lambda: all(p["complete"] for p in harness.state()["people"]
                                     if p["gid"] in {"A", "B"}))
                state = harness.state()
                counts = {p["gid"]: p["count"] for p in state["people"]}
                self.assertEqual(counts["A"], 2)   # unknown sender excluded
                self.assertEqual(counts["B"], 2)
                self.assertEqual(state["inbox"], [])
                self.assertEqual(bridge.sent, 4)

                # Cursors, payload history and raw sort_seq survive a restart.
                reloaded = Ledger(config, state_path)
                self.assertEqual(reloaded.group("A").cursor, 2)
                self.assertEqual(reloaded.group("B").cursor, 2)
                self.assertEqual(reloaded.group("A").last_sort_seq, 12)
                self.assertEqual(reloaded.group("B").last_sort_seq, 21)
                self.assertEqual(bridge.skipped, {"unmapped_sender": 1})

    def test_capture_replay_cli_reaches_late_and_on_time_states(self):
        db = FakeWeChatDB()
        base = 1800000000
        db.add("10001@chatroom", sender="wxid_student_a", content="[Q] 会迟回",
               seq=1, ts=base, local_id=1)
        db.add("10002@chatroom", sender="wxid_student_b", content="[Q] 立即回",
               seq=1, ts=base, local_id=1)
        db.add("10002@chatroom", sender="wxid_teacher", content="[A] 准时回复",
               seq=2, ts=base + 1, local_id=2)
        db.add("10001@chatroom", sender="wxid_teacher", content="[A] 迟到回复",
               seq=2, ts=base + 5, local_id=2)
        with tempfile.TemporaryDirectory() as folder:
            config_path = Path(folder) / "config.json"
            capture_path = Path(folder) / "capture.json"
            config_path.write_text(json.dumps(make_config_dict()), encoding="utf-8")
            capture_path.write_text(json.dumps(capture(db, parse_config(make_config_dict()))),
                                    encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                rc = cli_main(["--config", str(config_path), "replay-capture",
                               "--capture", str(capture_path), "--sla", "2",
                               "--speed", "50", "--tail", "2"])
            self.assertEqual(rc, 0, output.getvalue())
            self.assertIn("A done late=1", output.getvalue())
            self.assertIn("B done late=0", output.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
