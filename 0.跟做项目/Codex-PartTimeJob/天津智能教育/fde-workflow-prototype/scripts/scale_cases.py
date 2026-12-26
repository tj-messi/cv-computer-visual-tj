"""Synthetic HTTP contracts shared by the functional and scale suites."""

import json
import secrets
import tempfile
from collections import Counter
from urllib.parse import urlencode

from replay_test import Scenario, START, MARKER
from backend.monitor import SOURCE, SECOND, digest

DAY = 86400
JOBS = ("tutor", "planner", "dean", "advisor")
SETUP = dict(
    version=2,
    selection="confirmed",
    school="u0",
    bound=True,
    course_open=True,
    material="signed",
    tracking="SIM-01",
)


def envelope(gid, seq, ts, student, kind="question", teacher="t1", job="tutor", text="推导", source=SOURCE):
    reply = kind == "teacher_reply"
    return dict(
        source_account=source,
        group_id=gid,
        cursor=seq,
        message_id=f"m{seq}",
        event_ts=ts,
        sender_role="teacher" if reply else "student",
        sender_id=teacher if reply else student,
        event=kind,
        text=text,
        job=job,
    )


def watermark(gid, history, now, source=SOURCE):
    return dict(
        group_id=gid, source_account=source, through_ts=now, cursor=len(history), digest=digest(history)
    )


class Lab(Scenario):
    def __init__(self):
        super().__init__()
        self.keys.update({k: secrets.token_hex(24) for k in ("audit2", "collector2", "staff:x0", "staff:x1")})
        self.counts = Counter()

    def request(self, path="state", body=None, method=None, role="admin", status=200, headers=None):
        result = super().request(path, body, method, role, status, headers)
        self.counts[str(status)] += 1
        return result

    def patch(self, path, body, status=200):
        return self.request(path, body, "PATCH", status=status)

    def send(self, obj, status=200, channel="webhook"):
        role = ("audit" if channel == "watermark" else "collector") + (
            "2" if obj["source_account"] == SECOND else ""
        )
        result = self.request("wechat/" + channel, obj, role=role, status=status)
        if result:
            assert set(result) == {"receipt"}
            return result["receipt"]

    def beat(self, source=SOURCE):
        self.send(dict(source_account=source), channel="heartbeat")

    def mark(self, gid, history, source=SOURCE):
        self.send(watermark(gid, history, self.now, source), channel="watermark")

    def lead(self, gid, teacher="x0", source=SOURCE, ref=None):
        return self.request(
            "leads",
            dict(
                gid=gid,
                name="同名样本",
                college="模拟本科",
                course="常规",
                channel="模拟直访",
                referrer=ref,
                source=source,
                jobs=dict(tutor=teacher, planner="x2", dean="x3", advisor="x4"),
            ),
        )["student"]

    def pay(self, gid):
        self.patch(f"people/{gid}/payment", dict(version=1, payment="paid", amount=1200))

    def provision(self, n=100, hot=False):
        for i in range(14):
            self.request("staff", dict(id=f"x{i}", name=f"模拟教师{i}", roles=list(JOBS)))
        for i in range(30):
            self.request(
                "schools",
                dict(
                    id=f"u{i}",
                    name=f"模拟院校{i}",
                    tier=["985", "211", "C9"][i % 3],
                    difficulty=["高", "中"][i % 2],
                ),
            )
        students = {}
        for i in range(n):
            gid = f"G{i:03d}"
            students[gid] = self.lead(gid, "x0" if hot else f"x{i%14}")
            self.pay(gid)
            self.patch(f"people/{gid}/setup", dict(SETUP, school=f"u{i%30}"))
        return students

    def rows(self, query, args=()):
        with self.monitor.transaction(read=True) as (c, _):
            return [dict(row) for row in c.execute(query, args)]

    def task(self, gid, kind):
        (row,) = self.rows("SELECT * FROM tasks WHERE gid=? AND kind=?", (gid, kind))
        return row


def contract(s):
    s.provision(0)
    call = s.request
    no = s.lead("D", ref="PF27001")
    other = s.lead("E", source=SECOND)
    assert no != other
    s.send(envelope("D", 1, s.now, no), 422)
    call("resume", dict(source=SOURCE, evidence="已核对来源"))
    s.now += DAY
    s.monitor.tick()
    assert s.task("D", "call")["status"] == "overdue"
    for gid in "DE":
        s.pay(gid)
        assert s.patch(f"people/{gid}/setup", dict(SETUP, material="sent" if gid == "D" else "signed"))[
            "stage"
        ] == (2 if gid == "D" else 3)
    s.now += 5 * DAY
    s.monitor.tick()
    assert s.task("D", "setup")["status"] == "overdue"
    for v, enabled in enumerate((False, True), 1):
        s.patch("rules/r3", dict(version=v, enabled=enabled))
        assert s.task("D", "setup")["status"] == ("overdue" if enabled else "pending")
    assert s.patch("people/D/setup", dict(SETUP, version=3))["stage"] == 3
    d = call("people/D")
    assert d["profile"]["channel"] == "模拟直访" and d["referrer"] == "PF27001"
    assert [json.loads(r["detail"])["duration"] for r in d["changes"]] == [5 * DAY, DAY]
    assert s.task("D", "setup")["status"] == "done"
    assert set(
        call("schools?" + urlencode(dict(tier="985", difficulty="高", q="模拟院校0")))[0]["students"]
    ) == {no, other}
    call("people/D/tasks", dict(version=4, kind="plan", title="专项复盘", seconds=20))
    task = s.task("D", "plan")
    s.patch("tasks/" + task["id"] + "/schedule", dict(version=1, seconds=60, reason="补课"))
    assert json.loads(call("people/D")["changes"][0]["detail"])["old"] == task["due"]
    history = []

    def add(kind="question", job="tutor", who="x0", text="模拟题", at=None):
        msg = envelope("D", len(history) + 1, at or s.now, no, kind, who, job, text)
        history.append(msg)
        s.send(msg)
        return msg

    add(text="能保过吗")
    s.beat()
    s.mark("D", history)
    assert call()["sla"] == {"review": 1}
    add(job="planner", text="同名样本 13800000000 wxid_mock123 跟不上")
    add("teacher_reply")
    add("other", text="投诉退费")
    s.beat()
    s.mark("D", history)
    d = call("people/D")
    assert "能保过吗" in str(d["events"]) and "跟不上" in d["negative"]
    assert all(word not in d["summary"] for word in ("同名样本", "13800000000", "mock123"))
    assert len(s.rows("SELECT id FROM tasks WHERE kind='human' AND status='review'")) == 2
    s.now += 240
    s.beat()
    s.mark("D", history)
    state = call()
    assert state["sla"] == {"done": 1, "overdue": 1}
    assert next(t for t in state["tasks"] if t["opening"] == "m2")["responsible"] == "x2"
    for v, enabled in enumerate((False, True), 1):
        s.patch("rules/r2", dict(version=v, enabled=enabled))
        assert call()["sla"].get("overdue", 0) == int(enabled)
    for kind in ("plan", "call"):
        t = s.task("D", kind)
        assert t["status"] == "overdue"
        body = dict(kind=kind, version=t["version"], evidence="已完成核对")
        s.patch("tasks/" + t["id"], dict(body, evidence="保\u200b 分"), 422)
        s.patch("tasks/" + t["id"], body)
    add("teacher_reply", "planner", "x2")
    add()
    add("teacher_reply")
    s.mark("D", history)
    factual = s.rows("SELECT * FROM rounds WHERE gid='D' ORDER BY due_ts,round_id")
    assert [(r["round_id"], r["status"], r["late"]) for r in factual] == [
        ("m1", "done", 0),
        ("m2", "done", 0),
        ("m6", "done", 0),
    ]
    # Question with cursor after the same-second answer stays open.
    add("teacher_reply")
    add()
    s.now += 121
    s.beat()
    s.mark("D", history)
    assert call()["sla"]["overdue"] == 1
    add("teacher_reply")
    add()
    add("teacher_reply")
    s.mark("D", history)
    final = s.rows(
        "SELECT round_id,status,late FROM rounds WHERE gid='D' AND round_id IN ('m9','m11') ORDER BY due_ts"
    )
    assert [(r["status"], r["late"]) for r in final] == [("done", 1), ("done", 0)]
    assert call()["late"] == 1
    # Independent roles, one synthetic marker and a second trusted source.
    topic = add(text=MARKER)
    s.mark("D", history)
    assert MARKER in str(call("people/D"))
    call("people/D", role="staff:x1", status=403)
    call("people/D", role="A", status=403)
    for actor in ("staff:x1", "A"):
        assert MARKER not in str(call(role=actor))
    assert s.send(topic) == "duplicate"
    s.send(dict(topic, text="篡改"), 422)
    s.send(topic, 409)
    s.beat()
    call("resume", dict(source=SOURCE, gid="D", evidence="逐条核实"))
    s.mark("D", history)
    s.send(dict(topic, group_id="未知"), 422)
    s.send(topic, 409)
    s.beat(SECOND)
    second = [envelope("E", 1, s.now, other, source=SECOND)]
    s.send(second[0])
    s.mark("E", second, SECOND)
    assert s.task("E", "first")["status"] == "pending"
    call("resume", dict(source=SOURCE, evidence="已复核"))
    s.now += 120
    s.beat()
    s.mark("D", history)
    s.beat(SECOND)
    s.mark("E", second, SECOND)
    assert call()["sla"]["overdue"] == 2
    b = next(x for x in call()["batches"] if x["owner"] == "x0")
    assert len(b.pop("ids")) == 2
    call("local-inbox", b, status=409)
    call("approve", b)
    approved = next(x for x in call()["batches"] if x["owner"] == "x0")
    approved.pop("ids")
    call("local-inbox", approved, role="A", status=403)
    for bad in ("保 分", "保\u200b过", "包退", "１００％上岸", "内部泄题"):
        call("local-inbox", dict(approved, content=bad), status=422)
        call("people/D/drafts", dict(version=5, notes=bad), status=422)
    call("staff/x0/leave", {}, status=409)
    call("staff/x0/leave", dict(replacement="x0"), status=409)
    assert call("staff/x0/leave", dict(replacement="x1"))["affected"] == ["D", "E"]
    call("local-inbox", approved, status=409)
    assert not call()["inbox"]
    add("teacher_reply", at=s.now - 60)
    s.mark("D", history)
    assert call()["sla"]["overdue"] == 1 and s.task("E", "first")["status"] == "overdue"
    s.send(envelope("D", len(history) + 1, s.now, no, "teacher_reply", "x0"), 422)
    assert s.task("E", "first")["status"] == "overdue"
    assert any(b["staff"] == "x0" and b["until"] == s.now for b in call("people/D")["bindings"])
    batch = next(b for b in call()["batches"] if b["owner"] == "x1")
    assert len(batch.pop("ids")) == 1
    call("approve", batch)
    good = next(b for b in call()["batches"] if b["owner"] == "x1")
    good.pop("ids")
    call("local-inbox", good)
    call("local-inbox", good, status=409)
    inbox = call()["inbox"]
    assert len(inbox) == 1 and MARKER not in str(inbox)
    for word in (no, other, "同名样本", "13800000000", "mock123"):
        assert word not in str(inbox)
    # Separate HITL, risk and outcome checks on the same engine.
    draft = call("people/D/drafts", dict(version=6, notes="同名样本 13800000000 wxid_mock123"))
    assert draft["status"] == "pending" and all(f"{i}." in draft["content"] for i in range(1, 5))
    assert all(x not in draft["content"] for x in ("同名样本", "13800000000", "mock123"))
    for consumed in (59, 60, 75, 76):
        renewal = call(
            "people/D/drafts",
            dict(version=6, consumed=consumed, before=30, after=60, days=18),
            status=200 if 60 <= consumed <= 75 else 409,
        )
        if renewal:
            assert "30 → 60" in renewal["content"]
    for doc in (
        draft,
        renewal or call("people/D/drafts", dict(version=6, consumed=59, before=10, after=50, days=15)),
    ):
        path = "drafts/" + doc["id"] + "/approve"
        body = dict(version=doc["version"], content=doc["content"])
        call(path, dict(body, content="保分"), status=422)
        call(path, dict(body, content="改"), status=409)
        assert call(path, body)["status"] == "approved"
    base = dict(attendance_rate=100, completion_rate=100, homework_missing_days=0, missed_streak=0)
    levels = []
    for v, (fields, want) in enumerate(
        [
            (dict(homework_missing_days=14), "low"),
            (dict(homework_missing_days=15), "high"),
            (dict(completion_rate=0), "medium"),
            (dict(completion_rate=None), "unknown"),
            (dict(attendance_rate=0), "low"),
            (dict(completion_rate=74), "medium"),
            (dict(completion_rate=75), "low"),
            (dict(missed_streak=2), "high"),
        ],
        4,
    ):
        actual = call("people/E/risk", dict(base, version=v, **fields))["level"]
        assert actual == want
        levels.append(actual)
    assert s.task("E", "risk")["due"] == s.now + DAY
    assert call("people/D/risk", dict(base, version=6))["level"] == "high"
    result = dict(version=7, year=2027, total=360, subject=120, result="direct", admitted="u0")
    saved = call("people/D/outcome", result)
    assert saved["student"] == no and saved["profile"]["referrer"] == "PF27001"
    call("people/D/outcome", result, status=409)
    s.lead("F", teacher="x1", ref=no)
    assert call("kpi/x1") == dict(students=1, rate=1, mean=120, referrals=1)
    call("people/E/outcome", dict(result, version=12, result="failed", subject=80, year=2026, admitted=None))
    assert call("kpi/x1") == dict(students=2, rate=0.5, mean=100, referrals=1)
    assert call("kpi/x1?year=2027")["rate"] == 1
    s.send(second[0], 422)
    assert call()["stages"] == {"1": 2, "3": 2, "4": 2}
    assert len(call()["inbox"]) == 1
    return dict(
        http=s.counts,
        inbox=len(inbox),
        late_then_timely=final,
        risk=levels,
        stages=call()["stages"],
        marker_positive=True,
        leaks=0,
        invalid_deliveries=0,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, Lab().running(tmp) as scene:
        print(json.dumps(contract(scene)))
