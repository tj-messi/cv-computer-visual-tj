"""Offline HTTP probes for approval lifetime and the two 240-second routes."""

import json
import tempfile

from scale_cases import Lab, SOURCE, START, envelope


def close(s, task):
    s.patch("tasks/" + task["id"], dict(version=task["version"], kind=task["kind"], evidence="已核实"))


def inbox(s):
    rows = s.rows("SELECT version, owner, content FROM local_inbox")
    assert len(rows) == len(s.request()["inbox"])
    return rows


def dual(s, case):
    with s.monitor.transaction() as (c, _):
        assert c.execute("PRAGMA synchronous").fetchone()[0] == 2
    close(s, s.task("C", "call"))
    if case != "schedule":
        close(s, s.task("A", "plan"))
    streams = {}
    for gid, student in (("A", "PF27001"), ("B", "PF27002")):
        streams[gid] = [envelope(gid, 1, START, student)]
        s.send(streams[gid][0])
    s.now += 120
    s.beat()
    for gid, messages in streams.items():
        s.mark(gid, messages)
    assert s.request()["sla"] == {"overdue": 2}
    assert len(s.request()["batches"][0]["ids"]) == (3 if case == "schedule" else 2)
    s.request("approve", s.batch())
    original = s.batch()
    assert original["owner"] == "t1" and original["ticket"]
    a = streams["A"]
    before = s.task("A", "first")["version"]
    for i in range(5 if case == "chat" else 1):
        s.now += 1
        a.append(envelope("A", len(a) + 1, s.now, "PF27001", "other"))
        s.send(a[-1])
        assert s.request()["sla"] == {"review": 1, "overdue": 1}
        assert not s.request()["batches"]
        s.request("approve", original, status=409)
        s.request("local-inbox", original, status=409)
        assert not inbox(s)
        if case == "restart":
            return original, a
        if case == "chat":
            s.mark("A", a)
            assert s.batch() == original, ("approval changed after chat", i)
            assert s.task("A", "first")["version"] == before
    if case == "chat":
        assert s.request("local-inbox", original) == {"receipt": "local-only"}
        s.request("local-inbox", original, status=409)
        assert inbox(s) == [{k: original[k] for k in ("version", "owner", "content")}]
        assert len(s.rows("SELECT id FROM tasks WHERE delivered")) == 2
    else:
        # A is already awaiting reconciliation. A hard change must still revoke the ticket.
        if case == "reply":
            a.append(envelope("A", 3, s.now, "PF27001", "teacher_reply"))
            s.send(a[-1])
        elif case == "handover":
            for v, owner in enumerate(("t2", "t1"), 1):
                s.patch("people/A", dict(action="handover", owner=owner, version=v))
        elif case == "archive":
            s.patch("people/A", dict(action="archive", version=1))
        elif case in ("heartbeat", "watermark"):
            s.now = START + 135
            if case == "heartbeat":
                s.mark("A", a)
            else:
                s.beat()
            s.mark("B", streams["B"])
            s.now = START + 141
            # Recover directly, without a poll or delivery attempt during the outage.
            if case == "heartbeat":
                s.beat()
        elif case in ("group", "source"):
            local = case == "group"
            s.send(dict(a[-1], group_id="A" if local else "unknown", text="冲突"), 422)
            s.request("resume", dict(source=SOURCE, gid="A" if local else None, evidence="核对复采"))
            s.beat()
        elif case == "rule":
            for v, enabled in enumerate((False, True), 1):
                s.patch("rules/r1", dict(version=v, enabled=enabled))
        elif case == "batch":
            # A third task joins and leaves; the original pair's versions never changed.
            s.request("people/C/tasks", dict(version=1, kind="call", title="复核", seconds=1))
            s.now += 1
            s.monitor.tick()
            extra, = s.rows("SELECT * FROM tasks WHERE kind='call' AND status='overdue'")
            close(s, extra)
        elif case == "schedule":
            task = s.task("A", "plan")
            s.patch("tasks/" + task["id"] + "/schedule", dict(version=task["version"], seconds=1, reason="改期"))
            s.now += 1
            s.monitor.tick()
        else:
            raise AssertionError(case)
        if case != "archive":
            s.mark("A", a)
        if case not in ("reply", "archive"):
            assert s.request()["sla"] == {"overdue": 2}
        else:
            assert s.task("A", "first")["status"] == ("done" if case == "reply" else "archived")
        assert not s.rows("SELECT owner FROM approvals")
        assert not s.batch()["ticket"]
        s.request("local-inbox", original, status=409)
        assert not inbox(s) and not s.rows("SELECT id FROM tasks WHERE delivered")
    return dict(http=s.counts, inbox=len(inbox(s)), remaining_approvals=len(s.rows("SELECT owner FROM approvals")))


def restart():
    s = Lab()
    with tempfile.TemporaryDirectory() as tmp:
        with s.running(tmp):
            original, a = dual(s, "restart")
        with s.running(tmp):
            s.request("local-inbox", original, status=409)
            assert not inbox(s)
            s.mark("A", a)
            assert s.batch() == original
            s.request("local-inbox", original)
        with s.running(tmp):
            s.request("local-inbox", original, status=409)
            assert len(inbox(s)) == 1
            return dict(http=s.counts, inbox=len(inbox(s)))


def route(s, job, case):
    close(s, s.task("C", "call"))
    close(s, s.task("A", "plan"))
    s.patch("people/A", dict(action="handover", version=1, job=job, owner="t2"))
    question = envelope("A", 1, START, "PF27001", job=job)
    answer = envelope("A", 2, START + (60 if case == "gap" else 255), "PF27001", "teacher_reply", "t2", job)
    s.send(question)
    history = [question, answer] if case == "gap" else [question]
    records = {}
    for elapsed in (239, 240, 255):
        s.now = START + elapsed
        s.beat()
        if elapsed == 255 and case != "timeout":
            s.send(answer)
            history = [question, answer]
        s.mark("A", history)
        row, = s.rows("SELECT * FROM rounds WHERE gid='A'")
        assert (row["round_id"], row["due_ts"]) == ("m1", START + 240)
        if case == "gap":
            expected = ("done" if elapsed == 255 else "review", 0)
        elif case == "late" and elapsed == 255:
            expected = ("done", 1)
        else:
            expected = ("pending", 0) if elapsed < 240 else ("overdue", 1)
        assert (row["status"], row["late"]) == expected, (job, case, elapsed, row)
        assert row["proof"] == ("m2" if row["status"] == "done" else "")
        owners = [b["owner"] for b in s.request()["batches"]]
        assert owners == (["t2"] if expected[0] == "overdue" else [])
        records[elapsed] = [row["status"], row["late"], owners]
    assert not inbox(s)
    return records


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for case in ("chat", "reply", "handover", "archive", "heartbeat", "watermark", "group", "source",
                 "rule", "batch", "schedule"):
        with tempfile.TemporaryDirectory() as tmp, Lab().running(tmp) as scene:
            print(case, json.dumps(dual(scene, case)), flush=True)
    print("restart", json.dumps(restart()), flush=True)
    for job in ("planner", "dean"):
        for case in ("timeout", "late", "gap"):
            with tempfile.TemporaryDirectory() as tmp, Lab().running(tmp) as scene:
                print(job, case, json.dumps(route(scene, job, case)), flush=True)
