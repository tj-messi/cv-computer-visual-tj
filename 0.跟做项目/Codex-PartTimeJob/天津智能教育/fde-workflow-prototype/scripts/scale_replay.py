"""Reproducible offline acceptance: source oracle, loopback peak and wall-clock restart."""

import argparse
import csv
import json
import os
import platform
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from scale_cases import Lab, START, SOURCE, DAY, SETUP, envelope, watermark, contract
from backend.monitor import Event, Mark, Heartbeat

SEED = 2718


def source(rng, students, history, at):
    # Truth is drawn before delivery. No backend state or projection helpers determine labels.
    order = list(students)
    rng.shuffle(order)
    for i, gid in enumerate(order):
        first = len(history[gid]) + 1
        fault = "reply_gap" if i < 3 else "question_gap" if i < 5 else "blind" if i == 5 else "none"
        late = 6 <= i < 31
        delay = 130 if late else rng.choice([0, 35, 60, 90, 119])
        job = rng.choice(["tutor", "tutor", "planner", "dean"]) if not late and fault == "none" else "tutor"
        teacher = {"planner": "x2", "dean": "x3", "tutor": f"x{int(gid[1:])%14}"}[job]
        due = at + (120 if job == "tutor" else 240)

        def message(j, offset, kind, text):
            return envelope(gid, first + j, at + offset, students[gid], kind, teacher, job, text)

        items = [
            message(0, 0, "question", "边界条件怎么选"),
            message(1, min(1, delay), "other" if fault == "question_gap" else "question", "补充条件"),
            message(2, min(2, delay), "other", "收到"),
            message(3, delay, "teacher_reply", "先确定对称性"),
        ]
        yield gid, items, (gid, items[0]["message_id"], due), fault, late


def virtual(out):
    rng = random.Random(SEED)
    counts = Counter()
    faults = Counter()
    failures = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp, Lab().running(tmp) as s, (out / "rounds.csv").open(
        "x", newline="", encoding="utf8"
    ) as f:
        students = s.provision()
        for i, gid in enumerate(students):
            s.request(f"people/{gid}/tasks", dict(version=3, kind="plan", seconds=DAY, title="周测复盘"))
            if i % 2 == 0:
                task = s.task(gid, "plan")
                s.patch(f"tasks/{task['id']}/schedule", dict(version=1, seconds=3 * DAY, reason="联考调整"))
        for i in range(10):
            gid = f"U{i}"
            s.lead(gid, ref=students[f"G{i:03d}"])
            s.pay(gid)
            s.patch(f"people/{gid}/setup", dict(SETUP, material="sent"))
        setup_http = dict(s.counts)
        history = {g: [] for g in students}
        engine = s.monitor
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "round",
                "due_ts",
                "fault",
                "observed_at",
                "expected",
                "observed",
                "truth_late",
                "observed_late",
                "review_seconds",
                "final_expected",
                "final",
                "final_late",
            ]
        )

        def post(model, obj):
            receipt = engine.ingest(model, obj)["receipt"]
            counts[receipt] += 1
            return receipt

        def snapshot():
            return {
                (r["gid"], r["round_id"], r["due_ts"]): (r["status"], r["late"])
                for r in s.rows("SELECT * FROM rounds WHERE status!='merged'")
            }

        for day in range(7):
            s.now = START + day * DAY
            engine.tick()
            if day in (1, 3):
                due = s.rows("SELECT * FROM tasks WHERE kind='plan' AND gid LIKE 'G%' AND status='overdue'")
                assert len(due) == 50
                for t in due:
                    s.patch(
                        "tasks/" + t["id"], dict(kind="plan", version=t["version"], evidence="已核对周测")
                    )
                counts["plan_closed"] += len(due)
            if day == 2:
                calls = s.rows("SELECT * FROM tasks WHERE kind='call' AND gid LIKE 'G%' AND status='overdue'")
                assert len(calls) == 100
                for t in calls:
                    s.patch(
                        "tasks/" + t["id"], dict(kind="call", version=t["version"], evidence="已核对二访")
                    )
                counts["call_closed"] += len(calls)
            if day == 5:
                for v, expected in enumerate((10, 0, 10)):
                    if v:
                        s.patch("rules/r3", dict(version=v, enabled=v == 2))
                    assert (
                        len(s.rows("SELECT id FROM tasks WHERE kind='setup' AND status='overdue'"))
                        == expected
                    )
            if day == 6:
                for i in range(10):
                    assert s.patch(f"people/U{i}/setup", dict(SETUP, version=3))["stage"] == 3
                counts["signed"] = 10
            for hour in (9, 15, 19, 22):
                at = START + day * DAY + hour * 3600
                plan = list(source(rng, students, history, at))
                # Sample at the tutor deadline. Planner/dean replies are already closed.
                s.now = at + 120
                post(Heartbeat, dict(source_account=SOURCE))
                delayed = []
                for gid, items, key, fault, late in plan:
                    faults[fault] += 1
                    source_now = items[:-1] if late or fault == "blind" else items
                    visible = [
                        m
                        for m in source_now
                        if not (
                            fault == "reply_gap"
                            and m == items[-1]
                            or fault == "question_gap"
                            and m == items[0]
                        )
                    ]
                    if rng.random() < 0.1:
                        visible.reverse()
                        counts["reordered_windows"] += 1
                    for m in visible:
                        assert post(Event, m) == "accepted"
                        if rng.random() < 0.05:
                            assert post(Event, m) == "duplicate"
                    post(Mark, watermark(gid, history[gid] + source_now, s.now))
                    delayed.append([m for m in items if m not in visible])
                observed = snapshot()
                info = {r["gid"]: r for r in s.rows("SELECT gid,verified,count FROM roster")}
                s.now += 15
                post(Heartbeat, dict(source_account=SOURCE))
                for (gid, items, key, fault, late), missing in zip(plan, delayed):
                    history[gid].extend(items)
                    for msg in missing:
                        assert post(Event, msg) == "accepted"
                    if missing:
                        post(Mark, watermark(gid, history[gid], s.now))
                final = snapshot()
                for gid, items, key, fault, late in plan:
                    status, flag = observed.get(key, ("absent", 0))
                    if (
                        status == "absent"
                        and not info[gid]["verified"]
                        and info[gid]["count"] == len(history[gid]) - 1
                    ):
                        status = "group_gap"
                    want = {"reply_gap": "review", "question_gap": "group_gap", "blind": "overdue"}.get(
                        fault, "overdue" if late else "done"
                    )
                    actual, end_flag = final.get(key, ("absent", 0))
                    row = (
                        *key,
                        fault,
                        at + 120,
                        want,
                        status,
                        int(late),
                        flag,
                        15 if fault.endswith("gap") else 0,
                        "done",
                        actual,
                        end_flag,
                    )
                    writer.writerow(row)
                    if (
                        status != want
                        or flag != int(want == "overdue")
                        or actual != "done"
                        or end_flag != int(late)
                    ):
                        failures.append(row)
                    if fault == "none":
                        counts["fp"] += int(not late and status == "overdue")
                        counts["fn"] += int(late and status != "overdue")
                        counts["late"] += int(late)
                    if fault.endswith("gap"):
                        counts["converged"] += int(actual == "done" and end_flag == int(late))
            assert len(final) == (day + 1) * 400
            print("A day", day + 1, counts["accepted"], flush=True)
        s.now = START + 7 * DAY
        engine.tick()
        assert s.rows("SELECT count(*) n FROM events")[0]["n"] == counts["accepted"] >= 10000
        assert s.rows("SELECT count(*) n FROM tasks WHERE kind='call' AND status='overdue'")[0]["n"] == 11
        state = s.request()
        assert (
            state["stages"] == {"1": 1, "3": 112} and state["sla"] == {"done": 2800} and state["late"] == 700
        )
        assert not s.rows("SELECT * FROM local_inbox")
        assert s.rows("PRAGMA integrity_check")[0]["integrity_check"] == "ok"
        http = s.counts
    # HTTP business scenarios use a separate clean fixture, never included in the message denominator.
    with tempfile.TemporaryDirectory() as tmp, Lab().running(tmp) as s:
        cases = contract(s)
    return dict(
        seconds=round(time.perf_counter() - start, 3),
        counts=counts,
        faults=faults,
        windows=28,
        review_seconds=15,
        rounds=len(final),
        setup_http=setup_http,
        total_http=http,
        assertions=cases,
        integrity="ok",
        failures=failures[:20],
        mismatches=len(failures),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["A", "B", "C", "UI", "all"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if not __debug__ or args.runs < 1:
        parser.error("Assertions and at least one run required")
    out = args.out.resolve()
    if any(p.lower() in ("client_data", "data") for p in out.parts):
        parser.error("Choose a fresh report folder")
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        seed=SEED,
        platform=platform.platform(),
        cpu=platform.processor(),
        cores=os.cpu_count(),
        python=sys.version,
        command=sys.argv[1:],
    )
    (out / "machine.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    for name in ("A", "B", "C", "UI") if args.suite == "all" else [args.suite]:
        for n in range(1, (1 if name == "UI" else args.runs) + 1):
            folder = out / f"{name}{n}"
            folder.mkdir()
            if name == "A":
                result = virtual(folder)
            else:
                from scale_peak import peak, real, ui

                result = {"B": peak, "C": real, "UI": ui}[name](folder)
            raw = json.dumps(result, indent=2)
            (folder / "result.json").write_text(raw, encoding="utf8")
            print(name, n, json.dumps(result) if name != "B" else "matrix recorded", flush=True)
            assert not result.get("failures"), result["failures"]


if __name__ == "__main__":
    main()
