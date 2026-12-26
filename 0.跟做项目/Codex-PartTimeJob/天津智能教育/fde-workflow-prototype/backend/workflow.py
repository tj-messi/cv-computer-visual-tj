"""Replay business commands. All writes share Monitor's single writer and clock."""

import json
import secrets
import sqlite3
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import Field

from .compliance import check_compliance_redlines, evaluate_student_risk, generate_4part_feedback, mask_pii
from .monitor import SOURCE, SECOND, Strict, canonical, digest

Id = Annotated[str, Field(pattern="^[A-Za-z0-9_-]{1,48}$")]
Text = Annotated[str, Field(min_length=1, max_length=160)]
Percent = Annotated[int, Field(ge=0, le=100)]
Job = Literal["tutor", "planner", "dean", "advisor"]
DAY = 86400


class Staff(Strict):
    id: Id
    name: Text
    roles: list[Job] = Field(min_length=1, max_length=4)


class Leave(Strict):
    replacement: Id | None = None


class School(Strict):
    id: Id
    name: Text
    tier: Text
    difficulty: Text


class Lead(Strict):
    gid: Id
    name: Text
    college: Text
    course: Text
    channel: Text
    referrer: Id | None = None
    source: Literal["replay-admin", "replay-secondary"] = SOURCE
    jobs: dict[Job, Id]


class Version(Strict):
    version: int = Field(gt=0)


class Payment(Version):
    payment: Literal["deposit", "paid"]
    amount: int = Field(gt=0)


class Setup(Version):
    school: Id | None = None
    selection: Literal["new", "assessing", "confirmed"]
    course_open: bool
    account_note: Text | None = None
    material: Literal["pending", "sent", "signed"]
    tracking: Text | None = None
    bound: bool


class Result(Version):
    year: int = Field(ge=2000, le=2100)
    total: int = Field(ge=0, le=500)
    subject: int = Field(ge=0, le=150)
    result: Literal["direct", "transfer", "failed"]
    admitted: Id | None = None


class Rule(Version):
    enabled: bool


class Resume(Strict):
    source: Literal["replay-admin", "replay-secondary"]
    gid: Id | None = None
    evidence: Text


class Reschedule(Version):
    seconds: int = Field(gt=0, le=365 * DAY)
    reason: Text


class Risk(Version):
    attendance_rate: Percent | None = None
    completion_rate: Percent | None = None
    homework_missing_days: int | None = Field(default=None, ge=0)
    missed_streak: int | None = Field(default=None, ge=0)
    declining: bool = False
    silent_weeks: int = Field(default=0, ge=0)


class Feedback(Version):
    notes: Text


class Renewal(Version):
    consumed: Percent
    before: Percent
    after: Percent
    days: int = Field(ge=0, le=365)


class Sign(Strict):
    version: str
    content: str


def safe(text):
    if check_compliance_redlines(text):
        raise HTTPException(422, "含违规承诺")
    return text


def current(c, gid, version):
    row = c.execute(
        "SELECT * FROM roster WHERE gid=? AND version=? AND NOT archived", (gid, version)
    ).fetchone()
    if not row:
        raise HTTPException(409, "学员状态已变化")
    return row


def log(c, gid, now, action, detail):
    c.execute("INSERT INTO changes VALUES (?,?,?,?)", (gid, now, action, canonical(detail)))


def move(c, row, now, stage):
    log(c, row["gid"], now, "stage", dict(stage=row["stage"], duration=now - row["entered"]))
    c.execute("UPDATE roster SET stage=?,entered=? WHERE gid=?", (stage, now, row["gid"]))


def archive(c, row, now):
    move(c, row, now, 4)
    c.execute("UPDATE roster SET archived=1,version=version+1 WHERE gid=?", (row["gid"],))
    c.execute("UPDATE bindings SET until=? WHERE gid=? AND until IS NULL", (now, row["gid"]))
    c.execute("UPDATE drafts SET status='expired' WHERE gid=? AND status='pending'", (row["gid"],))
    c.execute(
        """UPDATE tasks SET status='archived',version=version+1 WHERE gid=?
                 AND status IN ('pending','review','overdue')""",
        (row["gid"],),
    )


def jobs(c, gid):
    return dict(c.execute("SELECT job,staff FROM bindings WHERE gid=? AND until IS NULL", (gid,)))


def install(api, engine, admin):
    @api.post("/api/staff")
    def hire(person: Staff, actor=admin):
        with engine.transaction() as (c, now):
            if not c.execute(
                "INSERT OR IGNORE INTO staff VALUES (?,?,?,?,NULL)",
                (person.id, person.name, ",".join(person.roles), now),
            ).rowcount:
                raise HTTPException(409, "重复工号")
        return {"id": person.id}

    @api.post("/api/staff/{staff}/leave")
    def leave(staff: str, change: Leave, actor=admin):
        with engine.transaction() as (c, now):
            rows = c.execute(
                "SELECT gid,job FROM bindings WHERE staff=? AND until IS NULL", (staff,)
            ).fetchall()
            gids = sorted({r[0] for r in rows})
            if change.replacement == staff or (gids and not change.replacement):
                raise HTTPException(409, {"affected": gids})
            if not c.execute(
                "UPDATE staff SET left_at=? WHERE id=? AND left_at IS NULL", (now, staff)
            ).rowcount:
                raise HTTPException(409, "工号不在岗")
            for gid, job in rows:
                engine.bind(c, gid, job, change.replacement, now)
            for gid in gids:
                c.execute("UPDATE roster SET version=version+1 WHERE gid=?", (gid,))
                log(c, gid, now, "leave", [staff, change.replacement])
            return {"affected": gids}

    @api.post("/api/schools")
    def school(item: School, actor=admin):
        with engine.transaction() as (c, _):
            if not c.execute(
                "INSERT OR IGNORE INTO schools VALUES (?,?,?,?)",
                (item.id, item.name, item.tier, item.difficulty),
            ).rowcount:
                raise HTTPException(409)
        return {"id": item.id}

    @api.get("/api/schools")
    def schools(tier: str = "", difficulty: str = "", q: str = "", actor=admin):
        with engine.transaction(read=True) as (c, _):
            return [
                dict(
                    r,
                    students=[
                        p[0]
                        for p in c.execute(
                            "SELECT student FROM roster WHERE school=? AND NOT archived ORDER BY student LIMIT 100",
                            (r[0],),
                        )
                    ],
                )
                for r in c.execute(
                    """SELECT * FROM schools WHERE (?='' OR tier=?) AND (?='' OR difficulty=?)
                                      AND instr(name,?) ORDER BY id LIMIT 100""",
                    (tier, tier, difficulty, difficulty, q),
                )
            ]

    @api.post("/api/leads")
    def lead(item: Lead, actor=admin):
        if len(item.jobs) != 4:
            raise HTTPException(422, "岗位不全")
        with engine.transaction() as (c, now):
            if (
                item.referrer
                and not c.execute("SELECT 1 FROM roster WHERE student=?", (item.referrer,)).fetchone()
            ):
                raise HTTPException(422, "无关联学号")
            number = "PF27%03d" % (c.execute("SELECT count(*) FROM roster").fetchone()[0] + 1)
            profile = dict(college=item.college, course=item.course, channel=item.channel, payment="unpaid")
            try:
                c.execute(
                    """INSERT INTO roster(gid,name,student,source,entered,referrer,profile)
                             VALUES(?,?,?,?,?,?,?)""",
                    (item.gid, item.name, number, item.source, now, item.referrer, canonical(profile)),
                )
            except sqlite3.IntegrityError:
                raise HTTPException(409, "重复建档")
            for job, staff in item.jobs.items():
                engine.bind(c, item.gid, job, staff, now)
            engine.add(c, item.gid, "call", "24 小时二次回访", now + DAY)
            return {"student": number, "version": 1}

    @api.patch("/api/people/{gid}/payment")
    def pay(gid: str, item: Payment, actor=admin):
        with engine.transaction() as (c, now):
            row = current(c, gid, item.version)
            if row["stage"] != 1:
                raise HTTPException(409)
            profile = dict(json.loads(row["profile"]), payment=item.payment, amount=item.amount, paid_at=now)
            c.execute("UPDATE roster SET profile=?,version=version+1 WHERE gid=?", (canonical(profile), gid))
            if item.payment == "paid":
                move(c, row, now, 2)
                delay = c.execute("SELECT seconds FROM rules WHERE id='r3'").fetchone()[0]
                engine.add(c, gid, "setup", "核对择校、课程与物料", now + delay)
        return {"version": item.version + 1}

    @api.patch("/api/people/{gid}/setup")
    def setup(gid: str, item: Setup, actor=admin):
        with engine.transaction() as (c, now):
            row = current(c, gid, item.version)
            if row["stage"] != 2 or (row["bound"] and not item.bound):
                raise HTTPException(409)
            if (
                item.selection == "confirmed"
                and not item.school
                or item.material != "pending"
                and not item.tracking
                or item.school
                and not c.execute("SELECT 1 FROM schools WHERE id=?", (item.school,)).fetchone()
            ):
                raise HTTPException(422)
            profile = dict(json.loads(row["profile"]), setup=item.model_dump(exclude={"version"}))
            c.execute(
                """UPDATE roster SET bound=coalesce(bound,?),school=?,profile=?,version=version+1
                         WHERE gid=?""",
                (now if item.bound else None, item.school, canonical(profile), gid),
            )
            ready = (
                item.bound
                and item.selection == "confirmed"
                and item.course_open
                and item.material == "signed"
            )
            if ready:
                move(c, row, now, 3)
                c.execute(
                    "UPDATE tasks SET status='done',version=version+1 WHERE gid=? AND kind='setup'", (gid,)
                )
            return {"stage": 3 if ready else 2, "version": item.version + 1}

    @api.post("/api/people/{gid}/outcome")
    def outcome(gid: str, item: Result, actor=admin):
        with engine.transaction() as (c, now):
            row = current(c, gid, item.version)
            if row["stage"] != 3:
                raise HTTPException(409)
            if (
                item.result != "failed"
                and not c.execute("SELECT 1 FROM schools WHERE id=?", (item.admitted,)).fetchone()
            ):
                raise HTTPException(422)
            staff = jobs(c, gid)
            profile = dict(
                json.loads(row["profile"]), name=row["name"], referrer=row["referrer"], school=row["school"]
            )
            c.execute(
                "INSERT INTO outcomes VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    row["student"],
                    item.year,
                    item.total,
                    item.subject,
                    item.result,
                    item.admitted,
                    staff["tutor"],
                    staff["planner"],
                    canonical(profile),
                ),
            )
            archive(c, row, now)
            return {"student": row["student"], "jobs": staff, "profile": profile}

    @api.get("/api/kpi/{staff}")
    def kpi(staff: str, year: int = 0, actor=admin):
        with engine.transaction(read=True) as (c, _):
            return dict(
                c.execute(
                    """SELECT count(*) AS students, avg(result!='failed') AS rate,
                avg(subject) AS mean,coalesce(sum((SELECT count(*) FROM roster r WHERE r.referrer=o.student)),0)
                AS referrals FROM outcomes o WHERE (tutor=? OR planner=?) AND (?=0 OR year=?)""",
                    (staff, staff, year, year),
                ).fetchone()
            )

    @api.patch("/api/rules/{rule}")
    def toggle(rule: str, item: Rule, actor=admin):
        with engine.transaction() as (c, now):
            if not c.execute(
                "UPDATE rules SET enabled=?,version=version+1 WHERE id=? AND version=?",
                (item.enabled, rule, item.version),
            ).rowcount:
                raise HTTPException(409)
            engine.scan(c, now)
        return {"version": item.version + 1}

    @api.post("/api/resume")
    def resume(item: Resume, actor=admin):
        safe(item.evidence)
        with engine.transaction() as (c, now):
            updated = (
                c.execute(
                    "UPDATE roster SET paused=0,verified=0 WHERE source=? AND gid=? AND paused=1",
                    (item.source, item.gid),
                )
                if item.gid
                else c.execute(
                    "UPDATE sources SET paused=0,beat=0 WHERE source=? AND paused=1", (item.source,)
                )
            )
            if not updated.rowcount:
                raise HTTPException(409)
            log(c, item.gid, now, "resume", item.model_dump())
            if item.gid:
                c.execute("DELETE FROM marks WHERE gid=?", (item.gid,))
            engine.scan(c, now, item.gid)
        return {"receipt": "resumed"}

    @api.patch("/api/tasks/{task}/schedule")
    def schedule(task: str, item: Reschedule, actor=admin):
        safe(item.reason)
        with engine.transaction() as (c, now):
            row = c.execute(
                """SELECT * FROM tasks WHERE id=? AND version=? AND kind='plan'
                               AND status IN ('pending','overdue')""",
                (task, item.version),
            ).fetchone()
            if not row:
                raise HTTPException(409)
            due = now + item.seconds
            log(c, row["gid"], now, "schedule", dict(task=task, old=row["due"], new=due, reason=item.reason))
            c.execute(
                "UPDATE tasks SET due=?,status='pending',delivered=0,version=version+1 WHERE id=?",
                (due, task),
            )
            return {"due": due}

    @api.post("/api/people/{gid}/risk")
    def risk(gid: str, item: Risk, actor=admin):
        with engine.transaction() as (c, now):
            current(c, gid, item.version)
            messages = [
                {"sender": "student", "text": r[0]}
                for r in c.execute(
                    """
                SELECT json_extract(payload,'$.text') FROM events WHERE group_id=? AND event_ts>=?
                AND json_extract(payload,'$.sender_role')='student'""",
                    (gid, now - 7 * DAY),
                )
            ]
            level, reasons = evaluate_student_risk(item.model_dump(), messages=messages)
            c.execute("UPDATE roster SET risk=?,version=version+1 WHERE gid=?", (level, gid))
            log(c, gid, now, "risk", dict(item.model_dump(), level=level))
            if level in ("medium", "high"):
                title = "联合回访 · 24 小时" if level == "high" else "微进步沟通"
                existing = c.execute(
                    """UPDATE tasks SET title=?,due=min(due,?),version=version+1
                                        WHERE gid=? AND kind='risk' AND status IN ('pending','overdue')""",
                    (title, now + DAY, gid),
                )
                if not existing.rowcount:
                    engine.add(c, gid, "risk", title, now + DAY)
            return {"level": level, "reasons": reasons, "version": item.version + 1}

    @api.post("/api/people/{gid}/drafts")
    def draft(gid: str, item: Feedback | Renewal, actor=admin):
        with engine.transaction() as (c, now):
            row = current(c, gid, item.version)
            if isinstance(item, Feedback):
                kind = "feedback"
                notes = mask_pii(safe(item.notes), [row["name"]]).replace(row["student"], "学员")
                content = generate_4part_feedback({"name": "本班"}, notes)["masked_preview"]
            else:
                if not (60 <= item.consumed <= 75 or item.days in (30, 15, 7)):
                    raise HTTPException(409, "未到续费窗口")
                kind = "renewal"
                content = (
                    f"课消 {item.consumed}%，测评 {item.before} → {item.after}，剩余 {item.days} 天。"
                    "请顾问核对成长记录与下阶段安排。"
                )
            safe(content)
            key = secrets.token_hex(8)
            version = digest([key, content])
            c.execute("INSERT INTO drafts VALUES (?,?,?,?,?,'pending')", (key, gid, kind, content, version))
            return {"id": key, "version": version, "content": content, "status": "pending"}

    @api.post("/api/drafts/{key}/approve")
    def sign(key: str, item: Sign, actor=admin):
        safe(item.content)
        with engine.transaction() as (c, _):
            if not c.execute(
                """UPDATE drafts SET status='approved' WHERE id=? AND version=? AND content=?
                                AND status='pending'""",
                (key, item.version, item.content),
            ).rowcount:
                raise HTTPException(409)
        return {"status": "approved"}
