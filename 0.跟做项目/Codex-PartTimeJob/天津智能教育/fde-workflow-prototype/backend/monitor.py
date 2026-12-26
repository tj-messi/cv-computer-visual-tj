"""Stage 1: isolated SQLite ledger, first-response projection and local inbox."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import time
import threading
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .compliance import check_compliance_redlines

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "replay-admin"
SECOND = "replay-secondary"
KINDS = {"first": "群首响", "call": "咨询回访", "plan": "学习计划", "setup": "建群核对",
         "human": "人工核查", "risk": "督学干预"}
TEACHERS = {"t1": "陈老师", "t2": "宋老师"}
SCHEMA = """
CREATE TABLE runtime(started INTEGER, scanned INTEGER, sla INTEGER);
CREATE TABLE sources(source TEXT PRIMARY KEY, beat INTEGER DEFAULT 0, paused INTEGER DEFAULT 0);
CREATE TABLE staff(id TEXT PRIMARY KEY,name TEXT,roles TEXT,joined INTEGER,left_at INTEGER);
CREATE TABLE bindings(gid TEXT, job TEXT, staff TEXT, since INTEGER, until INTEGER);
CREATE UNIQUE INDEX current_job ON bindings(gid,job) WHERE until IS NULL;
CREATE INDEX history ON bindings(gid,job,since);
CREATE TABLE rules(id TEXT PRIMARY KEY, seconds INTEGER, enabled INTEGER DEFAULT 1, version INTEGER DEFAULT 1);
CREATE TABLE schools(id TEXT PRIMARY KEY,name TEXT,tier TEXT,difficulty TEXT);
CREATE TABLE outcomes(student TEXT PRIMARY KEY,year INTEGER,total INTEGER,subject INTEGER,result TEXT,
    admitted TEXT,tutor TEXT,planner TEXT,profile TEXT);
CREATE TABLE changes(gid TEXT,at INTEGER,action TEXT,detail TEXT);
CREATE TABLE drafts(id TEXT PRIMARY KEY,gid TEXT,kind TEXT,content TEXT,version TEXT,status TEXT);
CREATE TABLE roster(gid TEXT PRIMARY KEY, name TEXT, student TEXT UNIQUE, owner TEXT,
    source TEXT DEFAULT 'replay-admin', bound INTEGER, paused INTEGER DEFAULT 0,
    count INTEGER DEFAULT 0, verified INTEGER DEFAULT 0,
    stage INTEGER DEFAULT 1, entered INTEGER, profile TEXT DEFAULT '{}', referrer TEXT,
    school TEXT, risk TEXT DEFAULT 'unknown',
    archived INTEGER DEFAULT 0, version INTEGER DEFAULT 1);
CREATE TABLE events(source_account TEXT, group_id TEXT, message_id TEXT, cursor INTEGER,
    event_ts INTEGER, received INTEGER, payload TEXT, kind TEXT, job TEXT,
    PRIMARY KEY(source_account,group_id,message_id), UNIQUE(source_account,group_id,cursor));
CREATE TABLE marks(gid TEXT PRIMARY KEY, cursor INTEGER, through_ts INTEGER, digest TEXT);
CREATE INDEX chronology ON events(group_id,event_ts,cursor);
CREATE INDEX events_by_group ON events(group_id,cursor);
CREATE TABLE tasks(id TEXT PRIMARY KEY, gid TEXT, kind TEXT, title TEXT, due INTEGER,
    job TEXT, late INTEGER DEFAULT 0, replied INTEGER, manual INTEGER DEFAULT 0,
    opening TEXT, status TEXT, evidence TEXT DEFAULT '', version INTEGER DEFAULT 1,
    delivered INTEGER DEFAULT 0, UNIQUE(gid,opening));
CREATE INDEX queue ON tasks(kind,status,due);
CREATE INDEX by_person ON tasks(gid,status,due);
CREATE TABLE rounds(gid TEXT,round_id TEXT,due_ts INTEGER,status TEXT,late INTEGER,proof TEXT,
    PRIMARY KEY(gid,round_id,due_ts));
CREATE TRIGGER round_insert AFTER INSERT ON tasks WHEN NEW.kind='first' BEGIN
    INSERT INTO rounds VALUES(NEW.gid,NEW.opening,NEW.due,NEW.status,NEW.late,NEW.evidence);
END;
CREATE TRIGGER round_update AFTER UPDATE OF status,late,evidence ON tasks WHEN NEW.kind='first' BEGIN
    UPDATE rounds SET status=NEW.status,late=NEW.late,proof=NEW.evidence
    WHERE gid=NEW.gid AND round_id=NEW.opening AND due_ts=NEW.due;
END;
CREATE TABLE approvals(owner TEXT PRIMARY KEY, version TEXT, content TEXT, ticket TEXT);
CREATE TABLE local_inbox(version TEXT PRIMARY KEY, owner TEXT, content TEXT, received INTEGER);
"""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Heartbeat(Strict):
    source_account: Literal["replay-admin", "replay-secondary"]


class GroupReport(Heartbeat):
    group_id: str = Field(pattern="^[A-Za-z0-9_-]{1,48}$")
    cursor: int = Field(ge=0, le=2**53)


class Event(GroupReport):
    cursor: int = Field(ge=1, le=2**53)
    message_id: str = Field(min_length=1, max_length=96)
    sender_id: str = Field(min_length=1, max_length=96)
    sender_role: Literal["student", "teacher"]
    event_ts: int = Field(gt=0, le=2**53)
    event: Literal["question", "teacher_reply", "teacher_nonanswer", "other"]
    job: Literal["tutor", "planner", "dean"] = "tutor"
    text: str = Field(min_length=1, max_length=2000)
    # Optional semantic-audit fields. Older callers can omit them.
    semantic_label: Literal["answer", "non_answer", "uncertain", "not_applicable"] | None = None
    semantic_score: float | None = Field(default=None, ge=0, le=1)
    semantic_reason: str | None = Field(default=None, max_length=240)


class Mark(GroupReport):
    through_ts: int = Field(gt=0, le=2**53)
    digest: str = Field(pattern="^[a-f0-9]{64}$")


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(items):
    return hashlib.sha256(canonical(items).encode()).hexdigest()


def schema(conn):
    return conn.execute("SELECT name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()


@contextmanager
def single_instance(folder):
    # An OS lock is released on crash; the file itself is not a liveness signal.
    with (folder / ".monitor.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Monitor:
    def __init__(self, clock=time.time):
        self.clock = clock
        self.writer = threading.Lock()
        self.lag = []

    @contextmanager
    def open(self):
        path = os.environ.get("PHYSFLOW_DATA_DIR")
        if not path or not Path(path).is_absolute():
            raise RuntimeError("Set an absolute PHYSFLOW_DATA_DIR or run scripts/replay.py")
        folder = Path(path).resolve()
        self.path = folder / "physflow.db"
        if folder.is_relative_to(ROOT) or "client_data" in (s.lower() for s in folder.parts):
            raise RuntimeError("Use a separate replay directory outside the application")
        if os.getenv("PHYSFLOW_MODE") != "replay":
            # No customer database is provisioned or migrated by this offline release.
            raise RuntimeError("Live mode unavailable: no supported production database")
        folder.mkdir(parents=True, exist_ok=True)
        config = dotenv_values(folder / ".env", interpolate=False, encoding="utf-8-sig")
        self.keys = {role: config[f"PHYSFLOW_{role.upper()}_KEY"]
                     for role in ("admin", "A", "collector", "audit", "collector2", "audit2")
                     if config.get(f"PHYSFLOW_{role.upper()}_KEY")}
        for key, value in config.items():
            if key.startswith("PHYSFLOW_STAFF_") and value:
                self.keys["staff:" + key[15:]] = value
        self.interval = float(config.get("PHYSFLOW_SCAN_SECONDS", "15"))
        sla = int(config.get("PHYSFLOW_SLA_SECONDS", "120"))
        if not (0.1 <= self.interval <= 60 and 1 <= sla <= 86400):
            raise RuntimeError("Invalid replay timing")
        if any(p.is_symlink() or p.name not in {".env", ".monitor.lock", "physflow.db",
                                                       "physflow.db-journal", "physflow.db-wal",
                                                       "physflow.db-shm"} for p in folder.iterdir()):
            raise RuntimeError("Not a dedicated replay directory")
        with single_instance(folder):
            if self.path.exists():
                with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as disk, \
                        closing(sqlite3.connect(":memory:")) as expected:
                    expected.executescript(SCHEMA)
                    if schema(disk) != schema(expected) or disk.execute("SELECT count(*) FROM runtime").fetchone()[0] != 1:
                        raise RuntimeError("Unknown database; refusing to modify it")
            else:
                now = int(self.clock())
                with closing(sqlite3.connect(self.path)) as c, c:
                    c.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
                    c.execute("INSERT INTO runtime VALUES (?,0,?)", (now, sla))
                    c.executemany("INSERT INTO sources(source) VALUES (?)", [(SOURCE,), (SECOND,)])
                    c.executemany("INSERT INTO rules(id,seconds) VALUES (?,?)",
                                  [("r1", sla), ("r2", sla*2), ("r3", 5*86400)])
                    c.executemany("INSERT INTO staff VALUES (?,?,'tutor,planner,dean,advisor',?,NULL)",
                                  [(key, name, now) for key, name in TEACHERS.items()])
                    for gid, name, student in [("A", "林晓", "PF27001"), ("B", "周宁", "PF27002"),
                                               ("C", "许言", "LEAD03")]:
                        c.execute("""INSERT INTO roster(gid,name,student,owner,bound,entered,stage)
                                     VALUES (?,?,?,'t1',?,?,?)""",
                                  (gid, name, student, None if gid == "C" else now, now, 1 if gid == "C" else 3))
                        for job in ("tutor", "planner", "dean", "advisor"):
                            self.bind(c, gid, job, "t1", now)
                    self.add(c, "C", "call", "建群前确认试听时间", now + 30)
                    self.add(c, "A", "plan", "核对量子力学周计划", now + 60)
            c = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
            try:
                c.execute("PRAGMA journal_mode=WAL")
                c.execute("PRAGMA synchronous=FULL")
                self.connection = c
                self.tick()
                yield
            finally:
                with self.writer:
                    c.close()
                    self.connection = None

    @contextmanager
    def transaction(self, read=False):
        # The OS lock grants this instance one writer. Readers use separate WAL snapshots.
        with nullcontext() if read else self.writer:
            conn = closing(sqlite3.connect(self.path.as_uri()+"?mode=ro",uri=True)) if read else nullcontext(self.connection)
            with conn as c, c:
                c.row_factory = sqlite3.Row
                c.execute("BEGIN" if read else "BEGIN IMMEDIATE")
                now = int(self.clock())
                yield c, now
                if not read:
                    self.expire_approvals(c, now)

    @staticmethod
    def bind(c, gid, job, staff, now):
        row = c.execute("SELECT roles FROM staff WHERE id=? AND left_at IS NULL", (staff,)).fetchone()
        if not row or job not in row[0].split(","):
            raise HTTPException(409, "无有效接替岗位")
        c.execute("UPDATE bindings SET until=? WHERE gid=? AND job=? AND until IS NULL", (now, gid, job))
        c.execute("INSERT INTO bindings VALUES (?,?,?,?,NULL)", (gid, job, staff, now))
        if job == "tutor":
            c.execute("UPDATE roster SET owner=? WHERE gid=?", (staff, gid))
        c.execute("UPDATE drafts SET status='expired' WHERE gid=? AND status='pending'", (gid,))

    @staticmethod
    def add(c, gid, kind, title, due, opening=None, job=None):
        job = job or {"call": "advisor", "plan": "planner"}.get(kind, "dean")
        c.execute("""INSERT INTO tasks(id,gid,kind,title,due,opening,status,job)
                     VALUES(?,?,?,?,?,?,'pending',?) ON CONFLICT(gid,opening) DO NOTHING""",
                  (secrets.token_hex(6), gid, kind, title, due, opening, job))

    def ingest(self, model, data, source=SOURCE):
        gid = data.get("group_id") if isinstance(data, dict) else None
        if not isinstance(gid, str) or model is Heartbeat:
            gid = None
        try:
            obj = model.model_validate(data)
        except ValidationError:
            obj = None
        with self.transaction() as (c, now):
            src = c.execute("SELECT * FROM sources WHERE source=?", (source,)).fetchone()
            binding = c.execute("SELECT * FROM roster WHERE gid=? AND source=? AND bound IS NOT NULL",
                                (gid, source)).fetchone()
            if src["paused"] or (binding and binding["paused"]):
                raise HTTPException(409, "来源已停用，待核")
            try:
                if not obj or obj.source_account != source:
                    raise ValueError
                if model is Heartbeat:
                    if now - src["beat"] > 20:
                        self.scan(c, now)
                        self.expire_approvals(c, now)
                    c.execute("UPDATE sources SET beat=? WHERE source=?", (now, source))
                    self.scan(c, now)
                    return {"receipt": "heartbeat"}
                if not binding or binding["archived"]:
                    raise ValueError
                result = self.record(c, now, obj, binding)
            except (ValueError, sqlite3.IntegrityError):
                if binding:
                    c.execute("UPDATE roster SET paused=1 WHERE gid=?", (gid,))
                else:
                    c.execute("UPDATE sources SET paused=1 WHERE source=?", (source,))
                self.scan(c, now, gid if binding else None)
            else:
                if result != "duplicate":
                    self.scan(c, now, gid)
                return {"receipt": result}
        raise HTTPException(422, "采集异常，已隔离待核")

    def record(self, c, now, obj, binding):
        gid = obj.group_id
        if isinstance(obj, Mark):
            mark = c.execute("SELECT * FROM marks WHERE gid=?", (gid,)).fetchone()
            if obj.through_ts > now or (mark and (obj.cursor < mark["cursor"] or
                    obj.through_ts < mark["through_ts"] or
                    (obj.cursor == mark["cursor"] and obj.digest != mark["digest"]))):
                raise ValueError
            if mark and now - mark["through_ts"] > 20:
                self.scan(c, now, gid)
                self.expire_approvals(c, now)
            c.execute("INSERT OR REPLACE INTO marks VALUES (?,?,?,?)",
                      (gid, obj.cursor, obj.through_ts, obj.digest))
            if not mark or mark["cursor"] != obj.cursor:
                c.execute("UPDATE roster SET verified=0 WHERE gid=?", (gid,))
            return "marked"
        encoded = canonical(obj.model_dump(exclude_unset=True))
        old = c.execute("SELECT payload FROM events WHERE source_account=? AND group_id=? AND message_id=?",
                        (obj.source_account, gid, obj.message_id)).fetchone()
        if old:
            if old[0] != encoded:
                raise ValueError
            return "duplicate"
        valid = obj.sender_id == binding["student"] if obj.sender_role == "student" else c.execute(
            """SELECT 1 FROM bindings WHERE gid=? AND job=? AND staff=? AND since<=?
               AND (until IS NULL OR until>?)""", (gid, obj.job, obj.sender_id, obj.event_ts, obj.event_ts)).fetchone()
        if (not valid or not binding["bound"] <= obj.event_ts <= now or
                (obj.event == "question" and obj.sender_role != "student") or
                (obj.event in ("teacher_reply", "teacher_nonanswer")
                 and obj.sender_role != "teacher")):
            raise ValueError
        c.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)",
                  (obj.source_account, gid, obj.message_id, obj.cursor, obj.event_ts, now, encoded, obj.event,obj.job))
        c.execute("UPDATE roster SET count=count+1,verified=0 WHERE gid=?", (gid,))
        if obj.event == "question":
            seconds = c.execute("SELECT seconds FROM rules WHERE id=?",
                                ("r1" if obj.job == "tutor" else "r2",)).fetchone()[0]
            self.add(c, gid, "first", "私人群提问首响", obj.event_ts + seconds, obj.message_id, obj.job)
        if obj.sender_role == "student" and (check_compliance_redlines(obj.text) or
                any(word in obj.text for word in ("投诉", "退费", "退款"))):
            if obj.event=="question":
                c.execute("UPDATE tasks SET manual=1 WHERE gid=? AND opening=?", (gid,obj.message_id))
            self.add(c, gid, "human", "敏感咨询 · 人工复核", now)
            c.execute("UPDATE tasks SET status='review' WHERE gid=? AND kind='human' AND status='pending'", (gid,))
        return "accepted"

    def tick(self):
        with self.transaction() as (c, now):
            c.execute("UPDATE runtime SET scanned=?", (now,))
            self.scan(c, now)

    @staticmethod
    def project(c, group):
        # Only a contiguous, independently hashed prefix can establish same-second order.
        gid = group["gid"]
        # Positive unique cursors and count == max imply a contiguous sequence.
        high, latest, payloads = c.execute("""SELECT max(cursor),max(event_ts),group_concat(payload,',')
            FROM (SELECT cursor,event_ts,payload FROM events WHERE group_id=? ORDER BY cursor)""",
            (gid,)).fetchone()
        if (high or 0)!=group["count"] or (latest or 0)>group["through_ts"]:
            return False
        raw = "[" + (payloads or "") + "]"
        if hashlib.sha256(raw.encode()).hexdigest() != group["digest"]:
            return False
        opened, closed, merged = {}, {}, set()
        for key, job, kind, at in c.execute("""SELECT message_id,job,kind,event_ts FROM events
                WHERE group_id=? AND kind IN ('question','teacher_reply')
                ORDER BY event_ts,cursor""",(gid,)):
            if kind == "question":
                if job in opened:
                    merged.add(key)
                else:
                    opened[job] = key
            elif kind == "teacher_reply" and job in opened:
                closed[opened.pop(job)] = (key, at)
        for t in c.execute("SELECT * FROM tasks WHERE gid=? AND kind='first'", (gid,)).fetchall():
            key = t["opening"]
            proof, at = closed.get(key, ("", None))
            if not proof and key not in merged and t["status"] in ("pending", "review", "overdue"):
                continue  # An unchanged open round belongs to the SLA scan.
            status = "done" if proof else "merged" if key in merged else "pending"
            if (status, proof) != (t["status"], t["evidence"]):
                c.execute("""UPDATE tasks SET status=?,evidence=?,replied=?,version=version+1,
                             late=CASE WHEN ? IS NULL THEN late ELSE ?>due END WHERE id=?""",
                          (status, proof, at, at, at, t["id"]))
        c.execute("UPDATE roster SET verified=1 WHERE gid=?", (gid,))
        return True

    def scan(self, c, now, gid=None):
        rules = {r["id"]: r["enabled"] for r in c.execute("SELECT * FROM rules")}
        if gid is None:
            c.execute("""UPDATE tasks SET status='overdue',version=version+1
                         WHERE kind NOT IN ('first','setup','human') AND status='pending' AND due<=?
                         AND gid IN (SELECT gid FROM roster WHERE archived=0)""", (now,))
            c.execute("""UPDATE tasks SET status=CASE WHEN ? AND due<=? THEN 'overdue' ELSE 'pending' END,
                         version=version+1 WHERE kind='setup' AND status IN ('pending','overdue')
                         AND (status='overdue') != (? AND due<=?)""", (rules["r3"], now, rules["r3"], now))
        where = "r.gid=?" if gid else """r.gid IN (SELECT gid FROM tasks WHERE kind='first'
                                        AND status IN ('review','pending','overdue'))"""
        groups = c.execute("""SELECT r.*,s.beat,s.paused AS stopped,m.cursor,m.digest,m.through_ts
                              FROM roster r JOIN sources s USING(source) LEFT JOIN marks m USING(gid)
                              WHERE NOT archived AND """ + where, (gid,) if gid else ()).fetchall()
        for g in groups:
            online = not (g["paused"] or g["stopped"]) and 0 <= now - g["beat"] <= 20
            fresh = (online and g["through_ts"] is not None and 0 <= now - g["through_ts"] <= 20)
            complete = fresh and g["cursor"] == g["count"] and (g["verified"] or self.project(c, g))
            for t in c.execute("""SELECT * FROM tasks WHERE gid=? AND kind='first'
                                  AND status IN ('pending','overdue','review')""", (g["gid"],)).fetchall():
                enabled = rules["r1" if t["job"] == "tutor" else "r2"]
                if t["manual"] or not complete or (now >= t["due"] and g["through_ts"] < t["due"]):
                    status = "review"
                else:
                    status = "overdue" if enabled and now >= t["due"] else "pending"
                if status != t["status"]:
                    transient = (fresh and enabled and not t["manual"] and t["late"]
                                 and {status, t["status"]} == {"review", "overdue"})
                    c.execute("UPDATE tasks SET status=?,late=max(late,?),version=version+? WHERE id=?",
                              (status, int(status == "overdue"), int(not transient), t["id"]))

    @staticmethod
    def batch(owner, rows):
        rows = rows[:100]
        content = "\n".join(f"{KINDS[t['kind']]} · #{t['id']}" for t in rows)
        version = digest([owner, content, [(t["id"], t["version"], t["binding"], t["title"],
                                            t["due"], t["job"]) for t in rows]])
        return dict(owner=owner, content=content, version=version, ids=[t["id"] for t in rows])

    @staticmethod
    def candidates(c, held=None):
        # Only members of an existing approval may be held across a reconciliation gap.
        groups = {}
        for t in c.execute("""SELECT t.*,b.staff AS owner,r.version AS binding,
                              r.paused,s.paused AS stopped,s.beat,m.through_ts,q.enabled
                              FROM tasks t JOIN roster r USING(gid)
                              JOIN bindings b ON b.gid=t.gid AND t.job=b.job AND b.until IS NULL
                              JOIN sources s USING(source) LEFT JOIN marks m USING(gid)
                              JOIN rules q ON q.id=CASE WHEN t.job='tutor' THEN 'r1' ELSE 'r2' END
                              WHERE (status='overdue' OR (status='review' AND t.kind='first'
                                  AND t.id IN (SELECT value FROM json_each(?))))
                              AND NOT delivered AND NOT archived ORDER BY t.id""", (canonical(list(held or ())),)):
            if t["status"] == "review" and held[t["id"]] != t["owner"]:
                continue
            groups.setdefault(t["owner"], []).append(t)
        return groups

    @classmethod
    def expire_approvals(cls, c, now):
        # Revoke on the first material change, even if a later write restores the same batch.
        approvals = c.execute("SELECT * FROM approvals").fetchall()
        if not approvals:
            return
        held = {}
        for a in approvals:
            # Older previews stored plain text and have no provable membership.
            if a["content"].startswith("{"):
                held.update(dict.fromkeys(json.loads(a["content"])["ids"], a["owner"]))
        groups = cls.candidates(c, held)
        for a in approvals:
            owner = a["owner"]
            rows = groups.get(owner, [])[:100]
            healthy = all(t["kind"] != "first" or (
                t["enabled"] and not (t["manual"] or t["paused"] or t["stopped"])
                and 0 <= now - t["beat"] <= 20 and t["through_ts"] is not None
                and 0 <= now - t["through_ts"] <= 20) for t in rows)
            batch = cls.batch(owner, rows)
            if not rows or not healthy or batch["version"] != a["version"] or canonical(batch) != a["content"]:
                c.execute("DELETE FROM approvals WHERE owner=?", (owner,))

    @classmethod
    def batches(cls, c, limit=25):
        result = []
        for owner, rows in cls.candidates(c).items():
            if len(result) >= limit:
                break
            batch = cls.batch(owner, rows)
            approved = c.execute("SELECT version,ticket FROM approvals WHERE owner=?", (owner,)).fetchone()
            if approved and approved["version"] != batch["version"]:
                continue  # Never approve or deliver just the remaining subset during a hold.
            result.append(dict(batch, ticket=approved["ticket"] if approved else None))
        return result

    def notify(self, request, deliver):
        if check_compliance_redlines(request.content):
            raise HTTPException(422, "含违规承诺")
        # Persist expiry independently of a rejected approval or delivery.
        self.tick()
        with self.transaction() as (c, now):
            self.scan(c, now)
            batch = next((b for b in self.batches(c) if b["owner"] == request.owner), None)
            if not batch or batch["version"] != request.version or batch["content"] != request.content:
                raise HTTPException(409, "预览已变化，请重新审核")
            if not deliver:
                batch.pop("ticket")
                c.execute("INSERT OR REPLACE INTO approvals VALUES (?,?,?,?)",
                          (request.owner, request.version, canonical(batch), secrets.token_hex(16)))
                return {"receipt": "approved"}
            if not request.ticket or request.ticket != batch["ticket"]:
                raise HTTPException(409, "审批无效")
            # The local inbox is the ONLY receiver. Delivery and consumption are atomic.
            c.execute("INSERT INTO local_inbox VALUES (?,?,?,?)", (request.version, request.owner,
                                                                  batch["content"], now))
            c.executemany("UPDATE tasks SET delivered=1,version=version+1 WHERE id=?",
                          [(i,) for i in batch["ids"]])
            c.execute("DELETE FROM approvals WHERE owner=?", (request.owner,))
            return {"receipt": "local-only"}
