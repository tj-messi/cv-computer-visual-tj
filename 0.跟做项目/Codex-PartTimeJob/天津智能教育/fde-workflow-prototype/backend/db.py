"""Normalized 9-table SQLite persistence layer for PhysFlow FDE v4."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PHYSFLOW_DATA_DIR") or os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "physflow.db")
SEED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_data.json")


def _resolve_sop_dir() -> str:
    candidates = [
        os.path.join(os.path.dirname(BASE_DIR), "sop-kb"),
        os.path.dirname(os.path.dirname(BASE_DIR)),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "01-business-workflows")):
            return c
    return candidates[0]


SOP_KB_DIR = _resolve_sop_dir()

V4_TABLES = [
    "students_active",
    "students_outcomes",
    "teachers",
    "schools",
    "alert_rules",
    "hitl_drafts",
    "alert_logs",
    "cli_logs",
    "app_settings",
]

LEGACY_V3_TABLES = [
    "students",
    "wechat_groups",
    "wechat_messages",
    "alert_rules",
    "alert_logs",
    "hitl_drafts",
    "cli_logs",
]


def get_conn() -> sqlite3.Connection:
    folder = Path(DATA_DIR).resolve()
    if (os.getenv("PHYSFLOW_MODE") != "legacy-test" or
            folder.parent != Path(tempfile.gettempdir()).resolve() or
            not folder.name.startswith("physflow_smoke_v4_")):
        raise RuntimeError("Legacy writes require a disposable v4 test directory")
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _load_seed_json() -> Dict[str, Any]:
    with open(SEED_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _create_schema(cur: sqlite3.Cursor) -> None:
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS students_active (
            id TEXT PRIMARY KEY,
            student_no TEXT NOT NULL,
            name TEXT NOT NULL,
            stage INTEGER NOT NULL DEFAULT 1,
            pay_status TEXT DEFAULT '',
            qa_status TEXT DEFAULT '未建群',
            qa_pending_minutes INTEGER DEFAULT 0,
            planner TEXT DEFAULT '待分配',
            tutor TEXT DEFAULT '待分配',
            target_school TEXT DEFAULT '',
            updated_at TEXT DEFAULT '',
            sort_order INTEGER DEFAULT 0,
            stage_timeline_json TEXT NOT NULL DEFAULT '{}',
            consult_json TEXT NOT NULL DEFAULT '{}',
            onboarding_json TEXT NOT NULL DEFAULT '{}',
            service_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS students_outcomes (
            id TEXT PRIMARY KEY,
            exam_year TEXT NOT NULL,
            student_no TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            school TEXT DEFAULT '',
            applied_school TEXT DEFAULT '',
            admitted_school TEXT DEFAULT '',
            admitted_tier TEXT DEFAULT '',
            total_score INTEGER,
            major_score INTEGER,
            major_detail TEXT DEFAULT '',
            outcome TEXT NOT NULL,
            planner_id TEXT DEFAULT '',
            tutor_id TEXT DEFAULT '',
            referrals_brought INTEGER DEFAULT 0,
            note TEXT DEFAULT '',
            sort_order INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS teachers (
            id TEXT PRIMARY KEY,
            emp_no TEXT NOT NULL,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            specialty TEXT DEFAULT '',
            education TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT '在岗',
            avg_response TEXT DEFAULT '',
            history_students INTEGER DEFAULT 0,
            join_date TEXT DEFAULT '',
            leave_date TEXT DEFAULT '',
            note TEXT DEFAULT '',
            sort_order INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS schools (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            college TEXT DEFAULT '',
            city TEXT DEFAULT '',
            tier TEXT DEFAULT '',
            major_code TEXT DEFAULT '',
            subjects TEXT DEFAULT '',
            score_line_26 INTEGER,
            score_history TEXT DEFAULT '',
            ratio TEXT DEFAULT '',
            quota INTEGER,
            difficulty TEXT DEFAULT '',
            first_choice_policy TEXT DEFAULT '',
            books TEXT DEFAULT '',
            retest_weight TEXT DEFAULT '',
            internal_note TEXT DEFAULT '',
            sort_order INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS alert_rules (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            desc TEXT DEFAULT '',
            value INTEGER NOT NULL DEFAULT 30,
            unit TEXT DEFAULT '分钟',
            enabled INTEGER NOT NULL DEFAULT 1,
            sort_order INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS hitl_drafts (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT '待审核',
            content TEXT NOT NULL DEFAULT '',
            sort_order INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS alert_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time_str TEXT NOT NULL,
            channel TEXT NOT NULL,
            target TEXT NOT NULL,
            summary TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cli_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            line TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )


    # Existing v4 installations predate attribution fields on outcomes.
    columns = {r[1] for r in cur.execute("PRAGMA table_info(students_outcomes)")}
    for field in ("channel", "referrer"):
        if field not in columns:
            cur.execute(f"ALTER TABLE students_outcomes ADD COLUMN {field} TEXT DEFAULT ''")


def _write_state_tx(cur: sqlite3.Cursor, payload: Dict[str, Any]) -> None:
    for tbl in V4_TABLES:
        if tbl == "app_settings":
            # Server-owned response counters must survive a browser state save.
            cur.execute("DELETE FROM app_settings WHERE key='piiMasked'")
        else:
            cur.execute(f"DELETE FROM {tbl}")

    cur.execute(
        "INSERT INTO app_settings (key, value) VALUES (?, ?)",
        ("piiMasked", "true" if payload.get("piiMasked") else "false"),
    )

    for idx, stu in enumerate(payload.get("students") or []):
        consult = stu.get("consult") or {}
        onboarding = stu.get("onboarding") or {}
        service = stu.get("service") or {}
        cur.execute(
            """INSERT INTO students_active (
                id, student_no, name, stage, pay_status, qa_status, qa_pending_minutes,
                planner, tutor, target_school, updated_at, sort_order,
                stage_timeline_json, consult_json, onboarding_json, service_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                stu["id"],
                stu.get("studentNo") or "",
                consult.get("name") or "",
                int(stu.get("stage") or 1),
                consult.get("payStatus") or "",
                service.get("qaStatus") or "未建群",
                int(service.get("qaPendingMinutes") or 0),
                service.get("planner") or "待分配",
                service.get("tutor") or "待分配",
                onboarding.get("targetSchool") or "",
                stu.get("updatedAt") or "",
                idx,
                json.dumps(stu.get("stageTimeline") or {}, ensure_ascii=False),
                json.dumps(consult, ensure_ascii=False),
                json.dumps(onboarding, ensure_ascii=False),
                json.dumps(service, ensure_ascii=False),
            ),
        )

    for idx, hs in enumerate(payload.get("historyStudents") or []):
        cur.execute(
            """INSERT INTO students_outcomes (
                id, exam_year, student_no, name, school, applied_school, admitted_school,
                admitted_tier, total_score, major_score, major_detail, outcome,
                planner_id, tutor_id, referrals_brought, note, sort_order, channel, referrer
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                hs["id"],
                str(hs.get("examYear") or ""),
                hs.get("studentNo") or hs["id"],
                hs.get("name") or "",
                hs.get("school") or "",
                hs.get("appliedSchool") or "",
                hs.get("admittedSchool") or "",
                hs.get("admittedTier") or "",
                hs.get("totalScore"),
                hs.get("majorScore"),
                hs.get("majorDetail") or "",
                hs.get("outcome") or "未知",
                hs.get("plannerId") or "",
                hs.get("tutorId") or "",
                int(hs.get("referralsBrought") or 0),
                hs.get("note") or "",
                idx,
                hs.get("channel") or "",
                hs.get("referrer") or "",
            ),
        )

    for idx, t in enumerate(payload.get("teachers") or []):
        cur.execute(
            """INSERT INTO teachers (
                id, emp_no, name, role, specialty, education, status,
                avg_response, history_students, join_date, leave_date, note, sort_order
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                t["id"],
                t.get("empNo") or "",
                t.get("name") or "",
                t.get("role") or "答疑老师",
                t.get("specialty") or "",
                t.get("education") or "",
                t.get("status") or "在岗",
                t.get("avgResponse") or "",
                int(t.get("historyStudents") or 0),
                t.get("joinDate") or "",
                t.get("leaveDate") or "",
                t.get("note") or "",
                idx,
            ),
        )

    for idx, sc in enumerate(payload.get("schools") or []):
        cur.execute(
            """INSERT INTO schools (
                id, name, college, city, tier, major_code, subjects,
                score_line_26, score_history, ratio, quota, difficulty,
                first_choice_policy, books, retest_weight, internal_note, sort_order
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                sc["id"],
                sc.get("name") or "",
                sc.get("college") or "",
                sc.get("city") or "",
                sc.get("tier") or "",
                sc.get("majorCode") or "",
                sc.get("subjects") or "",
                sc.get("scoreLine26"),
                sc.get("scoreHistory") or "",
                sc.get("ratio") or "",
                sc.get("quota"),
                sc.get("difficulty") or "",
                sc.get("firstChoicePolicy") or "",
                sc.get("books") or "",
                sc.get("retestWeight") or "",
                sc.get("internalNote") or "",
                idx,
            ),
        )

    for idx, r in enumerate(payload.get("rules") or []):
        cur.execute(
            "INSERT INTO alert_rules (id, name, desc, value, unit, enabled, sort_order) VALUES (?,?,?,?,?,?,?)",
            (
                r["id"],
                r.get("name") or "",
                r.get("desc") or "",
                int(r.get("value") or 0),
                r.get("unit") or "分钟",
                1 if r.get("enabled", True) else 0,
                idx,
            ),
        )

    for idx, d in enumerate(payload.get("hitlDrafts") or []):
        cur.execute(
            "INSERT INTO hitl_drafts (id, student_id, title, created_at, status, content, sort_order) VALUES (?,?,?,?,?,?,?)",
            (
                d["id"],
                d.get("studentId") or "",
                d.get("title") or "",
                d.get("createdAt") or "",
                d.get("status") or "待审核",
                d.get("content") or "",
                idx,
            ),
        )

    # The API exposes newest first; insert oldest first to preserve order across PUT.
    for log in reversed(payload.get("alertLogs") or []):
        cur.execute(
            "INSERT INTO alert_logs (time_str, channel, target, summary) VALUES (?,?,?,?)",
            (
                log.get("time") or "",
                log.get("channel") or "",
                log.get("target") or "",
                log.get("summary") or "",
            ),
        )

    for line in reversed(payload.get("cliLogs") or []):
        cur.execute("INSERT INTO cli_logs (line) VALUES (?)", (str(line),))


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()

    existing = {
        r[0]
        for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if not existing:
        _create_schema(cur)
        _write_state_tx(cur, _load_seed_json())
        conn.commit()
    elif set(V4_TABLES) <= existing:
        _create_schema(cur)
        conn.commit()
    else:
        conn.close()
        raise RuntimeError("Unknown v4 schema")
    conn.close()


def reset_database() -> None:
    conn = get_conn()
    cur = conn.cursor()
    for tbl in set(LEGACY_V3_TABLES + V4_TABLES):
        cur.execute(f"DROP TABLE IF EXISTS {tbl}")
    conn.commit()
    _create_schema(cur)
    _write_state_tx(cur, _load_seed_json())
    conn.commit()
    conn.close()


def replace_full_state(payload: Dict[str, Any]) -> Dict[str, Any]:
    conn = get_conn()
    try:
        with conn:
            _write_state_tx(conn.cursor(), payload)
    finally:
        conn.close()
    return fetch_full_state()


def fetch_full_state() -> Dict[str, Any]:
    conn = get_conn()
    cur = conn.cursor()

    pii_row = cur.execute("SELECT value FROM app_settings WHERE key='piiMasked'").fetchone()
    pii_masked = (pii_row["value"] == "true") if pii_row else False

    students: List[Dict[str, Any]] = []
    for row in cur.execute("SELECT * FROM students_active ORDER BY sort_order ASC, id ASC").fetchall():
        students.append(
            {
                "id": row["id"],
                "studentNo": row["student_no"],
                "stage": row["stage"],
                "updatedAt": row["updated_at"],
                "stageTimeline": json.loads(row["stage_timeline_json"]),
                "consult": json.loads(row["consult_json"]),
                "onboarding": json.loads(row["onboarding_json"]),
                "service": json.loads(row["service_json"]),
            }
        )

    history_students: List[Dict[str, Any]] = []
    for row in cur.execute("SELECT * FROM students_outcomes ORDER BY sort_order ASC, id ASC").fetchall():
        history_students.append(
            {
                "id": row["id"],
                "examYear": row["exam_year"],
                "channel": row["channel"],
                "referrer": row["referrer"],
                "studentNo": row["student_no"],
                "name": row["name"],
                "school": row["school"],
                "appliedSchool": row["applied_school"],
                "admittedSchool": row["admitted_school"],
                "admittedTier": row["admitted_tier"],
                "totalScore": row["total_score"],
                "majorScore": row["major_score"],
                "majorDetail": row["major_detail"],
                "outcome": row["outcome"],
                "plannerId": row["planner_id"],
                "tutorId": row["tutor_id"],
                "referralsBrought": row["referrals_brought"],
                "note": row["note"],
            }
        )

    weekly = {
        r[0]: r[1] for r in cur.execute("""
            SELECT json_extract(value, '$.teacher') AS teacher_id,
                   round(avg(json_extract(value, '$.minutes')), 1)
            FROM app_settings
            WHERE key LIKE 'reply:%' AND substr(key, 7, 10) >= date('now', 'localtime', '-6 days')
            GROUP BY teacher_id
        """)
    }
    teachers: List[Dict[str, Any]] = []
    for row in cur.execute("SELECT * FROM teachers ORDER BY sort_order ASC, id ASC").fetchall():
        teachers.append(
            {
                "id": row["id"],
                "empNo": row["emp_no"],
                "name": row["name"],
                "role": row["role"],
                "specialty": row["specialty"],
                "education": row["education"],
                "status": row["status"],
                "avgResponse": row["avg_response"],
                "weeklyResponse": weekly.get(row["id"]),
                "historyStudents": row["history_students"],
                "joinDate": row["join_date"],
                "leaveDate": row["leave_date"],
                "note": row["note"],
            }
        )

    schools: List[Dict[str, Any]] = []
    for row in cur.execute("SELECT * FROM schools ORDER BY sort_order ASC, id ASC").fetchall():
        schools.append(
            {
                "id": row["id"],
                "name": row["name"],
                "college": row["college"],
                "city": row["city"],
                "tier": row["tier"],
                "majorCode": row["major_code"],
                "subjects": row["subjects"],
                "scoreLine26": row["score_line_26"],
                "scoreHistory": row["score_history"],
                "ratio": row["ratio"],
                "quota": row["quota"],
                "difficulty": row["difficulty"],
                "firstChoicePolicy": row["first_choice_policy"],
                "books": row["books"],
                "retestWeight": row["retest_weight"],
                "internalNote": row["internal_note"],
            }
        )

    rules: List[Dict[str, Any]] = []
    for row in cur.execute("SELECT * FROM alert_rules ORDER BY sort_order ASC, id ASC").fetchall():
        rules.append(
            {
                "id": row["id"],
                "name": row["name"],
                "desc": row["desc"],
                "value": row["value"],
                "unit": row["unit"],
                "enabled": bool(row["enabled"]),
            }
        )

    hitl_drafts: List[Dict[str, Any]] = []
    for row in cur.execute("SELECT * FROM hitl_drafts ORDER BY sort_order ASC, id ASC").fetchall():
        hitl_drafts.append(
            {
                "id": row["id"],
                "studentId": row["student_id"],
                "title": row["title"],
                "createdAt": row["created_at"],
                "status": row["status"],
                "content": row["content"],
            }
        )

    alert_logs: List[Dict[str, Any]] = []
    for row in cur.execute("SELECT * FROM alert_logs ORDER BY id DESC").fetchall():
        alert_logs.append(
            {
                "time": row["time_str"],
                "channel": row["channel"],
                "target": row["target"],
                "summary": row["summary"],
            }
        )

    cli_logs = [
        row["line"]
        for row in cur.execute("SELECT line FROM cli_logs ORDER BY id DESC").fetchall()
    ]

    conn.close()
    return {
        "piiMasked": pii_masked,
        "schools": schools,
        "teachers": teachers,
        "historyStudents": history_students,
        "rules": rules,
        "hitlDrafts": hitl_drafts,
        "alertLogs": alert_logs,
        "cliLogs": cli_logs,
        "students": students,
    }
