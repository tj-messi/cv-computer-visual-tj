"""FastAPI application for PhysFlow FDE v4 (Prussian-Blue UI + 9-table SQLite persistence)."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from . import db
from .compliance import check_compliance_redlines, mask_pii, summarize_chat_messages

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="PhysFlow FDE Backend", version="4.0.0")


def _now_hm() -> str:
    return datetime.now().strftime("%H:%M")


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _append_log(cur, time_str: str, channel: str, target: str, summary: str) -> None:
    cur.execute(
        "INSERT INTO alert_logs (time_str, channel, target, summary) VALUES (?,?,?,?)",
        (time_str, channel, target, summary),
    )


def _append_cli(cur, line: str) -> None:
    cur.execute("INSERT INTO cli_logs (line) VALUES (?)", (line,))


@app.on_event("startup")
def on_startup() -> None:
    db.init_db()


class StudentCreateIn(BaseModel):
    name: str
    school: str = ""
    targetSchool: str = ""
    packageName: str = "27物理学VIP全程班"
    amount: int = 16800
    payStatus: str = "已全款缴费"
    payDate: Optional[str] = None
    referrer: str = "自来水无推荐"
    channel: str = "小红书引流"
    note: str = ""
    stage: int = 1


class ArchiveIn(BaseModel):
    examYear: str = "2026"
    outcome: str = "一志愿上岸"
    admittedSchool: str = ""
    admittedTier: str = "985 / 双一流"
    totalScore: Optional[int] = None
    majorScore: Optional[int] = None
    majorDetail: str = ""
    referralsBrought: int = 0
    note: str = ""


class OffboardIn(BaseModel):
    handoverToTeacherId: Optional[str] = None
    leaveDate: Optional[str] = None


class WecomRemindIn(BaseModel):
    studentId: str
    targetTeacher: str
    note: str = ""


class WechatWebhookIn(BaseModel):
    studentId: str
    event: str = "question"  # question | teacher_reply
    sender: Optional[str] = None
    text: str = "老师，请问刚做真题时变分法试探波函数求导化简卡住了，能看下这一步边界条件怎么处理吗？"
    waitMinutes: int = 18


def teacher_name(label: str) -> str:
    # Legacy service labels include subject annotations such as 陈致远（量子答疑）.
    return (label or "").removeprefix("待交接（原：").rstrip("）").split("（", 1)[0].strip()


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    return db.fetch_full_state()


@app.put("/api/state")
def put_state(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    if not isinstance(payload, dict) or "students" not in payload:
        raise HTTPException(status_code=400, detail="Invalid state payload: missing 'students'")
    if not all(isinstance(payload.get(k), list) for k in
               ("students", "historyStudents", "teachers", "schools", "rules", "hitlDrafts", "alertLogs", "cliLogs")):
        raise HTTPException(400, "状态不完整，未保存")
    for rows, key in ((payload["students"], "studentNo"), (payload["historyStudents"], "studentNo"),
                      (payload["teachers"], "empNo")):
        codes = [str(row.get(key) or "").strip().upper() for row in rows]
        if "" in codes or len(codes) != len(set(codes)):
            raise HTTPException(409, "学号或工号为空或重复")
    assigned = {teacher_name(s["service"].get(role)) for s in payload["students"] for role in ("planner", "tutor")}
    if any(t["status"] == "离职" and t["name"] in assigned for t in payload["teachers"]):
        raise HTTPException(409, "在读学员尚未交接")
    current = db.fetch_full_state()
    for group, other in (("students", "historyStudents"), ("historyStudents", "students")):
        previous = {s["id"]: s["studentNo"] for s in current[group]}
        reserved = {s["studentNo"].strip().upper() for s in payload[other]}
        if any(s["studentNo"].strip().upper() in reserved and previous.get(s["id"]) != s["studentNo"]
               for s in payload[group]):
            raise HTTPException(409, "学号与在读或历年记录重复")
    working = {t["id"] for t in current["teachers"] if t["status"] == "在岗"}
    if any(t["id"] in working and t["status"] == "离职" for t in payload["teachers"]):
        raise HTTPException(409, "请通过离职接口办理交接")
    approved = {d["id"]: d for d in current["hitlDrafts"] if d["status"] == "approved"}
    if any(d["status"] == "approved" and approved.get(d["id"]) != d for d in payload["hitlDrafts"]):
        raise HTTPException(409, "请通过人工复核接口核准草稿")
    try:
        return db.replace_full_state(payload)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "重复记录，未保存") from exc


@app.post("/api/students")
def create_student(payload: StudentCreateIn) -> Dict[str, Any]:
    conn = db.get_conn()
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    cnt = cur.execute("SELECT COUNT(*) FROM students_active").fetchone()[0]
    stu_id = f"stu-{301 + cnt}"
    while cur.execute("SELECT 1 FROM students_active WHERE id=?", (stu_id,)).fetchone():
        cnt += 1
        stu_id = f"stu-{301 + cnt}"

    numbers = {r[0] for r in cur.execute("SELECT student_no FROM students_active UNION SELECT student_no FROM students_outcomes")}
    seq = max((int(n[4:]) for n in numbers if n.startswith("PF27") and n[4:].isdigit()), default=0) + 1
    stu_no = f"PF27{seq:03d}"
    today = _today()
    pay_date = payload.payDate if payload.payDate is not None else (today if "已" in payload.payStatus else "待付款")
    target = payload.targetSchool or f"意向：{payload.school or '待定院校'}"
    stage = max(1, min(3, int(payload.stage)))

    stage_timeline = {
        "1": {"entered": today, "days": 1},
        "2": {"entered": today, "days": 1} if stage >= 2 else None,
        "3": {"entered": today, "days": 1} if stage >= 3 else None,
    }
    consult = {
        "name": payload.name,
        "school": payload.school or "本科院校待补充",
        "packageName": payload.packageName,
        "amount": payload.amount,
        "payStatus": payload.payStatus,
        "payDate": pay_date,
        "referrer": payload.referrer,
        "channel": payload.channel,
        "note": payload.note,
    }
    onboarding = {
        "groupCreated": stage >= 2,
        "groupName": f"{payload.name}-{target.replace('意向：', '')[:8]}27考研VIP群" if stage >= 2 else "待缴费后自动拉群",
        "schoolSelectStatus": "已完成定校" if stage >= 3 else ("定校沟通中" if stage == 2 else "未开始"),
        "targetSchool": target,
        "schoolSelectNote": "",
        "courseStatus": "已开通" if stage >= 2 else "未开通",
        "courseDetail": payload.packageName if stage >= 2 else "待开通",
        "expressStatus": "已签收" if stage >= 3 else ("待寄出" if stage == 2 else "未寄出"),
        "expressTracking": "",
        "expressItems": "物理考研真题汇编 + 专属讲义",
    }
    service = {
        "planner": "待分配",
        "planStatus": "未开始",
        "planStage": "未开始",
        "planLogs": [],
        "tutor": "待分配",
        "qaStatus": "已闭环" if stage >= 3 else "未建群",
        "qaPendingMinutes": 0,
        "qaLogs": [],
        "chatMessages": [],
    }

    max_order = cur.execute("SELECT COALESCE(MAX(sort_order), -1) FROM students_active").fetchone()[0]
    cur.execute(
        """INSERT INTO students_active (
            id, student_no, name, stage, pay_status, qa_status, qa_pending_minutes,
            planner, tutor, target_school, updated_at, sort_order,
            stage_timeline_json, consult_json, onboarding_json, service_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            stu_id,
            stu_no,
            payload.name,
            stage,
            payload.payStatus,
            service["qaStatus"],
            0,
            "待分配",
            "待分配",
            target,
            "刚刚",
            max_order + 1,
            json.dumps(stage_timeline, ensure_ascii=False),
            json.dumps(consult, ensure_ascii=False),
            json.dumps(onboarding, ensure_ascii=False),
            json.dumps(service, ensure_ascii=False),
        ),
    )
    _append_cli(cur, f"[{_now_hm()}] POST /api/students 201 Created · studentNo={stu_no} · name={mask_pii(payload.name, [payload.name])}")
    conn.commit()
    conn.close()
    return {"studentId": stu_id, "studentNo": stu_no, "state": db.fetch_full_state()}


@app.post("/api/students/{student_id}/archive")
def archive_student(student_id: str, payload: ArchiveIn) -> Dict[str, Any]:
    conn = db.get_conn()
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    row = cur.execute("SELECT * FROM students_active WHERE id=?", (student_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Active student not found")

    if cur.execute("SELECT 1 FROM students_outcomes WHERE student_no=?", (row["student_no"],)).fetchone():
        conn.close()
        raise HTTPException(status_code=409, detail=f"学号 {row['student_no']} 已存在于成绩与结果库，禁止重复归档")

    consult = json.loads(row["consult_json"])
    onboarding = json.loads(row["onboarding_json"])
    service = json.loads(row["service_json"])

    planner_row = cur.execute("SELECT id FROM teachers WHERE name=?", (teacher_name(service.get("planner")),)).fetchone()
    tutor_row = cur.execute("SELECT id FROM teachers WHERE name=?", (teacher_name(service.get("tutor")),)).fetchone()

    cnt = cur.execute("SELECT COUNT(*) FROM students_outcomes").fetchone()[0]
    hist_id = f"his-{200 + cnt}"
    while cur.execute("SELECT 1 FROM students_outcomes WHERE id=?", (hist_id,)).fetchone():
        cnt += 1
        hist_id = f"his-{200 + cnt}"

    admitted = payload.admittedSchool or (row["target_school"] if "上岸" in payload.outcome else "")
    max_order = cur.execute("SELECT COALESCE(MAX(sort_order), -1) FROM students_outcomes").fetchone()[0]
    cur.execute(
        """INSERT INTO students_outcomes (
            id, exam_year, student_no, name, school, applied_school, admitted_school,
            admitted_tier, total_score, major_score, major_detail, outcome,
            planner_id, tutor_id, referrals_brought, note, sort_order, channel, referrer
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            hist_id,
            payload.examYear,
            row["student_no"],
            row["name"],
            consult.get("school") or "",
            onboarding.get("targetSchool") or row["target_school"],
            admitted,
            payload.admittedTier,
            payload.totalScore,
            payload.majorScore,
            payload.majorDetail,
            "一志愿上岸" if payload.outcome == "一战上岸" else payload.outcome,
            planner_row["id"] if planner_row else "",
            tutor_row["id"] if tutor_row else "",
            payload.referralsBrought,
            payload.note or f"从在读看板归档（原阶段 {row['stage']}）",
            max_order + 1,
            consult.get("channel", ""),
            consult.get("referrer", ""),
        ),
    )
    cur.execute("DELETE FROM students_active WHERE id=?", (student_id,))
    _append_cli(cur, f"[{_now_hm()}] POST /api/students/{student_id}/archive 200 OK · outcomeId={hist_id} · {payload.outcome}")
    conn.commit()
    conn.close()
    return {"historyId": hist_id, "state": db.fetch_full_state()}


@app.post("/api/teachers/{teacher_id}/offboard")
def offboard_teacher(teacher_id: str, payload: OffboardIn) -> Dict[str, Any]:
    conn = db.get_conn()
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    t_row = cur.execute("SELECT * FROM teachers WHERE id=?", (teacher_id,)).fetchone()
    if not t_row:
        conn.close()
        raise HTTPException(status_code=404, detail="Teacher not found")

    t_name = t_row["name"]
    active_rows = cur.execute("SELECT * FROM students_active ORDER BY sort_order ASC").fetchall()
    affected = []
    for s in active_rows:
        svc = json.loads(s["service_json"])
        if any(teacher_name(svc.get(role)) == t_name for role in ("planner", "tutor")):
            affected.append({"id": s["id"], "studentNo": s["student_no"], "name": s["name"]})

    if affected and not payload.handoverToTeacherId:
        conn.close()
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"教师「{t_name}」仍有 {len(affected)} 名在读学员未交接，请先选择接替教师",
                "affectedStudents": affected,
            },
        )

    replacement_name = f"待交接（原：{t_name}）"
    if payload.handoverToTeacherId:
        rep_row = cur.execute("SELECT * FROM teachers WHERE id=?", (payload.handoverToTeacherId,)).fetchone()
        if not rep_row or rep_row["status"] != "在岗" or rep_row["id"] == teacher_id:
            conn.close()
            raise HTTPException(status_code=400, detail="接替教师不存在或非在岗状态")
        replacement_name = rep_row["name"]

    for s in active_rows:
        svc = json.loads(s["service_json"])
        changed = False
        if teacher_name(svc.get("planner")) == t_name:
            svc["planner"] = replacement_name
            changed = True
        if teacher_name(svc.get("tutor")) == t_name:
            svc["tutor"] = replacement_name
            changed = True
        if changed:
            cur.execute(
                "UPDATE students_active SET planner=?, tutor=?, service_json=?, updated_at=? WHERE id=?",
                (svc.get("planner") or "待分配", svc.get("tutor") or "待分配", json.dumps(svc, ensure_ascii=False), "刚刚", s["id"]),
            )

    leave_date = payload.leaveDate or _today()
    cur.execute(
        "UPDATE teachers SET status='离职', leave_date=? WHERE id=?",
        (leave_date, teacher_id),
    )
    _append_log(cur, _now_hm(), "教务人事联动", replacement_name, f"{t_name} 办理离职 · 已交接 {len(affected)} 名在读学员")
    _append_cli(cur, f"[{_now_hm()}] POST /api/teachers/{teacher_id}/offboard 200 OK · handover={replacement_name} · count={len(affected)}")
    conn.commit()
    conn.close()
    return {"handedOverCount": len(affected), "handoverTarget": replacement_name, "state": db.fetch_full_state()}


@app.post("/api/hitl/{draft_id}/approve")
def approve_draft(draft_id: str, content: str = Body(..., embed=True)) -> Dict[str, Any]:
    # Approval records a masked review only. Never append a teacher chat event.
    conn = db.get_conn()
    try:
        with conn:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            draft = cur.execute("SELECT * FROM hitl_drafts WHERE id=?", (draft_id,)).fetchone()
            if not draft or draft["status"] != "pending" or draft["content"] != content:
                raise HTTPException(409, "草稿已变化，请刷新后复核")
            if check_compliance_redlines(content):
                raise HTTPException(422, "草稿含违规承诺，不能通过")
            names = [r[0] for r in cur.execute("SELECT name FROM students_active UNION SELECT name FROM students_outcomes")]
            cur.execute("UPDATE hitl_drafts SET status='approved', content=? WHERE id=?",
                        (mask_pii(content, names), draft_id))
    finally:
        conn.close()
    return {"state": db.fetch_full_state()}


@app.post("/api/wecom/remind")
def send_wecom_remind(payload: WecomRemindIn) -> Dict[str, Any]:
    if check_compliance_redlines(payload.note) or check_compliance_redlines(payload.targetTeacher):
        raise HTTPException(422, "提醒含违规承诺，已阻止")
    conn = db.get_conn()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM students_active WHERE id=?", (payload.studentId,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Student not found")

    known_names = [r[0] for r in cur.execute("SELECT name FROM students_active UNION SELECT name FROM students_outcomes")]
    masked_note = mask_pii(payload.note.strip(), known_names)
    target = mask_pii(payload.targetTeacher.strip(), known_names)
    _append_log(
        cur,
        _now_hm(),
        "企业微信（模拟提醒）",
        target,
        f"{row['student_no']} · {masked_note or '提醒进群答疑'}",
    )
    _append_cli(
        cur,
        f"[{_now_hm()}] POST /api/wecom/remind 200 OK · target={target} · group={row['student_no']} · pii_masked=true",
    )
    conn.commit()
    conn.close()
    return {"maskedNote": masked_note, "complianceWarnings": [], "simulated": True, "state": db.fetch_full_state()}


@app.post("/api/wechat/webhook")
def wechat_webhook(payload: WechatWebhookIn) -> Dict[str, Any]:
    if payload.event not in ("teacher_reply", "question"):
        raise HTTPException(422, "不支持的群事件")
    conn = db.get_conn()
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    row = cur.execute("SELECT * FROM students_active WHERE id=?", (payload.studentId,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="No active group student found")

    consult = json.loads(row["consult_json"])
    onboarding = json.loads(row["onboarding_json"])
    service = json.loads(row["service_json"])
    msgs = service.get("chatMessages") or []
    now_hm = _now_hm()

    rule_row = cur.execute("SELECT value FROM alert_rules WHERE id='r1'").fetchone()
    threshold = int(rule_row["value"]) if rule_row else 30

    if payload.event == "teacher_reply":
        sender = payload.sender or service.get("tutor") or "答疑老师"
        teacher = cur.execute("SELECT id FROM teachers WHERE name=? AND status='在岗'", (teacher_name(sender),)).fetchone()
        pending = int(service.get("qaPendingMinutes") or 0)
        if teacher and pending > 0:
            # Only the first reply clears a pending question. Keep no chat text in metrics.
            cur.execute("DELETE FROM app_settings WHERE key LIKE 'reply:%' AND substr(key,7,10)<date('now','localtime','-6 days')")
            cur.execute("INSERT INTO app_settings(key,value) VALUES (?,?)", (
                "reply:" + datetime.now().isoformat(timespec="microseconds"),
                json.dumps({"teacher": teacher["id"], "minutes": pending}),
            ))
        msgs.append({"role": "teacher", "sender": sender, "time": now_hm, "text": payload.text})
        service["chatMessages"] = msgs
        service["qaStatus"] = "已闭环"
        service["qaPendingMinutes"] = 0
        qa_logs = service.get("qaLogs") or []
        qa_logs.insert(0, {"time": now_hm, "text": f"{sender} 已在群内回复闭环"})
        service["qaLogs"] = qa_logs
        _append_cli(cur, f"[{now_hm}] POST /api/wechat/webhook 200 OK · event=teacher_reply · {row['student_no']} · SLA_cleared=true")
    else:
        stu_name = payload.sender or consult.get("name") or "学员"
        wait_min = max(1, int(payload.waitMinutes))
        msgs.append({"role": "student", "sender": stu_name, "time": now_hm, "text": payload.text})
        service["chatMessages"] = msgs
        service["qaStatus"] = "超时待回复" if wait_min >= threshold else "待回复"
        service["qaPendingMinutes"] = wait_min
        qa_logs = service.get("qaLogs") or []
        qa_logs.insert(0, {"time": now_hm, "text": f"学生提问：{payload.text}"})
        service["qaLogs"] = qa_logs
        onboarding["groupCreated"] = True
        _append_cli(
            cur,
            f"[{now_hm}] POST /api/wechat/webhook 200 OK · event=question · {row['student_no']} · pending={wait_min}m · status={service['qaStatus']}",
        )

    cur.execute(
        """UPDATE students_active
           SET qa_status=?, qa_pending_minutes=?, onboarding_json=?, service_json=?, updated_at=?
           WHERE id=?""",
        (
            service["qaStatus"],
            int(service["qaPendingMinutes"]),
            json.dumps(onboarding, ensure_ascii=False),
            json.dumps(service, ensure_ascii=False),
            "刚刚",
            row["id"],
        ),
    )
    conn.commit()
    conn.close()
    return {"studentId": row["id"], "qaStatus": service["qaStatus"], "state": db.fetch_full_state()}


@app.post("/api/wechat/{student_id}/summary")
def refresh_wechat_summary(student_id: str) -> Dict[str, Any]:
    conn = db.get_conn()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM students_active WHERE id=?", (student_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Student not found")

    student_dict = {
        "id": row["id"],
        "studentNo": row["student_no"],
        "stage": row["stage"],
        "consult": json.loads(row["consult_json"]),
        "onboarding": json.loads(row["onboarding_json"]),
        "service": json.loads(row["service_json"]),
    }
    summary = summarize_chat_messages(student_dict)
    names = [r[0] for r in cur.execute("SELECT name FROM students_active UNION SELECT name FROM students_outcomes")]
    for key in ("questionHighlight", "riskSignal", "advice"):
        summary[key] = mask_pii(summary[key], names)
    _append_cli(cur, f"[{_now_hm()}] POST /api/wechat/{student_id}/summary 200 OK · msgs={summary['msgCount']} · pii_masked=true")
    conn.commit()
    conn.close()
    return {"studentId": student_id, "summary": summary}


@app.get("/api/sops")
def list_sops() -> Dict[str, Any]:
    items = []
    if os.path.isdir(db.SOP_KB_DIR):
        for root, _, files in os.walk(db.SOP_KB_DIR):
            for fn in sorted(files):
                if fn.endswith(".md"):
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, db.SOP_KB_DIR).replace("\\", "/")
                    with open(full, "r", encoding="utf-8") as fh:
                        first_line = fh.readline().strip().lstrip("# ").strip()
                    items.append({"path": rel, "title": first_line or fn})
    return {"count": len(items), "files": items}


@app.post("/api/reset")
def reset_all() -> Dict[str, Any]:
    db.reset_database()
    return {"state": db.fetch_full_state()}


@app.get("/")
@app.get("/index.html")
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"), media_type="text/html; charset=utf-8")


@app.get("/styles.css")
def serve_styles():
    return FileResponse(os.path.join(BASE_DIR, "styles.css"), media_type="text/css; charset=utf-8")


@app.get("/app.js")
def serve_app_js():
    return FileResponse(os.path.join(BASE_DIR, "app.js"), media_type="application/javascript; charset=utf-8")


@app.get("/favicon.ico")
def serve_favicon():
    return Response(status_code=204)
