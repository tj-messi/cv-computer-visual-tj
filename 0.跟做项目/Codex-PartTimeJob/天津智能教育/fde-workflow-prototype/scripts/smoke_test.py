"""Automated end-to-end API & compliance smoke test for PhysFlow FDE v4.
Uses an isolated temporary PHYSFLOW_DATA_DIR and an ephemeral local port so it
never touches or conflicts with an already-running production/demo server.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

TEMP_DATA_DIR = tempfile.mkdtemp(prefix="physflow_smoke_v4_")
os.environ["PHYSFLOW_DATA_DIR"] = TEMP_DATA_DIR
os.environ["PHYSFLOW_MODE"] = "legacy-test"

import uvicorn  # noqa: E402


def _req(base: str, path: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base}{path}", data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=5) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw) if path.startswith("/api") else raw


def expect_error(base, path, payload, status, method="POST"):
    try:
        _req(base, path, method, payload)
    except urllib.error.HTTPError as err:
        assert err.code == status, (path, err.code, err.read())
    else:
        raise AssertionError(f"Expected HTTP {status} for {path}")


def main() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config("backend.main:app", host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(30):
        try:
            _req(base, "/api/state")
            break
        except Exception:
            time.sleep(0.15)

    try:
        # 1. Static frontend assets
        st, html = _req(base, "/index.html")
        assert st == 200 and "PhysFlow" in html, "index.html failed"
        assert "fonts.googleapis.com" not in html, "external Google Fonts CDN must be removed"
        st_css, css_body = _req(base, "/styles.css")
        assert st_css == 200 and "#0f4c81" in css_body.lower(), "styles.css missing Prussian Blue token"
        st_js, js_body = _req(base, "/app.js")
        assert st_js == 200 and "bootstrapApp" in js_body, "app.js missing bootstrapApp"

        # 2. Initial v4 state & SOPs
        _, state = _req(base, "/api/state")
        assert len(state["students"]) == 8, f"expected 8 active students, got {len(state['students'])}"
        assert len(state["historyStudents"]) == 12, f"expected 12 history students, got {len(state['historyStudents'])}"
        assert len(state["teachers"]) == 8, f"expected 8 teachers, got {len(state['teachers'])}"
        assert len(state["schools"]) == 8, f"expected 8 schools, got {len(state['schools'])}"
        assert len(state["rules"]) == 3, f"expected 3 alert rules, got {len(state['rules'])}"
        _, sops = _req(base, "/api/sops")
        assert "count" in sops

        # 3. PUT /api/state roundtrip persistence
        state["piiMasked"] = True
        _, saved = _req(base, "/api/state", "PUT", state)
        assert saved["piiMasked"] is True, "PUT /api/state failed to persist piiMasked"
        assert saved["alertLogs"] == state["alertLogs"] and saved["cliLogs"] == state["cliLogs"]
        draft = state["hitlDrafts"][0]
        review = f"/api/hitl/{draft['id']}/approve"
        expect_error(base, review, {"content": "变化后的内容"}, 409)
        draft["status"] = "approved"
        expect_error(base, "/api/state", state, 409, "PUT")
        draft["status"] = "pending"
        original = draft["content"]
        draft["content"] = "保 分"
        _req(base, "/api/state", "PUT", state)
        expect_error(base, review, {"content": draft["content"]}, 422)
        draft["content"] = original
        _req(base, "/api/state", "PUT", state)
        _, reviewed = _req(base, review, "POST", {"content": original})
        assert reviewed["state"]["students"] == state["students"]
        assert reviewed["state"]["hitlDrafts"][0]["status"] == "approved"
        assert "陈思远" not in reviewed["state"]["hitlDrafts"][0]["content"]
        expect_error(base, review, {"content": original}, 409)

        # 4. POST /api/students -> archive + duplicate archive 409 check
        _, created = _req(base, "/api/students", "POST", {
            "name": "赵测试",
            "school": "北京理工大学",
            "targetSchool": "北京大学 · 理论物理",
            "packageName": "27物理学VIP全程班",
            "amount": 16800,
            "payStatus": "已全款缴费",
            "stage": 3,
        })
        new_id = created["studentId"]
        assert created["studentNo"] == "PF27009"
        assert any(s["id"] == new_id for s in created["state"]["students"])

        _, arch = _req(base, f"/api/students/{new_id}/archive", "POST", {
            "examYear": "2027",
            "outcome": "一战上岸",
            "admittedSchool": "北京大学 · 理论物理",
            "totalScore": 398,
            "majorScore": 256,
        })
        assert not any(s["id"] == new_id for s in arch["state"]["students"])
        assert any(h["id"] == arch["historyId"] for h in arch["state"]["historyStudents"])
        outcome = next(h for h in arch["state"]["historyStudents"] if h["id"] == arch["historyId"])
        assert outcome["channel"] == "小红书引流" and outcome["referrer"] == "自来水无推荐"
        _, retry = _req(base, "/api/students", "POST", {"name": "测试二"})
        assert retry["studentNo"] == "PF27010"

        # Reject duplicates on full saves and on archive of a legacy duplicate.
        _, state2 = _req(base, "/api/state")
        dup_stu = json.loads(json.dumps(state2["students"][0]))
        dup_stu["id"] = "stu-dup-check"
        dup_stu["studentNo"] = created["studentNo"]
        state2["students"].append(dup_stu)
        expect_error(base, "/api/state", state2, 409, "PUT")
        from backend import db
        assert os.path.abspath(db.DATA_DIR) == os.path.abspath(TEMP_DATA_DIR)
        db.replace_full_state(state2)
        try:
            _req(base, "/api/students/stu-dup-check/archive", "POST", {"outcome": "一战上岸"})
            raise AssertionError("Expected HTTP 409 for duplicate studentNo archive")
        except urllib.error.HTTPError as err:
            assert err.code == 409, f"expected 409, got {err.code}"

        # 5. Teacher offboarding 409 orphan protection + clean handover
        _, st_now = _req(base, "/api/state")
        annotated = next(t for t in st_now["teachers"] if t["empNo"] == "T002")
        expect_error(base, f"/api/teachers/{annotated['id']}/offboard", {"allowPending": True}, 409)
        annotated["status"] = "离职"
        expect_error(base, "/api/state", st_now, 409, "PUT")
        annotated["status"] = "在岗"
        busy_teacher = next(
            t for t in st_now["teachers"]
            if t["status"] == "在岗" and any(
                s["service"]["planner"] == t["name"] or s["service"]["tutor"] == t["name"]
                for s in st_now["students"]
            )
        )
        rep_teacher = next(
            t for t in st_now["teachers"]
            if t["status"] == "在岗" and t["id"] != busy_teacher["id"]
        )
        try:
            _req(base, f"/api/teachers/{busy_teacher['id']}/offboard", "POST", {})
            raise AssertionError("Expected HTTP 409 when offboarding teacher with active students")
        except urllib.error.HTTPError as err:
            assert err.code == 409, f"expected 409, got {err.code}"

        _, off_res = _req(base, f"/api/teachers/{busy_teacher['id']}/offboard", "POST", {
            "handoverToTeacherId": rep_teacher["id"],
        })
        assert off_res["handedOverCount"] >= 1
        assert next(t for t in off_res["state"]["teachers"] if t["id"] == busy_teacher["id"])["status"] == "离职"
        assert not any(
            s["service"]["planner"] == busy_teacher["name"] or s["service"]["tutor"] == busy_teacher["name"]
            for s in off_res["state"]["students"]
        )

        # 6. WeCom remind (PII masking + redline detection) & WeChat webhook SLA auto-clear + summary
        target_stu = off_res["state"]["students"][0]
        for word in ("保过", "保 分", "包退", "百分百上岸", "100％上岸", "包过"):
            expect_error(base, "/api/wecom/remind", {
                "studentId": target_stu["id"], "targetTeacher": rep_teacher["name"], "note": word
            }, 422)
        assert _req(base, "/api/state")[1] == off_res["state"]
        _, rem = _req(base, "/api/wecom/remind", "POST", {
            "studentId": target_stu["id"],
            "targetTeacher": rep_teacher["name"],
            "note": f"联系 {target_stu['consult']['name']} 手机号 13812345678，微信号:wx123456",
        })
        assert "138****5678" in rem["maskedNote"]
        assert target_stu["consult"]["name"] not in rem["maskedNote"]
        assert "wx123456" not in rem["maskedNote"] and rem["simulated"]
        assert rem["state"]["students"] == off_res["state"]["students"]

        _, wh_q = _req(base, "/api/wechat/webhook", "POST", {
            "studentId": target_stu["id"],
            "event": "question",
            "text": "微扰论简并态怎么选基矢？",
            "waitMinutes": 25,
        })
        assert wh_q["qaStatus"] == "待回复", f"expected 待回复, got {wh_q['qaStatus']}"
        stu_q = next(s for s in wh_q["state"]["students"] if s["id"] == target_stu["id"])
        assert isinstance(stu_q["service"]["qaLogs"][0], dict) and "text" in stu_q["service"]["qaLogs"][0]

        _, wh_over = _req(base, "/api/wechat/webhook", "POST", {
            "studentId": target_stu["id"],
            "event": "question",
            "text": "二阶能量修正怎么化简？",
            "waitMinutes": 35,
        })
        assert wh_over["qaStatus"] == "超时待回复", f"expected 超时待回复, got {wh_over['qaStatus']}"

        _, sm = _req(base, f"/api/wechat/{target_stu['id']}/summary", "POST")
        assert sm["summary"]["msgCount"] >= 1
        assert "超时告警" in sm["summary"]["riskSignal"]

        _, wh_r = _req(base, "/api/wechat/webhook", "POST", {
            "studentId": target_stu["id"],
            "event": "teacher_reply",
            "sender": rep_teacher["name"],
            "text": "可以先在简并子空间内对微扰矩阵对角化。",
        })
        assert wh_r["qaStatus"] == "已闭环"
        expect_error(base, "/api/wechat/webhook", {"studentId": "missing"}, 404)
        _, roundtrip = _req(base, "/api/state", "PUT", wh_r["state"])
        assert next(t for t in roundtrip["teachers"] if t["id"] == rep_teacher["id"])["weeklyResponse"] == 35

        # 7. Reset database cleanly restores initial counts
        _, rst = _req(base, "/api/reset", "POST")
        assert len(rst["state"]["students"]) == 8
        assert rst["state"]["piiMasked"] is False

        print("ALL_SMOKE_TESTS_PASSED")
        return 0
    finally:
        server.should_exit = True
        thread.join(timeout=3)
        shutil.rmtree(TEMP_DATA_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
