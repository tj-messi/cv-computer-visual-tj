"""Optional browser regression: python scripts/ui_smoke.py [msedge|chrome]."""
import sys
import threading
import time

from playwright.sync_api import sync_playwright

import smoke_test as smoke


def check(browser, base):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.set_default_timeout(5000)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") and not r.url.startswith(base + "/") else None)
    page.on("dialog", lambda dialog: dialog.accept())
    page.goto(base, wait_until="networkidle")

    def nav(key):
        page.click(f'[data-nav="{key}"]')
        assert page.locator("#viewRoot").inner_text().strip()

    def state():
        return page.request.get(base + "/api/state").json()

    views = ["board", "wechat", "students-db", "teachers-db", "schools", "alerts", "cli", "overview"]
    for key in views:
        nav(key)
    nav("board")
    search = page.locator("#boardSearchInput")
    search.fill("PF27006")
    assert search.evaluate("el => el === document.activeElement")
    assert page.locator("[data-student-id]").count() == 1
    search.fill("")
    nav("wechat")
    page.click('[data-wf="closed"]')
    assert not page.input_value("#remindNoteInput")
    page.click('[data-wf="timeout"]')
    with page.expect_response("**/summary"):
        page.click("#btnRefreshSummary")
    before = state()
    page.fill("#remindNoteInput", "保 分")
    page.click("#btnSendWecomRemind")
    assert before == state()
    page.fill("#remindNoteInput", "电话 13812345678")
    with page.expect_response("**/wecom/remind"):
        page.click("#btnSendWecomRemind")
    assert "138****5678" in state()["alertLogs"][0]["summary"]
    nav("alerts")
    with page.expect_response("**/approve"):
        page.locator("[data-hitl-approve]").first.click()
    assert state()["students"] == before["students"]
    nav("teachers-db")
    page.click('[data-teacher-id="tch-2"]')
    page.select_option("#et_status", "离职")
    page.click("#btnSaveTch")
    assert state()["teachers"][1]["status"] == "在岗"
    page.select_option("#et_handoverTarget", "tch-3")
    with page.expect_response(lambda r: r.request.method == "PUT"):
        page.click("#btnSaveTch")
    assert state()["teachers"][1]["status"] == "离职"
    page.keyboard.press("Escape")
    nav("board")
    student = next(s for s in before["students"] if s["studentNo"] == "PF27006")
    page.click(f'[data-student-id="{student["id"]}"]')
    page.click("#btnArchiveOutcome")
    page.fill("#nh_total", "388")
    page.fill("#nh_major", "235")
    with page.expect_response("**/archive"):
        page.click("#btnSubmitHis")
    page.wait_for_selector('[data-year="2027"]')
    page.reload(wait_until="networkidle")
    outcome = next(h for h in state()["historyStudents"] if h["studentNo"] == "PF27006")
    assert outcome["tutorId"] == "tch-3" and outcome["totalScore"] == 388
    nav("students-db")
    assert page.locator('[data-year="2024"]').count() == 1
    page.click('[data-year="2027"]')
    page.locator("[data-his-id]").first.click()
    assert page.input_value("#eh_channel") == student["consult"]["channel"]
    assert page.input_value("#eh_referrer") == student["consult"]["referrer"]
    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 390, "height": 844})
    for key in views:
        page.click("#btnMenuToggle")
        nav(key)
        assert page.get_attribute("#btnMenuToggle", "aria-expanded") == "false"
    assert not errors, errors
    print("UI_SMOKE_PASSED desktop=8 mobile=8 errors=0 external=0")


def main():
    config = smoke.uvicorn.Config("backend.main:app", host="127.0.0.1", port=0, log_level="error")
    server = smoke.uvicorn.Server(config)
    sock = config.bind_socket()
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=sys.argv[1] if len(sys.argv) > 1 else None)
            check(browser, f"http://127.0.0.1:{sock.getsockname()[1]}")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        sock.close()
        smoke.shutil.rmtree(smoke.TEMP_DATA_DIR)


if __name__ == "__main__":
    main()
