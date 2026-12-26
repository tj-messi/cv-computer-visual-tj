"""Headless Stage 1 UI verification against a local replay; no real login or network."""
import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from replay_test import MARKER, Scenario


def check(browser, s, output):
    errors = []
    outside = []
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    page.set_default_timeout(8000)
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)

    def local(route):
        if route.request.url.startswith(s.base + "/"):
            route.continue_()
        else:
            outside.append(route.request.url)
            route.abort()
    page.route("**/*", local)

    def login(role):
        page.fill("#password", s.keys[role])
        page.click("#login button")
        page.wait_for_selector("#desk")

    def confirm(method):
        with page.expect_response(lambda r: r.request.method == method):
            page.click("#edit button.primary")
        page.wait_for_selector("dialog", state="hidden")

    def capture(name):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if output:
            page.screenshot(path=str(output / f"{name}.png"), full_page=True)

    def private():
        storage = page.evaluate("""async () => [Object.keys(localStorage),Object.keys(sessionStorage),
             await indexedDB.databases(),await caches.keys(),document.cookie]""")
        assert storage == [[], [], [], [], ""], storage
        assert MARKER not in json.dumps(context.storage_state())

    s.advance(0)
    page.goto(s.base)
    login("admin")
    page.wait_for_selector("#groups >> text=已对账")
    page.click('#groups [data-id="B"][data-action="select"]')
    page.wait_for_selector(f"#messages >> text={MARKER}")
    private()
    page.click('#groups [data-id="A"][data-action="select"]')
    s.advance(120)
    page.wait_for_selector("#queue .review")
    page.wait_for_selector("#batches >> text=3 单")
    assert page.locator("#queue .overdue").count() == 3
    capture("desktop")
    page.click('[data-action="approve"]')
    confirm("POST")
    page.wait_for_selector('[data-action="deliver"]')
    page.click('[data-action="deliver"]')
    confirm("POST")
    page.wait_for_selector("#count >> text=本地收件箱 · 1")
    assert MARKER not in page.inner_text("#inbox")
    s.advance(150)
    page.wait_for_selector("#queue .done")
    page.click("#add")
    page.fill('[name="title"]', "电磁学周计划")
    confirm("POST")
    page.wait_for_selector("#queue >> text=电磁学周计划")
    page.set_viewport_size({"width": 390, "height": 844})
    capture("mobile")
    page.click('[data-action="tab"][data-id="overdue"]')
    page.get_by_text("记录回访", exact=True).click()
    page.fill('[name="evidence"]', "已电话确认周五试听")
    confirm("PATCH")
    page.wait_for_selector("#queue >> text=记录回访", state="hidden")
    page.click('[data-action="tab"][data-id="all"]')
    page.wait_for_selector("#queue >> text=已电话确认周五试听")
    page.click('[data-action="handover"][data-id="B"]')
    confirm("PATCH")
    page.wait_for_selector("#groups >> text=宋老师")
    private()
    page.click("#exit")
    login("A")
    assert page.locator("#groups article").count() == 1
    assert MARKER not in page.content() and "PF27002" not in page.content()
    assert page.locator("#add").is_hidden()
    private()
    assert not errors and not outside, (errors, outside)
    context.close()
    print("REPLAY_UI_PASSED desktop=1440 mobile=390 errors=0 external=0 storage=0 A_leak=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=Path)
    parser.add_argument("--browser", default="msedge")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="physflow_ui_") as tmp, Scenario().running(tmp) as scene:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=args.browser)
            try:
                check(browser, scene, args.shots)
            finally:
                browser.close()
