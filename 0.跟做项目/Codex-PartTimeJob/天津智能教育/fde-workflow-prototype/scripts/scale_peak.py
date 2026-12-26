"""Fixed-rate HTTP client, isolated server process and browser checks for the replay suite."""

import csv
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sqlite3
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from itertools import product
from pathlib import Path

import psutil
import uvicorn
from scale_cases import Lab, START, SOURCE, MARKER, envelope, watermark
from replay import Monitor, create_app
from backend.monitor import canonical

RATE = 300
EVENING = START + 19 * 3600


def server(folder, keys, pipe, wall):
    os.environ.update(PHYSFLOW_MODE="replay", PHYSFLOW_DATA_DIR=folder)
    now = EVENING
    engine = Monitor(time.time if wall else lambda: now)
    config = uvicorn.Config(
        create_app(engine, keys),
        host="127.0.0.1",
        port=0,
        log_level="error",
        access_log=False,
        proxy_headers=False,
    )
    sock = config.bind_socket()
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, kwargs={"sockets": [sock]})
    thread.start()
    try:
        while thread.is_alive() and not srv.started:
            time.sleep(0.01)
        assert srv.started
        pipe.send(sock.getsockname()[1])
        while True:
            command = pipe.recv()
            if command == "stop":
                break
            if command == "metrics":
                pipe.send(engine.lag[:])
            elif command == "reset_metrics":
                engine.lag.clear()
                pipe.send(True)
            else:
                now = command
                pipe.send(True)
    finally:
        srv.should_exit = True
        thread.join()
        sock.close()


@contextmanager
def serve(folder, wall=False):
    scene = Lab()
    parent, child = mp.Pipe()
    proc = mp.Process(target=server, args=(str(folder), scene.keys, child, wall))
    proc.start()
    child.close()
    try:
        assert parent.poll(15)
        scene.port = parent.recv()

        def command(value):
            parent.send(value)
            assert parent.poll(10)
            return parent.recv()

        yield scene, command, psutil.Process(proc.pid)
    finally:
        if proc.is_alive():
            parent.send("stop")
        proc.join(15)
        parent.close()
        assert proc.exitcode == 0, proc.exitcode


def sql(folder, query):
    uri = (folder / "physflow.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as c:
        return c.execute(query).fetchall()


def real(out):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / ".env").write_text("PHYSFLOW_SCAN_SECONDS=0.2\n", encoding="utf8")
        query = "SELECT title,status,due FROM tasks WHERE title LIKE 'WALL%' ORDER BY title"
        with serve(folder, True) as (s, _, proc):
            first = proc.pid
            for v, delay in enumerate((2, 5), 1):
                s.request("people/B/tasks", dict(version=v, kind="plan", seconds=delay, title=f"WALL{v}"))
            start = time.time()
            assert [r[1] for r in sql(folder, query)] == ["pending", "pending"]
            time.sleep(2.5)
            mid = sql(folder, query)
            assert [r[1] for r in mid] == ["overdue", "pending"]
            scanned = sql(folder, "SELECT scanned FROM runtime")[0][0]
            assert scanned >= mid[0][2]
            idle = time.time() - start
        down = time.time()
        assert down < mid[1][2]
        time.sleep(max(0.1, mid[1][2] - time.time() + 0.15))
        assert sql(folder, query) == mid
        with serve(folder, True) as (_, __, proc):
            end = sql(folder, query)
            assert all(r[1] == "overdue" for r in end)
            assert not sql(folder, "SELECT 1 FROM local_inbox")
            return dict(
                pids=[first, proc.pid],
                http=2,
                quiet_http=0,
                quiet_seconds=round(idle, 3),
                start=start,
                mid=mid,
                scanned=scanned,
                stopped=down,
                restarted=time.time(),
                end=end,
                inbox=0,
            )


def fixture(folder, history, hot=True):
    with Lab().running(str(folder)) as s:
        people = s.provision(hot=hot)
        # Unmeasured history is synthetic noise; its digest is still checked by the real watermark.
        with s.monitor.transaction() as (c, now):
            for gid, items in history.items():
                c.executemany(
                    "INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?)",
                    [
                        (
                            SOURCE,
                            gid,
                            m["message_id"],
                            m["cursor"],
                            m["event_ts"],
                            now,
                            canonical(m),
                            m["event"],
                            m["job"],
                        )
                        for m in items
                    ],
                )
                c.execute("UPDATE roster SET count=? WHERE gid=?", (len(items), gid))
    return people


def history_for(people, length):
    return {
        g: [envelope(g, i + 1, START + i, no, "other", text=f"同步资料{i}") for i in range(length)]
        for g, no in people.items()
    }


def pct(values, percent):
    return round(sorted(values)[math.ceil(len(values) * percent / 100) - 1], 2)


def waves(people, history):
    rng = random.Random(2718)
    batches = []
    for phase in range(4):
        now = EVENING + phase * 45
        jobs = []
        for gid, no in people.items():
            h = history[gid]
            kind = ["question", "other", "other", "teacher_reply"][phase]
            msg = envelope(gid, len(h) + 1, now, no, kind, "x0", text=f"晚间答疑{phase}")
            h.append(msg)
            jobs.append(("wechat/webhook", msg, "collector", 200))
        rng.shuffle(jobs)
        jobs += [("wechat/watermark", watermark(g, h, now), "audit", 200) for g, h in history.items()]
        # Two simultaneous optimistic updates per learner, exactly one should win.
        for i in range(5):
            jobs.extend(
                [
                    (
                        f"people/G{phase*5+i:03d}/tasks",
                        dict(version=3, kind="plan", title="峰值复盘", seconds=600),
                        "admin",
                        "race",
                    )
                ]
                * 2
            )
        for i in range(10):
            jobs.insert(15 * i, (f"people/G{i:03d}", "", "admin", 200))
        jobs.extend([("approve", dict(owner="x0", version="invalid", content="保 分"), "admin", 422)] * 3)
        batches.append((now, jobs))
    return batches


def exercise(folder, scene, control, proc, work, parallel, board, length, log):
    local = threading.local()
    clients = []
    rows = []

    def request(target, path, body, role, want):
        if not hasattr(local, "client"):
            local.client = HTTPConnection("127.0.0.1", scene.port, timeout=10)
            clients.append(local.client)
        conn = local.client
        start = time.perf_counter()
        try:
            conn.request(
                "POST" if body else "GET",
                "/api/" + path,
                body=json.dumps(body) if body else None,
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + scene.keys[role]},
            )
            response = conn.getresponse()
            raw = response.read()
            status = response.status
            if path.startswith("wechat/") and status == 200:
                assert json.loads(raw)["receipt"] == ("accepted" if path.endswith("webhook") else "marked")
        except TimeoutError:
            status = "timeout"
        except Exception as e:
            status = type(e).__name__
        return (path, want, status, (start - target) * 1000, (time.perf_counter() - start) * 1000)

    peak_rss = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            memory = proc.memory_info()
            peak_rss.append(getattr(memory, "peak_wset", memory.rss))
            stop.wait(0.025)

    watcher = threading.Thread(target=sample)
    control("reset_metrics")
    watcher.start()
    tick = time.perf_counter()
    active = []
    gaps = []
    try:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            for phase, (now, batch) in enumerate(work):
                control(now)
                if phase:
                    # Simulate a 45s source outage, wait for a real background inspection.
                    end = time.monotonic() + 5
                    while sql(folder, "SELECT scanned FROM runtime")[0][0] < now:
                        assert time.monotonic() < end
                        time.sleep(0.02)
                    gaps.append(sql(folder, "SELECT count(*) FROM rounds WHERE status='review'")[0][0])
                scene.beat()
                base = time.perf_counter()
                futures = []
                for n, job in enumerate(batch):
                    target = base + n / RATE
                    remaining = target - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    futures.append(pool.submit(request, target, *job))
                    if board and n % 60 == 0:
                        futures.append(pool.submit(request, target, "state", "", "admin", 200))
                rows.extend(f.result() for f in futures)
                active.append(
                    sql(folder, "SELECT count(DISTINCT gid) FROM rounds WHERE status='pending'")[0][0]
                )
    finally:
        elapsed = time.perf_counter() - tick
        stop.set()
        watcher.join()
        for client in clients:
            client.close()
    lag = control("metrics")
    with log.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "expected", "actual", "queue_ms", "service_roundtrip_ms"])
        writer.writerows(rows)
    reads = [r[4] for r in rows if r[0] == "state" or r[0].startswith("people/") and r[1] != "race"]
    writes = [r[4] for r in rows if r[0] == "wechat/webhook"]
    all_writes = [r[4] for r in rows if r[0].startswith("wechat/") or r[1] == "race" and r[2] == 200]
    queue = [r[3] for r in rows]
    codes = Counter(str(r[2]) for r in rows)
    errors = [r for r in rows if r[1] != "race" and r[1] != r[2] or r[1] == "race" and r[2] not in (409, 200)]
    written = sql(folder, "SELECT count(*) FROM events")[0][0] - length * 100
    plans = sql(folder, "SELECT count(*) FROM tasks WHERE gid LIKE 'G%' AND kind='plan'")[0][0]
    done = sql(folder, "SELECT count(*) FROM rounds WHERE status='done' AND late=1")[0][0]
    integrity = sql(folder, "PRAGMA integrity_check")[0][0]
    inbox = sql(folder, "SELECT count(*) FROM local_inbox")[0][0]
    assert (active, gaps, written, plans, done, integrity, inbox) == (
        [100, 100, 100, 0],
        [100] * 3,
        400,
        20,
        100,
        "ok",
        0,
    ), (active, gaps, written, plans, done, integrity, inbox, errors[:5])
    assert codes["409"] == 20 and codes["422"] == 12 and not errors, (codes, errors[:5])
    return dict(
        concurrency=parallel,
        poll=board,
        history=length,
        seconds=round(elapsed, 3),
        http=len(rows) + 4,
        rps=round((len(rows) + 4) / elapsed, 2),
        codes=codes,
        heartbeats=4,
        active=active,
        disconnect_review=gaps,
        written=written,
        plans=plans,
        done=done,
        inbox=inbox,
        integrity=integrity,
        timeouts=codes["timeout"],
        lost=400 - written,
        unexpected_5xx=sum(n for k, n in codes.items() if k.startswith("5")),
        rss_mib=round(max(peak_rss) / 2**20, 2),
        scan_n=len(lag),
        scan_max=round(max(lag), 2),
        **{
            name: [pct(vals, p) for p in (95, 99)]
            for name, vals in [
                ("read", reads),
                ("webhook", writes),
                ("writes", all_writes),
                ("queue", queue),
                ("scan", lag),
            ]
        },
    )


def peak(out):
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        people = {f"G{i:03d}": f"PF27{i+4:03d}" for i in range(100)}
        for length in (0, 100):
            template = root / f"template{length}"
            template.mkdir()
            assert fixture(template, history_for(people, length)) == people
            assert not (template / "physflow.db-wal").exists()
            for parallel, board in product((8, 16), (False, True)):
                name = f"h{length}-c{parallel}-poll{int(board)}"
                folder = root / name
                folder.mkdir()
                shutil.copyfile(template / "physflow.db", folder / "physflow.db")
                (folder / ".env").write_text("PHYSFLOW_SCAN_SECONDS=0.15\n", encoding="utf8")
                work = waves(people, history_for(people, length))
                with serve(folder) as (scene, control, proc):
                    row = exercise(
                        folder, scene, control, proc, work, parallel, board, length, out / (name + ".csv")
                    )
                    results.append(row)
                    print(name, row["rps"], row["webhook"], row["scan_max"], flush=True)
    return dict(rate=RATE, rows=results, failures=[])


def ui(out):
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        people = {f"G{i:03d}": f"PF27{i+4:03d}" for i in range(100)}
        history = history_for(people, 100)
        assert fixture(folder, history, hot=False) == people
        with Lab().running(tmp) as s, sync_playwright() as pw:
            s.now = EVENING
            s.beat()
            for gid, no in people.items():
                msg = envelope(gid, 101, EVENING, no, text=MARKER if gid == "G003" else "模拟复盘")
                s.send(msg)
                s.mark(gid, history[gid] + [msg])
            browser = pw.chromium.launch(channel="msedge")
            errors = []
            external = []
            for width, height in ((1440, 900), (390, 844)):
                for actor in ("admin", "A", "staff:x1"):
                    context = browser.new_context(viewport=dict(width=width, height=height))
                    page = context.new_page()
                    page.set_default_timeout(8000)

                    def route(r):
                        if not r.request.url.startswith(s.base + "/"):
                            external.append(r.request.url)
                            r.abort()
                        else:
                            r.continue_()

                    context.route("**/*", route)
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
                    page.goto(s.base)
                    page.fill("#password", s.keys[actor])
                    page.click("#login button")
                    page.wait_for_selector("#desk")
                    if actor == "admin":
                        assert page.locator("#groups article").count() == 6
                        page.click('#pages [data-action="next"]')
                        page.wait_for_selector('#groups [data-id="G003"]')
                        page.click('#groups [data-id="G003"][data-action="select"]')
                        page.wait_for_selector(f"#messages .message >> text={MARKER}")
                        assert page.locator("#messages .message").count() == 20
                        page.screenshot(path=str(out / f"screen-{width}.png"), full_page=True)
                        page.click('#messagePages [data-action="next"]')
                        page.wait_for_selector("#messages >> text=#81")
                        assert MARKER not in page.inner_text("#inbox")
                    else:
                        page.wait_for_selector("#groups article")
                        if actor == "staff:x1":
                            page.wait_for_selector('#groups [data-id="G001"]')
                        assert MARKER not in page.content() and "G003" not in page.content()
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                    storage = page.evaluate(
                        """async()=>[localStorage.length,sessionStorage.length,
                        (await indexedDB.databases()).length,(await caches.keys()).length,document.cookie]"""
                    )
                    assert storage == [0, 0, 0, 0, ""] and MARKER not in json.dumps(context.storage_state())
                    context.close()
            browser.close()
            assert not errors and not external, (errors, external)
            return dict(
                messages=10100,
                viewports=[1440, 390],
                roles=3,
                errors=errors,
                external=external,
                positive=2,
                negative=4,
                storage=0,
                marker_leaks=0,
            )
