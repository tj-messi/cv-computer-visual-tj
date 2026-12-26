"""Loopback-only PhysFlow Stage 1 API. No remote sender or live WeChat client."""
from __future__ import annotations

import asyncio
import json
import time
import os
import secrets
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .compliance import check_compliance_redlines, mask_pii, NEGATIVE_SENTIMENT_KEYWORDS
from .monitor import ROOT, SOURCE, SECOND, Event, Heartbeat, Mark, Monitor, Strict
from .workflow import Version, Id, Job, archive, current, install, jobs


class Assignment(Version):
    action: Literal["handover", "archive"]
    owner: Id | None = None
    job: Job | None = None


class ManualTask(Version):
    kind: Literal["call", "plan"]
    title: str = Field(min_length=1, max_length=80)
    seconds: int = Field(ge=1, le=86400 * 365)


class Completion(Version):
    kind: Literal["call", "plan", "human", "risk"]
    evidence: str = Field(min_length=1, max_length=160)


class Approval(Strict):
    owner: Id
    version: str
    content: str
    ticket: str | None = None


def create_app(monitor=None, keys=None):
    engine = monitor or Monitor()

    @asynccontextmanager
    async def lifespan(app):
        with engine.open():
            app.state.keys = keys or engine.keys
            if not app.state.keys.get("admin") or len(set(app.state.keys.values())) != len(app.state.keys):
                raise RuntimeError("Separate role credentials required")

            stopping = asyncio.Event()

            async def inspect():
                while not stopping.is_set():
                    target = time.monotonic() + engine.interval
                    try:
                        await asyncio.wait_for(stopping.wait(), engine.interval)
                        return
                    except TimeoutError:
                        pass
                    await asyncio.to_thread(engine.tick)
                    engine.lag.append((time.monotonic()-target)*1000)
                    del engine.lag[:-2048]

            job = asyncio.create_task(inspect())
            app.state.inspector = job
            try:
                yield
            finally:
                # Cancelling to_thread doesn't stop SQLite. Drain before the shared writer closes.
                stopping.set()
                await job

    api = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @api.middleware("http")
    async def local(request: Request, call_next):
        origin = request.headers.get("origin")
        if (not request.client or request.client.host not in {"127.0.0.1", "::1"} or
                (origin and origin != f"http://{request.headers.get('host')}")):
            return Response(status_code=403)
        if request.app.state.inspector.done():
            return Response(status_code=503)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        return response

    async def role(request: Request):
        value = request.headers.get("authorization", "").encode()
        for name, key in request.app.state.keys.items():
            if key and secrets.compare_digest(value, ("Bearer " + key).encode()):
                return name
        raise HTTPException(401, "口令无效")

    def require(*allowed):
        def check(name=Depends(role)):
            if name not in allowed:
                raise HTTPException(403, "权限不足")
            return name
        return Depends(check)

    admin = require("admin")
    install(api, engine, admin)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "字段无效"}, status_code=422)

    @api.get("/")
    @api.get("/index.html")
    def index():
        return FileResponse(ROOT / "monitor.html")

    @api.get("/monitor.js")
    def script():
        return FileResponse(ROOT / "monitor.js", media_type="text/javascript")

    @api.get("/monitor.css")
    def styles():
        return FileResponse(ROOT / "monitor.css", media_type="text/css")

    @api.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @api.post("/api/wechat/{channel}")
    async def ingest(channel: str, request: Request, actor=Depends(role)):
        model = {"webhook": Event, "heartbeat": Heartbeat, "watermark": Mark}.get(channel)
        if not model:
            raise HTTPException(404)
        key = "audit" if model is Mark else "collector"
        if actor not in (key, key+"2"):
            raise HTTPException(403)
        try:
            data = await request.json()
        except ValueError:
            data = None
        return await asyncio.to_thread(engine.ingest, model, data, SOURCE if actor == key else SECOND)

    def scope(actor):
        if actor == "admin":
            return "1", ()
        if actor == "A":
            return "r.gid='A'", ()
        if actor.startswith("staff:"):
            return "r.gid IN (SELECT gid FROM bindings WHERE staff=? AND until IS NULL)", (actor[6:],)
        raise HTTPException(403)

    @api.get("/api/state")
    def state(page: int = Query(0,ge=0,le=100000), size: int = Query(6,ge=1,le=25),
              task_page: int = Query(0,ge=0,le=100000), actor=Depends(role)):
        where, args = scope(actor)
        with engine.transaction(read=True) as (c, now):
            rt = dict(c.execute("SELECT * FROM runtime").fetchone())
            rt.update(dict(c.execute("SELECT beat,paused FROM sources WHERE source=?", (SOURCE,)).fetchone()))
            people = [dict(p) for p in c.execute(f"""SELECT r.gid,r.student,r.owner,r.name,r.source,r.paused,
                r.version,r.archived,r.stage,r.bound,r.risk,r.count,?-r.entered AS duration,m.cursor,
                m.through_ts AS through,s.beat,s.paused AS stopped,
                (r.verified AND NOT r.paused AND NOT s.paused AND ?-s.beat BETWEEN 0 AND 20
                 AND ?-m.through_ts BETWEEN 0 AND 20) AS complete
                FROM roster r JOIN sources s USING(source) LEFT JOIN marks m USING(gid)
                WHERE {where} ORDER BY gid LIMIT ? OFFSET ?""", (now,now,now,*args,size,page*size))]
            gids = [p["gid"] for p in people]
            ids = ",".join("?" for _ in gids)
            tasks = [dict(t) for t in c.execute(f"""SELECT t.*,b.staff AS responsible FROM tasks t
                LEFT JOIN bindings b ON t.gid=b.gid AND t.job=b.job AND b.until IS NULL
                WHERE t.gid IN ({ids}) AND status!='merged' ORDER BY status IN ('done','archived'),due,id
                LIMIT 51 OFFSET ?""", (*gids,task_page*50))]
            stages = dict(c.execute(f"SELECT stage,count(*) FROM roster r WHERE {where} GROUP BY stage", args))
            counts = dict(c.execute(f"""SELECT status,count(*) FROM rounds JOIN roster r USING(gid)
                WHERE {where} AND status!='merged' GROUP BY status""", args))
            late = c.execute(f"""SELECT count(*) FROM rounds JOIN roster r USING(gid)
                WHERE {where} AND late AND status!='merged'""",args).fetchone()[0]
            teachers = dict(c.execute(f"""SELECT DISTINCT id,name FROM staff JOIN bindings ON id=staff
                WHERE gid IN ({ids}) LIMIT 128""",gids))
            if actor == "admin":
                teachers.update(c.execute("SELECT id,name FROM staff WHERE left_at IS NULL LIMIT 100"))
            return dict(now=now, role=actor, runtime=rt, teachers=teachers, people=people, total=sum(stages.values()),
                        stages=stages, sla=counts, late=late, tasks=tasks[:50], more_tasks=len(tasks)>50,
                        batches=engine.batches(c)[:25] if actor == "admin" else [],
                        inbox=[dict(r) for r in c.execute("SELECT * FROM local_inbox ORDER BY received DESC LIMIT 25")]
                        if actor == "admin" else [])

    @api.get("/api/people/{gid}")
    def detail(gid: str, page: int = Query(0,ge=0,le=100000), actor=Depends(role)):
        where, args = scope(actor)
        with engine.transaction(read=True) as (c, now):
            row = c.execute(f"SELECT * FROM roster r WHERE {where} AND gid=?", (*args,gid)).fetchone()
            if not row:
                raise HTTPException(403)
            events = [json.loads(e[0]) for e in c.execute("""SELECT payload FROM events WHERE group_id=?
                ORDER BY event_ts DESC,cursor DESC LIMIT 20 OFFSET ?""",(gid,page*20))]
            q = c.execute("""SELECT json_extract(payload,'$.text') FROM events WHERE group_id=?
                AND kind='question' ORDER BY event_ts DESC,cursor DESC LIMIT 1""",
                          (gid,)).fetchone()
            text = q[0] if q else ""
            summary = "敏感提问 · 人工核查" if check_compliance_redlines(text) else mask_pii(
                text,[row["name"]]).replace(row["student"],"学员")[:84]
            negative = [k for k in NEGATIVE_SENTIMENT_KEYWORDS if k in text]
            result = dict(gid=gid,events=events,summary=summary,negative=negative,jobs=jobs(c,gid),
                          more=row["count"]>(page+1)*20)
            if actor == "admin":
                result.update(profile=json.loads(row["profile"]),referrer=row["referrer"],
                              changes=[dict(r) for r in c.execute(
                                  "SELECT * FROM changes WHERE gid=? ORDER BY rowid DESC LIMIT 50",(gid,))],
                              bindings=[dict(r) for r in c.execute(
                                  "SELECT * FROM bindings WHERE gid=? ORDER BY rowid DESC LIMIT 50",(gid,))])
            return result

    @api.patch("/api/people/{gid}")
    def assign(gid: str, change: Assignment, actor=admin):
        with engine.transaction() as (c, now):
            row = current(c, gid, change.version)
            if change.action == "handover":
                active = jobs(c, gid)
                if not change.owner or change.owner == active[change.job or "tutor"]:
                    raise HTTPException(409, "请选择接替教师")
                for job in [change.job] if change.job else [j for j,v in active.items() if v==row["owner"]]:
                    engine.bind(c, gid, job, change.owner, now)
                c.execute("UPDATE roster SET version=version+1 WHERE gid=?", (gid,))
            else:
                archive(c, row, now)
            c.execute("UPDATE tasks SET version=version+1 WHERE gid=?", (gid,))
            engine.scan(c, now)
        return {"receipt": "updated"}

    @api.post("/api/people/{gid}/tasks")
    def new_task(gid: str, task: ManualTask, actor=admin):
        with engine.transaction() as (c, now):
            row = current(c, gid, task.version)
            if ((not row["bound"]) != (task.kind == "call")) or check_compliance_redlines(task.title):
                raise HTTPException(422, "任务类型或内容不符")
            engine.add(c, gid, task.kind, task.title, now + task.seconds)
            c.execute("UPDATE roster SET version=version+1 WHERE gid=?", (gid,))
            engine.scan(c, now)
        return {"receipt": "created"}

    @api.patch("/api/tasks/{task_id}")
    def complete(task_id: str, change: Completion, actor=admin):
        if check_compliance_redlines(change.evidence):
            raise HTTPException(422, "含违规承诺")
        with engine.transaction() as (c, now):
            updated = c.execute("""UPDATE tasks SET status='done',evidence=?,version=version+1
                         WHERE id=? AND version=? AND kind=? AND status IN ('pending','overdue','review')
                         AND gid IN (SELECT gid FROM roster WHERE NOT archived)""",
                                (change.evidence, task_id, change.version, change.kind))
            if not updated.rowcount:
                raise HTTPException(409, "待办已变化或凭证类型不符")
            engine.scan(c, now)
        return {"receipt": "completed"}

    @api.post("/api/approve")
    def approve(data: Approval, actor=admin):
        return engine.notify(data, False)

    @api.post("/api/local-inbox")
    def deliver(data: Approval, actor=admin):
        return engine.notify(data, True)

    return api


if os.getenv("PHYSFLOW_MODE") == "legacy-test":
    from .legacy import app
else:
    app = create_app()
