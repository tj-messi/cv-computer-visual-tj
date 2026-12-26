"""WeChatauto (read-only SQLCipher DB) -> PhysFlow Stage 1 collector bridge.

The bridge maps *stable WeChat usernames* to the synthetic identities of the
local PhysFlow replay. It deliberately does not pretend that a UI/DB poller is
an independent completeness oracle: cursors and the digest are adapter-local.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from http.client import HTTPConnection
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol
from urllib.parse import urlparse

from semantic_verifier import open_semantic_verifier

ALLOWED_SOURCES = {"replay-admin", "replay-secondary"}
ALLOWED_JOBS = {"tutor", "planner", "dean"}
GID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,48}$")
BRIDGE_DIR = Path(__file__).resolve().parent


def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(items: Iterable[Mapping[str, Any]]) -> str:
    """Same digest contract as backend.monitor.digest for submitted payloads."""
    raw = "[" + ",".join(canonical(item) for item in items) + "]"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Member:
    wechat_username: str
    sender_role: str
    physflow_sender_id: str
    job: str = "tutor"


@dataclass(frozen=True)
class GroupConfig:
    wechat_username: str
    group_id: str
    members: Mapping[str, Member]
    labeling: str = "markers"
    question_marker: str = "[Q]"
    reply_marker: str = "[A]"


@dataclass(frozen=True)
class SemanticConfig:
    provider: str = "off"
    answer_threshold: float = 0.50
    uncertain_threshold: float = 0.36
    python: str | None = None
    model_path: str | None = None


@dataclass(frozen=True)
class GroupDisplay:
    name: str
    student: str
    teacher: str


@dataclass(frozen=True)
class BridgeConfig:
    source_account: str
    groups: tuple[GroupConfig, ...]
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    display: Mapping[str, GroupDisplay] = field(default_factory=dict)

    def group(self, group_id: str) -> GroupConfig:
        for group in self.groups:
            if group.group_id == group_id:
                return group
        raise KeyError(group_id)


def parse_config(data: Mapping[str, Any]) -> BridgeConfig:
    if not isinstance(data, Mapping):
        raise ValueError("config root must be an object")
    source = data.get("source_account")
    if source not in ALLOWED_SOURCES:
        raise ValueError("source_account must be replay-admin or replay-secondary")
    raw_groups = data.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("groups must be a non-empty list")
    seen_gids: set[str] = set()
    seen_chats: set[str] = set()
    groups: list[GroupConfig] = []
    for raw_group in raw_groups:
        if not isinstance(raw_group, Mapping):
            raise ValueError("each group must be an object")
        gid = raw_group.get("group_id")
        chat = raw_group.get("wechat_username")
        if not isinstance(gid, str) or not GID_PATTERN.fullmatch(gid):
            raise ValueError("group_id must match ^[A-Za-z0-9_-]{1,48}$")
        if not isinstance(chat, str) or not chat.endswith("@chatroom") or len(chat) > 96:
            raise ValueError("wechat_username must be a stable ...@chatroom id")
        if gid in seen_gids or chat in seen_chats:
            raise ValueError("duplicate group_id or wechat_username")
        seen_gids.add(gid)
        seen_chats.add(chat)
        labeling = raw_group.get("labeling", "markers")
        if labeling not in {"markers", "all_text"}:
            raise ValueError("labeling must be markers or all_text")
        qmark = raw_group.get("question_marker", "[Q]")
        amark = raw_group.get("reply_marker", "[A]")
        if not isinstance(qmark, str) or not qmark or not isinstance(amark, str) or not amark:
            raise ValueError("question_marker and reply_marker must be non-empty strings")
        raw_members = raw_group.get("members")
        if not isinstance(raw_members, list) or not raw_members:
            raise ValueError("members must be a non-empty list")
        members: dict[str, Member] = {}
        for item in raw_members:
            if not isinstance(item, Mapping):
                raise ValueError("each member must be an object")
            wx = item.get("wechat_username")
            role = item.get("sender_role")
            sid = item.get("physflow_sender_id")
            job = item.get("job", "tutor")
            if not isinstance(wx, str) or not wx:
                raise ValueError("member wechat_username is required")
            if wx in members:
                raise ValueError("duplicate member wechat_username")
            if role not in {"student", "teacher"}:
                raise ValueError("member sender_role must be student or teacher")
            if not isinstance(sid, str) or not (1 <= len(sid) <= 96):
                raise ValueError("member physflow_sender_id must be 1..96 characters")
            if job not in ALLOWED_JOBS:
                raise ValueError("member job must be tutor, planner or dean")
            members[wx] = Member(wx, role, sid, job)
        students = [member for member in members.values() if member.sender_role == "student"]
        if not students:
            raise ValueError("each group needs at least one student mapping")
        if len({member.physflow_sender_id for member in students}) != 1:
            raise ValueError("all students in a group must map to the same Stage 1 student id")
        if not any(member.sender_role == "teacher" for member in members.values()):
            raise ValueError("each group needs at least one teacher mapping")
        groups.append(GroupConfig(chat, gid, members, labeling, qmark, amark))
    raw_semantic = data.get("semantic")
    semantic = SemanticConfig()
    if raw_semantic is not None:
        if not isinstance(raw_semantic, Mapping):
            raise ValueError("semantic must be an object")
        provider = raw_semantic.get("provider", "off")
        if provider not in {"off", "local"}:
            raise ValueError("semantic.provider must be off or local")
        answer = float(raw_semantic.get("answer_threshold", 0.50))
        uncertain = float(raw_semantic.get("uncertain_threshold", 0.36))
        if not (0.0 <= uncertain <= answer <= 1.0):
            raise ValueError("require 0 <= semantic.uncertain_threshold <= answer_threshold <= 1")
        semantic = SemanticConfig(
            provider=provider, answer_threshold=answer, uncertain_threshold=uncertain,
            python=raw_semantic.get("python"),
            model_path=raw_semantic.get("model_path"),
        )
    display: dict[str, GroupDisplay] = {}
    raw_display = data.get("display", {})
    if raw_display is not None:
        if not isinstance(raw_display, Mapping):
            raise ValueError("display must be an object")
        for gid, item in raw_display.items():
            if gid not in seen_gids or not isinstance(item, Mapping):
                raise ValueError("display keys must be configured groups")
            name = item.get("name")
            student = item.get("student")
            teacher = item.get("teacher")
            if not all(isinstance(v, str) and v for v in (name, student, teacher)):
                raise ValueError("display.name/student/teacher must be non-empty strings")
            display[gid] = GroupDisplay(name, student, teacher)
    return BridgeConfig(source, tuple(groups), semantic, display)


def load_config(path: str | os.PathLike[str]) -> BridgeConfig:
    with open(path, "r", encoding="utf-8") as f:
        return parse_config(json.load(f))


def normalize_message(raw: Mapping[str, Any], group: GroupConfig, cursor: int) -> tuple[dict | None, str]:
    """Convert one WeChatauto message dict into a Stage 1 Event or a skip reason.

    Unknown senders are intentionally excluded from the test ledger. A known
    sender's non-text message becomes ``other`` so the normalized cursor still
    reflects every relevant source message without treating it as a reply.
    """
    sender = raw.get("sender_username")
    member = group.members.get(sender) if isinstance(sender, str) else None
    if member is None:
        return None, "unmapped_sender"
    try:
        local_id = int(raw["local_id"])
        event_ts = int(raw["create_time"])
        if local_id < 0 or event_ts <= 0:
            return None, "invalid_identity_or_time"
    except (KeyError, TypeError, ValueError):
        return None, "invalid_identity_or_time"
    shard = str(raw.get("shard") or "unknown")
    message_id = f"wx:{shard}:{local_id}"[:96]
    raw_type = raw.get("type")
    content = raw.get("content")
    event = "other"
    text: str
    if raw_type == "文本":
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            return None, "empty_text"
        # Some WeChatauto rows prepend "wxid_xxx:\n" to the message body.
        # Strip that transport artifact; it is not part of the chat text.
        prefix = sender + ":"
        if text.startswith(prefix):
            text = text[len(prefix):].lstrip()
            if not text:
                return None, "empty_text"
        if group.labeling == "all_text":
            event = "question" if member.sender_role == "student" else "teacher_reply"
        else:
            if member.sender_role == "student" and text.startswith(group.question_marker):
                event = "question"
                text = text[len(group.question_marker):].lstrip()
            elif member.sender_role == "teacher" and text.startswith(group.reply_marker):
                event = "teacher_reply"
                text = text[len(group.reply_marker):].lstrip()
        if not text:
            text = "[空文本]"
    else:
        # Non-text bubbles are kept as ordered 'other' events, never as replies.
        label = raw_type if isinstance(raw_type, str) and raw_type else "非文本"
        text = f"[{label}]"
    text = text[:2000]
    payload = {
        "source_account": "",
        "group_id": group.group_id,
        "message_id": message_id,
        "cursor": int(cursor),
        "event_ts": event_ts,
        "event": event,
        "text": text,
        "sender_role": member.sender_role,
        "sender_id": member.physflow_sender_id,
        "job": member.job,
    }
    return payload, event


@dataclass
class GroupLedger:
    cursor: int = 0
    events: list[dict] = field(default_factory=list)
    last_sort_seq: int | None = None


class Ledger:
    """Persist normalized events so cursors and digests survive restarts.

    The state file contains normalized chat text. Keep it local and ignored.
    """

    def __init__(self, config: BridgeConfig, path: str | os.PathLike[str] | None = None):
        self.config = config
        self.path = Path(path) if path is not None else None
        self.groups: dict[str, GroupLedger] = {
            group.group_id: GroupLedger() for group in config.groups
        }
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        with self.path.open("r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("version") != 1 or saved.get("source_account") != self.config.source_account:
            raise ValueError("ledger version/source mismatch")
        raw_groups = saved.get("groups")
        if not isinstance(raw_groups, dict):
            raise ValueError("ledger groups missing")
        for gid, raw in raw_groups.items():
            if gid not in self.groups:
                continue
            events = raw.get("events", [])
            cursor = int(raw.get("cursor", 0))
            if not isinstance(events, list) or cursor != len(events):
                raise ValueError(f"ledger cursor mismatch for {gid}")
            for index, event in enumerate(events, start=1):
                if event.get("cursor") != index or event.get("group_id") != gid:
                    raise ValueError(f"ledger is not contiguous for {gid}")
            self.groups[gid] = GroupLedger(
                cursor=cursor, events=events,
                last_sort_seq=None if raw.get("last_sort_seq") is None else int(raw["last_sort_seq"]),
            )

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "source_account": self.config.source_account,
            "groups": {
                gid: {
                    "cursor": state.cursor,
                    "events": state.events,
                    "last_sort_seq": state.last_sort_seq,
                }
                for gid, state in self.groups.items()
            },
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def group(self, group_id: str) -> GroupLedger:
        return self.groups[group_id]


def make_mark(config: BridgeConfig, group: GroupConfig, state: GroupLedger, through_ts: int) -> dict:
    return {
        "source_account": config.source_account,
        "group_id": group.group_id,
        "through_ts": int(through_ts),
        "cursor": state.cursor,
        "digest": digest(state.events),
    }


class PhysFlowError(RuntimeError):
    def __init__(self, status: int, body: Any, path: str):
        super().__init__(f"PhysFlow {path} -> HTTP {status}: {body}")
        self.status = status
        self.body = body


class PhysFlowClient:
    """Small stdlib-only client; loopback only so chat text is not sent remotely."""

    def __init__(self, base_url: str, tokens: Mapping[str, str], timeout: float = 5.0):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("bridge only posts to a loopback HTTP PhysFlow server")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.tokens = dict(tokens)
        self.timeout = timeout

    def request(self, method: str, path: str, payload: Any, role: str) -> Any:
        token = self.tokens.get(role)
        if not token:
            raise ValueError(f"missing {role} token")
        conn = HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read()
            try:
                data = json.loads(raw) if raw else None
            except ValueError:
                data = raw.decode("utf-8", "replace")
            if not 200 <= response.status < 300:
                raise PhysFlowError(response.status, data, path)
            return data
        finally:
            conn.close()

    def heartbeat(self, source_account: str) -> Any:
        return self.request("POST", "/api/wechat/heartbeat",
                            {"source_account": source_account}, "collector")

    def event(self, payload: Mapping[str, Any]) -> Any:
        return self.request("POST", "/api/wechat/webhook", dict(payload), "collector")

    def watermark(self, payload: Mapping[str, Any]) -> Any:
        return self.request("POST", "/api/wechat/watermark", dict(payload), "audit")

    def state(self) -> Any:
        return self.request("GET", "/api/state", None, "admin")


class WeChatSource(Protocol):
    def get_messages(self, user: str, limit: int = 20, offset: int = 0) -> list[dict]: ...
    def get_new_messages(self, user: str, since_seq: int = 0, limit: int = 200) -> list[dict]: ...


def open_questions(events: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Questions since the most recent valid (semantically accepted) first reply."""
    opened: list[Mapping[str, Any]] = []
    for old in events:
        if old.get("event") == "question":
            opened.append(old)
        elif old.get("event") == "teacher_reply":
            opened.clear()
    return opened


class WechatautoBridge:
    """Pull read-only WeChatauto messages and feed the Stage 1 HTTP collector."""

    def __init__(self, config: BridgeConfig, client: PhysFlowClient, ledger: Ledger,
                 clock: Callable[[], float] = time.time, semantic=None):
        self.config = config
        self.client = client
        self.ledger = ledger
        self.clock = clock
        self.skipped: dict[str, int] = {}
        self.sent = 0
        self.semantic = semantic
        self.semantic_errors = 0
        self.semantic_counts: dict[str, int] = {
            "answer": 0, "non_answer": 0, "uncertain": 0, "not_applicable": 0,
        }

    def now(self) -> int:
        return int(self.clock())

    def _submit(self, group: GroupConfig, event: dict) -> str:
        state = self.ledger.group(group.group_id)
        if any(old["message_id"] == event["message_id"] for old in state.events):
            return "already_recorded"
        if event.get("event") == "teacher_reply" and self.semantic is not None:
            self._apply_semantic(state, event)
        result = self.client.event(event)
        receipt = result.get("receipt") if isinstance(result, dict) else None
        if receipt not in {"accepted", "duplicate"}:
            raise RuntimeError(f"unexpected webhook receipt: {result}")
        # A duplicate receipt means the prior HTTP response was lost after commit.
        state.events.append(dict(event))
        state.cursor += 1
        self.ledger.save()
        self.sent += 1
        return receipt

    def _apply_semantic(self, state: GroupLedger, event: dict) -> None:
        questions = open_questions(state.events)
        if not questions:
            event["event"] = "teacher_nonanswer"
            event["semantic_label"] = "not_applicable"
            event["semantic_reason"] = "当前无未关闭的学生提问"
            self.semantic_counts["not_applicable"] += 1
            return
        try:
            decision = self.semantic.classify(
                [q["text"] for q in questions], event["text"],
            )
            label = decision.get("label", "uncertain")
            if label not in {"answer", "non_answer", "uncertain"}:
                label = "uncertain"
            event["semantic_label"] = label
            if decision.get("score") is not None:
                event["semantic_score"] = float(decision["score"])
            event["semantic_reason"] = str(decision.get("reason", ""))[:240]
            event["event"] = "teacher_reply" if label == "answer" else "teacher_nonanswer"
            self.semantic_counts[label] += 1
        except Exception:
            # Fail closed: a semantic outage must never let chatter close a round.
            self.semantic_errors += 1
            event["event"] = "teacher_nonanswer"
            event["semantic_label"] = "uncertain"
            event["semantic_reason"] = "语义服务不可用，暂不计首响"
            self.semantic_counts["uncertain"] += 1

    def _mark(self, group: GroupConfig) -> None:
        state = self.ledger.group(group.group_id)
        self.client.watermark(make_mark(self.config, group, state, self.now()))

    def tick(self, db: WeChatSource, *, baseline: bool = False, limit: int = 500) -> int:
        """Heartbeat, pull new DB rows, post them, then publish fresh watermarks.

        ``baseline=True`` on the first call starts at each chat's current
        sort_seq, so only messages arriving after the test begins are sent.
        Otherwise polling starts at sort_seq=0.
        """
        self.client.heartbeat(self.config.source_account)
        total_new = 0
        for group in self.config.groups:
            state = self.ledger.group(group.group_id)
            if state.last_sort_seq is None:
                if baseline:
                    latest = db.get_messages(group.wechat_username, limit=1)
                    state.last_sort_seq = int(latest[0]["sort_seq"]) if latest else 0
                else:
                    state.last_sort_seq = 0
                self.ledger.save()
            raw_messages = db.get_new_messages(
                group.wechat_username, since_seq=state.last_sort_seq, limit=limit,
            )
            for raw in raw_messages:
                seq = int(raw.get("sort_seq", 0))
                if seq <= state.last_sort_seq:
                    continue
                event, reason = normalize_message(raw, group, state.cursor + 1)
                if event is None:
                    self.skipped[reason] = self.skipped.get(reason, 0) + 1
                    state.last_sort_seq = seq
                    self.ledger.save()
                    continue
                event["source_account"] = self.config.source_account
                if event["event_ts"] > self.now():
                    # Keep this row and everything after it for the next tick.
                    break
                self._submit(group, event)
                state.last_sort_seq = seq
                self.ledger.save()
                total_new += 1
            self._mark(group)
        return total_new


def capture(db: WeChatSource, config: BridgeConfig, limit: int = 200,
            since_ts: int | None = None) -> dict:
    """Snapshot recent messages through WeChatauto's get_messages, normalized.

    Capture is a local fixture; it does not mutate PhysFlow or WeChatauto.
    """
    groups: dict[str, Any] = {}
    for group in config.groups:
        raw = list(reversed(db.get_messages(group.wechat_username, limit=limit)))
        events: list[dict] = []
        skipped: dict[str, int] = {}
        for item in raw:
            if since_ts is not None and int(item.get("create_time", 0)) < since_ts:
                continue
            event, reason = normalize_message(item, group, len(events) + 1)
            if event is None:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            event["source_account"] = config.source_account
            events.append(event)
        groups[group.group_id] = {
            "events": events,
            "skipped": skipped,
        }
    return {
        "format": "physflow-wechatauto-capture-v1",
        "captured_at": int(time.time()),
        "source_account": config.source_account,
        "groups": groups,
    }


def _open_live_db(account: str | None = None):
    """Import upstream lazily so offline normalization tests need no WeChat."""
    from wechatauto import WeChatDB
    return WeChatDB(account=account) if account else WeChatDB()


def _print_read_failure(exc: Exception) -> None:
    print("无法读取微信本地数据库（WeChatauto 需要从已登录的 Weixin.exe 只读提取密钥）。", file=sys.stderr)
    print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    print("请确认：微信 4.x 已登录且保持运行；使用 64 位 Python；在有权访问 Weixin.exe 的终端运行"
          "（当前会话若未提升，请由管理员手动运行）。不要发送或提交 keys.json。", file=sys.stderr)


def _config_from_args(args) -> BridgeConfig | None:
    try:
        return load_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"config invalid: {exc}", file=sys.stderr)
        return None


def cmd_check(args) -> int:
    config = _config_from_args(args)
    if config is None:
        return 2
    print(f"config OK: source={config.source_account}, groups={len(config.groups)}")
    return 0


def cmd_capture(args) -> int:
    config = _config_from_args(args)
    if config is None:
        return 2
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"refusing to overwrite {out}; choose another --out or --force", file=sys.stderr)
        return 2
    try:
        db = _open_live_db(args.account)
    except Exception as exc:  # upstream raises RuntimeError/OSError
        _print_read_failure(exc)
        return 3
    shot = capture(db, config, limit=args.limit, since_ts=args.since_ts)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(shot, f, ensure_ascii=False, indent=2)
    for gid, data in shot["groups"].items():
        print(f"{gid}: captured={len(data['events'])} skipped={data['skipped']}")
    print(f"本地夹具已写入 {out}（含聊天文本，禁止提交或外传）")
    return 0


def _keepalive(config: BridgeConfig, client: PhysFlowClient, ledger: Ledger, now: int) -> None:
    client.heartbeat(config.source_account)
    for group in config.groups:
        client.watermark(make_mark(config, group, ledger.group(group.group_id), now))


def cmd_replay(args) -> int:
    """Replay a local capture against an isolated Stage 1 server, faster than real time."""
    from physflow_harness import PhysFlowHarness, VirtualClock

    config = _config_from_args(args)
    if config is None:
        return 2
    try:
        with open(args.capture, "r", encoding="utf-8") as f:
            shot = json.load(f)
        if shot.get("format") != "physflow-wechatauto-capture-v1":
            raise ValueError("unknown capture format")
        if shot.get("source_account") != config.source_account:
            raise ValueError("capture source_account does not match config")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"capture invalid: {exc}", file=sys.stderr)
        return 2
    scheduled: list[tuple[int, int, dict]] = []
    group_order = {group.group_id: i for i, group in enumerate(config.groups)}
    for gid, index in group_order.items():
        events = shot.get("groups", {}).get(gid, {}).get("events", [])
        for expected, event in enumerate(events, start=1):
            if event.get("cursor") != expected or event.get("group_id") != gid:
                print(f"capture cursor invalid for {gid}", file=sys.stderr)
                return 2
            scheduled.append((int(event["event_ts"]), index, dict(event)))
    if not scheduled:
        print("capture contains no mapped events")
        return 0
    scheduled.sort(key=lambda item: (item[0], item[1]))
    clock = VirtualClock(speed=args.speed)
    try:
        with open_semantic_verifier(config.semantic) as semantic, PhysFlowHarness(
                sla_seconds=args.sla, scan_seconds=0.1, clock=clock,
                enable_group_c=any(group.group_id == "C" for group in config.groups)) as harness:
            harness.apply_test_view(config)
            # Start after the roster's binding timestamp (set during app startup).
            base = clock() + 1
            offset = 0
            previous_ts = None
            for original_ts, index, event in scheduled:
                if previous_ts is not None:
                    gap = original_ts - previous_ts
                    offset += min(gap, args.max_gap) if args.max_gap > 0 else gap
                previous_ts = original_ts
                event["event_ts"] = base + offset
            client = PhysFlowClient(harness.url, harness.keys)
            ledger = Ledger(config)
            bridge = WechatautoBridge(config, client, ledger, clock=clock, semantic=semantic)
            if semantic is not None:
                print("语义核对：local BGE-small-zh-v1.5（答案/非答案/灰区）", flush=True)
            keep_interval = max(1, min(5, args.sla))
            _keepalive(config, client, ledger, clock())
            last_keep = clock()
            last_target = base
            for target, index, event in scheduled:
                last_target = event["event_ts"]
                while clock() < last_target:
                    if clock() >= last_keep + keep_interval:
                        _keepalive(config, client, ledger, clock())
                        last_keep = clock()
                    clock.wait_until(min(last_target, last_keep + keep_interval))
                group = config.groups[index]
                state = ledger.group(group.group_id)
                if event["cursor"] != state.cursor + 1:
                    raise RuntimeError("capture cursor out of sequence")
                receipt = bridge._submit(group, event)
                _keepalive(config, client, ledger, clock())
                last_keep = clock()
                print(f"{group.group_id} #{event['cursor']} {event['event']} -> {receipt}")
            tail_until = last_target + args.tail
            while clock() < tail_until:
                if clock() >= last_keep + keep_interval:
                    _keepalive(config, client, ledger, clock())
                    last_keep = clock()
                clock.wait_until(min(tail_until, last_keep + keep_interval))
            # Refresh marks while the real inspector loop gets a turn. A single
            # long sleep would let a fast virtual clock outrun the 20s freshness.
            for _ in range(6):
                _keepalive(config, client, ledger, clock())
                time.sleep(0.05)
            state = client.state()
            first_tasks = [task for task in state["tasks"] if task["kind"] == "first"]
            if args.report:
                report = {
                    "capture": str(Path(args.capture).resolve()),
                    "source_account": config.source_account,
                    "sla_seconds": args.sla,
                    "speed": args.speed,
                    "max_gap_seconds": args.max_gap,
                    "accepted_events": bridge.sent,
                    "capture_skipped": {
                        gid: shot.get("groups", {}).get(gid, {}).get("skipped", {})
                        for gid in group_order
                    },
                    "bridge_skipped": bridge.skipped,
                    "first_tasks": [
                        {key: task.get(key) for key in
                         ("id", "gid", "opening", "status", "late", "due", "evidence")}
                        for task in first_tasks
                    ],
                    "people": [
                        {key: person.get(key) for key in ("gid", "count", "complete")}
                        for person in state["people"]
                    ],
                }
                report_path = Path(args.report)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            for task in state["tasks"]:
                if task["kind"] == "first":
                    print(f"  {task['gid']} {task['status']} late={task['late']} evidence={task['evidence']}")
            if semantic is not None:
                print(f"语义计数：{bridge.semantic_counts} 错误={bridge.semantic_errors}")
            return 0
    except (PhysFlowError, RuntimeError, ValueError) as exc:
        print(f"replay stopped: {exc}", file=sys.stderr)
        return 4


def cmd_live(args) -> int:
    """Run the isolated Stage 1 UI and feed it new messages from a live WeChatDB."""
    from physflow_harness import PhysFlowHarness

    config = _config_from_args(args)
    if config is None:
        return 2
    try:
        db = _open_live_db(args.account)
    except Exception as exc:
        _print_read_failure(exc)
        return 3
    password = os.environ.get("PHYSFLOW_BRIDGE_ADMIN_KEY")
    if not password:
        password = getpass.getpass("设置本次管理员口令（至少 8 位可见 ASCII，不回显）：")
    if len(password) < 8 or not all(33 <= ord(ch) <= 126 for ch in password):
        print("Use at least eight visible ASCII characters", file=sys.stderr)
        return 2
    try:
        with open_semantic_verifier(config.semantic) as semantic, PhysFlowHarness(
                sla_seconds=args.sla, admin_key=password,
                enable_group_c=any(group.group_id == "C" for group in config.groups)) as harness:
            harness.apply_test_view(config)
            client = PhysFlowClient(harness.url, harness.keys)
            ledger = Ledger(config, args.state)
            bridge = WechatautoBridge(config, client, ledger, semantic=semantic)
            print(f"PhysFlow · {harness.url}/ · 仅回环 · Ctrl+C 退出")
            print("只发送本次启动后新到达的消息；首次心跳/水位在首个轮询完成时发送。")
            if semantic is not None:
                print("语义核对已启用：local BGE-small-zh-v1.5（老师文字先判是否针对当前提问回答）", flush=True)
            started = time.monotonic()
            first = True
            try:
                while args.duration <= 0 or time.monotonic() - started < args.duration:
                    try:
                        new = bridge.tick(db, baseline=first)
                        first = False
                        if new:
                            print(f"已采集 {new} 条（累计 {bridge.sent} 条）", flush=True)
                    except PhysFlowError as exc:
                        print(f"PhysFlow 拒绝采集，已停止：{exc}", file=sys.stderr)
                        return 4
                    except Exception as exc:
                        print(f"本轮读取失败，稍后重试：{type(exc).__name__}: {exc}", file=sys.stderr)
                    time.sleep(args.interval)
            except KeyboardInterrupt:
                pass
            print(f"已停止：累计发送 {bridge.sent} 条，跳过 {bridge.skipped}")
            if semantic is not None:
                print(f"语义计数：{bridge.semantic_counts} 错误={bridge.semantic_errors}")
            return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"live test stopped: {exc}", file=sys.stderr)
        return 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(BRIDGE_DIR / "config.json"),
                        help="Local mapping config (never commit real wxids)")
    sub = parser.add_subparsers(dest="command")
    p_check = sub.add_parser("check", help="validate config only")
    p_check.set_defaults(func=cmd_check)
    p_cap = sub.add_parser("capture", help="read recent mapped group messages into a local fixture")
    p_cap.add_argument("--out", required=True, help="local capture JSON (contains chat text; do not commit)")
    p_cap.add_argument("--limit", type=int, default=200, help="recent messages per group")
    p_cap.add_argument("--since-ts", type=int, default=None,
                       help="only include messages with create_time >= this Unix second")
    p_cap.add_argument("--account", default=None, help="WeChat account directory name (default auto)")
    p_cap.add_argument("--force", action="store_true")
    p_cap.set_defaults(func=cmd_capture)
    p_rep = sub.add_parser("replay-capture", help="replay a local capture against isolated Stage 1 HTTP")
    p_rep.add_argument("--capture", required=True)
    p_rep.add_argument("--sla", type=int, default=5)
    p_rep.add_argument("--speed", type=float, default=10.0)
    p_rep.add_argument("--tail", type=int, default=None,
                       help="extra virtual seconds after last event (default sla+2)")
    p_rep.add_argument("--max-gap", type=int, default=0,
                       help="cap idle gap between captured events to N virtual seconds; 0 preserves it")
    p_rep.add_argument("--report", default=None, help="optional local JSON result summary")
    p_rep.set_defaults(func=cmd_replay)
    p_live = sub.add_parser("live", help="run isolated Stage 1 UI and poll live WeChatDB")
    p_live.add_argument("--state", default=str(BRIDGE_DIR / "state" / "live.json"),
                        help="persistent cursor/digest ledger (contains normalized text)")
    p_live.add_argument("--sla", type=int, default=120)
    p_live.add_argument("--interval", type=float, default=2.0)
    p_live.add_argument("--duration", type=float, default=0, help="seconds; 0 means until Ctrl+C")
    p_live.add_argument("--account", default=None, help="WeChat account directory name (default auto)")
    p_live.set_defaults(func=cmd_live)
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        args.func = cmd_check
    if args.command == "replay-capture" and args.tail is None:
        args.tail = args.sla + 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
