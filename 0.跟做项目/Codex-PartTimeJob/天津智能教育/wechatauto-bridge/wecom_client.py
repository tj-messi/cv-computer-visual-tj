"""WeCom (企业微信) official application-message sender.

Uses the self-built app API: gettoken + message/send. Credentials stay in local
.env and are never printed or returned by status APIs.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Mapping

HERE = Path(__file__).resolve().parent
ENV_PATH = HERE / ".env"
DEFAULT_API_BASE = "https://qyapi.weixin.qq.com"


def _load_env() -> dict[str, str]:
    try:
        from dotenv import dotenv_values
        raw = dotenv_values(ENV_PATH)
    except Exception:
        raw = {}
    env = {k: (v or "") for k, v in raw.items()}
    for key in ("WECOM_CORP_ID", "WECOM_AGENT_ID", "WECOM_CORP_SECRET", "WECOM_API_BASE"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def _http_json(url: str, payload: dict | None = None, timeout: int = 20) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"WeCom HTTP {exc.code}: {detail}") from exc


class WeComClient:
    def __init__(self, env: Mapping[str, str] | None = None,
                 transport: Callable[..., dict] | None = None):
        self.env = dict(env or _load_env())
        self.transport = transport or _http_json
        self._token = ""
        self._token_expires = 0.0

    @property
    def corp_id(self) -> str:
        return self.env.get("WECOM_CORP_ID", "").strip()

    @property
    def agent_id(self) -> str:
        return self.env.get("WECOM_AGENT_ID", "").strip()

    @property
    def corp_secret(self) -> str:
        return self.env.get("WECOM_CORP_SECRET", "").strip()

    @property
    def api_base(self) -> str:
        return (self.env.get("WECOM_API_BASE") or DEFAULT_API_BASE).rstrip("/")

    def missing(self) -> list[str]:
        out = []
        if not self.corp_id:
            out.append("WECOM_CORP_ID")
        if not self.agent_id:
            out.append("WECOM_AGENT_ID")
        if not self.corp_secret:
            out.append("WECOM_CORP_SECRET")
        return out

    def configured(self) -> bool:
        return not self.missing()

    def status(self) -> dict:
        missing = self.missing()
        return {
            "configured": not missing,
            "mode": "official_app_message",
            "missing": missing,
            "api_base": self.api_base,
            "agent_id_set": bool(self.agent_id),
        }

    def get_token(self, force: bool = False) -> str:
        if not force and self._token and time.time() < self._token_expires:
            return self._token
        if not self.configured():
            raise RuntimeError("WeCom 未配置：缺少 " + ", ".join(self.missing()))
        query = urllib.parse.urlencode({"corpid": self.corp_id, "corpsecret": self.corp_secret})
        data = self.transport(f"{self.api_base}/cgi-bin/gettoken?{query}")
        if int(data.get("errcode", 0)) != 0:
            raise RuntimeError(f"WeCom gettoken 失败：{data.get('errcode')} {data.get('errmsg', '')}")
        token = str(data.get("access_token") or "")
        if not token:
            raise RuntimeError("WeCom gettoken 返回空 access_token")
        self._token = token
        self._token_expires = time.time() + max(60, int(data.get("expires_in", 7200)) - 120)
        return token

    def send_text(self, userid: str, content: str, *, safe: int = 0) -> dict:
        if not userid:
            raise ValueError("WeCom userid 不能为空")
        if not content.strip():
            raise ValueError("消息内容不能为空")
        token = self.get_token()
        url = f"{self.api_base}/cgi-bin/message/send?access_token={urllib.parse.quote(token)}"
        payload = {
            "touser": userid,
            "msgtype": "text",
            "agentid": int(self.agent_id),
            "text": {"content": content},
            "safe": safe,
        }
        data = self.transport(url, payload)
        if int(data.get("errcode", 0)) != 0:
            raise RuntimeError(f"WeCom 发送失败：{data.get('errcode')} {data.get('errmsg', '')}")
        return {
            "errcode": data.get("errcode", 0),
            "errmsg": data.get("errmsg", "ok"),
            "msgid": data.get("msgid", ""),
            "invaliduser": data.get("invaliduser", ""),
        }
