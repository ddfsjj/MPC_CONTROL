"""Operator sessions and loopback-only process credentials; secrets never enter config/logs."""
from __future__ import annotations

import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from http.cookies import SimpleCookie
from urllib.parse import urlparse


class Auth:
    def __init__(self, state_dir, operator_token=None, internal_token=None):
        self.operator_token = operator_token if operator_token is not None else os.environ.get("MPC_OPERATOR_TOKEN", "")
        self.internal_token = internal_token or secrets.token_urlsafe(32)
        os.environ["MPC_INTERNAL_TOKEN"] = self.internal_token
        self.sessions = {}
        self.attempts = {}
        self.lock = threading.RLock()
        state_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(state_dir / "audit.sqlite3"), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS audit(ts REAL, peer TEXT, actor TEXT, action TEXT, detail TEXT)")
        self.db.commit()

    def audit(self, peer, actor, action, detail):
        # Callers pass outcomes, not credentials or entire request bodies.
        with self.lock:
            self.db.execute("INSERT INTO audit VALUES(?,?,?,?,?)", (time.time(), peer, actor, action, json.dumps(detail, ensure_ascii=False)[:4000]))
            self.db.execute("DELETE FROM audit WHERE rowid < (SELECT MAX(rowid)-50000 FROM audit)")
            self.db.commit()

    def recent(self):
        with self.lock:
            return [dict(zip(("timestamp", "peer", "actor", "action", "detail"), r)) for r in self.db.execute("SELECT * FROM audit ORDER BY rowid DESC LIMIT 200")]

    def login(self, token, peer):
        now = time.time()
        with self.lock:
            failures = [x for x in self.attempts.get(peer, []) if now - x < 60]
            self.attempts[peer] = failures
            if len(failures) >= 8:
                raise ValueError("登录尝试过多，请一分钟后重试")
            if len(self.operator_token) < 24 or self.operator_token.startswith("REPLACE_") or not hmac.compare_digest(str(token).encode("utf-8"), self.operator_token.encode("utf-8")):
                failures.append(now)
                self.audit(peer, "anonymous", "login_denied", {})
                raise ValueError("操作口令不正确或服务器尚未配置 MPC_OPERATOR_TOKEN（至少24字符）")
            self.sessions = {k: v for k, v in self.sessions.items() if v > now}
            sid = secrets.token_urlsafe(32)
            self.sessions[sid] = now + 8 * 3600
            self.audit(peer, "operator", "login", {})
            return sid

    def identity(self, headers, peer):
        bearer = headers.get("Authorization", "")
        if peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1") and hmac.compare_digest(bearer.encode("utf-8"), ("Bearer " + self.internal_token).encode("utf-8")):
            return "internal"
        try:
            cookie = SimpleCookie(headers.get("Cookie", ""))
            sid = cookie["mpc_session"].value if "mpc_session" in cookie else ""
            with self.lock:
                if self.sessions.get(sid, 0) > time.time():
                    return "operator"
        except Exception:
            pass
        return "anonymous"

    def logout(self, headers):
        try:
            cookie = SimpleCookie(headers.get("Cookie", ""))
            with self.lock:
                self.sessions.pop(cookie["mpc_session"].value, None)
        except Exception:
            pass

    @staticmethod
    def same_origin(headers):
        origin = headers.get("Origin")
        if origin and urlparse(origin).netloc != headers.get("Host"):
            return False
        return headers.get("Sec-Fetch-Site", "same-origin") not in ("cross-site",)

    def close(self):
        with self.lock:
            self.db.close()
