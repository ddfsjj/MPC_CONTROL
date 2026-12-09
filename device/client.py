"""Clients always use the local arbiter, never an external PLC gateway."""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def base_url():
    url = os.environ.get("PLATFORM_GATEWAY")
    if not url:
        import yaml
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
        url = (cfg.get("gateway") or {}).get("base_url", "http://127.0.0.1:8766")
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.username or parsed.password or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("Device clients must use the local arbitration HTTP service")
    return url.rstrip("/")


def headers(owner="manual"):
    token = os.environ.get("MPC_INTERNAL_TOKEN", "")
    result = {"Content-Type": "application/json", "X-Control-Owner": owner}
    if token: result["Authorization"] = "Bearer " + token
    return result


def _post(path, body, owner):
    req = Request(base_url() + path, data=json.dumps(body, allow_nan=False).encode("utf-8"), headers=headers(owner), method="POST")
    with urlopen(req, timeout=15) as response:
        result = json.load(response)
    if not result.get("ok", result.get("success", False)):
        raise RuntimeError(result.get("error") or result.get("message") or str(result))
    return result


def action(name, payload=None, owner="manual"):
    return _post("/api/device/action", {"action": name, "payload": payload or {}}, owner)


def write_values(values, owner="manual"):
    tags = [{"id": k, "value": v} for k, v in values.items()] if isinstance(values, dict) else values
    result = _post("/api/tags/write", {"tags": tags}, owner)
    rows = result.get("results") or result.get("data") or []
    if isinstance(rows, list) and any(not r.get("ok", True) for r in rows): raise RuntimeError(str(rows))
    return result
