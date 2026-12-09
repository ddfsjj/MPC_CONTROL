"""HTTP adapter for the single in-process device runtime and control authority."""
from __future__ import annotations

import csv
import io
import time
from urllib.parse import parse_qs, urlparse


class DeviceAPI:
    def __init__(self, runtime, control, auth):
        self.runtime, self.control, self.auth = runtime, control, auth

    def handle(self, h, method, path, body=None):
        u = urlparse(path)
        p = u.path
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        body = body or {}
        try:
            if method == "GET" and p == "/api/tags":
                rows = self.runtime.metadata()
                h._json(dict(ok=True, success=True, data=rows, tags=rows, n=len(rows)))
            elif method == "GET" and p == "/api/tags/values":
                h._json(dict(ok=True, success=True, data=self.runtime.values(q["tag_ids"].split(",") if q.get("tag_ids") else None)))
            elif method == "GET" and p in ("/api/history/query", "/api/history/export"):
                ids = [x for x in q.get("tag_ids", "").split(",") if x]
                if not ids or len(ids) > 128:
                    raise ValueError("请选择1至128个历史点位")
                start, end = int(q.get("from_ts", 0)), int(q.get("to_ts", time.time() * 1000))
                if start >= end:
                    raise ValueError("历史开始时间必须早于结束时间")
                rows = self.runtime.history.query(ids, start, end, int(q.get("interval_ms", 0)))
                if p.endswith("export"):
                    if any(row.get("truncated") for row in rows):
                        h._json(dict(ok=False, error="导出超过返回条数限制，请缩短时间范围或增加采样间隔后重试"), 409)
                        return True
                    stream = io.StringIO(newline="")
                    writer = csv.DictWriter(stream, fieldnames=["tag_id", "timestamp", "value", "quality", "truncated"], extrasaction="ignore")
                    writer.writeheader()
                    for row in rows:
                        for point in row.get("points", []):
                            writer.writerow(dict(tag_id=row["tag_id"], timestamp=point["ts"], value=point.get("val"), quality=point.get("qual"), truncated=row.get("truncated", False)))
                    h._send(200, stream.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8")
                else:
                    h._json(dict(ok=True, success=True, data=rows, empty=not any(r.get("points") for r in rows), source="rk-local", note="没有样本即没有历史；断档和坏质量不填补"))
            elif method == "GET" and p == "/api/device/state":
                h._json(dict(ok=True, control=self.control.status(), values=self.runtime.values(), mode=self.runtime.config.get("mode", "sim"), acquisition=self.runtime.status()))
            elif method == "GET" and p == "/api/device/audit":
                if h._identity() == "anonymous":
                    h._deny()
                else:
                    h._json(dict(ok=True, data=self.auth.recent()))
            elif method == "POST" and p in ("/api/tags/write", "/api/device/action"):
                actor = h._identity()
                if actor == "anonymous":
                    h._deny()
                    return True
                owner = h.headers.get("X-Control-Owner", "manual") if actor == "internal" else "manual"
                protection = self.control.status()
                age = protection.get("protection_age_s")
                stop_action = body.get("action") in ("estop", "fault_stop", "heat_stop", "cancel", "release") or (
                    body.get("action") == "permit" and not (body.get("payload") or body).get("enabled"))
                if not stop_action and (not protection.get("protection_alive") or age is None or age > 3):
                    raise ValueError("持续保护线程未就绪或心跳超时，已禁止设备操作；停热请求仍可提交")
                if p == "/api/tags/write":
                    if not isinstance(body.get("tags"), list) or not 1 <= len(body["tags"]) <= 256:
                        raise ValueError("写入必须包含 1 至 256 个点位")
                    result = self.control.write(body.get("tags", []), owner=owner)
                else:
                    action = str(body.get("action", ""))
                    if actor != "internal" and action in ("claim", "release", "heartbeat"):
                        raise ValueError("控制权租约仅由服务内部管理")
                    result = self.control.action(action, body.get("payload") or {k: v for k, v in body.items() if k != "action"}, owner=owner)
                self.auth.audit(h.client_address[0], actor + ":" + owner, body.get("action", "write"), result)
                h._json(result, 200 if result.get("ok", True) else 409)
            else:
                return False
        except (ValueError, KeyError, TypeError) as exc:
            h._json(dict(ok=False, error=str(exc), msg=str(exc)), 400)
        except Exception as exc:
            self.auth.audit(h.client_address[0], h._identity(), p, {"error": str(exc)})
            h._json(dict(ok=False, error=str(exc), msg=str(exc)), 409)
        return True
