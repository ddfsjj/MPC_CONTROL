"""No PLC connection: HTTP authorization and local-history integration tests."""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

import requests

from dispatch import server
from dispatch.auth import Auth
from device.http import DeviceAPI
from device.runtime import DeviceRuntime


class CaptureControl:
    owner = None
    def status(self): return {"permit": False, "commissioning_missing": ["pump.mode"], "protection_alive": True, "protection_age_s": 0}
    def write(self, tags, owner): self.owner = owner; return {"ok": True, "success": True}
    def action(self, name, payload=None, owner="manual"):
        self.owner = owner
        return {"ok": True, "success": True, "payload": payload}


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runtime = DeviceRuntime({"mode": "sim"}, Path(self.tmp.name))
        self.runtime.poll_once()
        self.auth = Auth(Path(self.tmp.name), operator_token="test-operator-token-with-32-chars", internal_token="test-internal")
        self.control = CaptureControl()
        from types import SimpleNamespace
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.http.console = SimpleNamespace(auth=self.auth, api=DeviceAPI(self.runtime, self.control, self.auth))
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:" + str(self.http.server_port)
        self.session = requests.Session()

    def tearDown(self):
        self.http.shutdown(); self.thread.join(3); self.http.server_close()
        self.runtime.stop(); self.auth.close(); self.session.close()
        server.AUTH = None; server.DEVICE_API = None
        self.tmp.cleanup()

    def login(self):
        return self.session.post(self.base + "/api/auth/login", json={"token": "test-operator-token-with-32-chars"}, timeout=5)

    def test_localhost_requires_auth_and_get_never_mutates(self):
        self.assertEqual(self.session.post(self.base + "/api/tags/write", json={"tags": []}, timeout=5).status_code, 403)
        self.assertEqual(self.session.get(self.base + "/api/jobs/run?name=load_pattern", timeout=5).status_code, 404)
        self.assertEqual(self.session.get(self.base + "/api/profiles/load?name=x", timeout=5).status_code, 404)

    def test_cookie_operator_cannot_impersonate_mpc(self):
        r = self.login()
        self.assertEqual(r.status_code, 200)
        self.assertIn("HttpOnly", r.headers["Set-Cookie"])
        self.assertIn("SameSite=Strict", r.headers["Set-Cookie"])
        r = self.session.post(self.base + "/api/tags/write", json={"tags": [{"id": "cdu_s7_pump2_write_0", "value": 50}]}, headers={"X-Control-Owner": "mpc"}, timeout=5)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.control.owner, "manual")
        r = self.session.post(self.base + "/api/device/action", json={"action": "claim"}, timeout=5)
        self.assertEqual(r.status_code, 400)

    def test_cross_origin_rejected_and_internal_payload_preserved(self):
        self.login()
        r = self.session.post(self.base + "/api/tags/write", json={"tags": []}, headers={"Origin": "https://other.example"}, timeout=5)
        self.assertEqual(r.status_code, 403)
        r = requests.post(self.base + "/api/device/action", json={"action": "claim", "payload": {"resource": "hydraulics"}}, headers={"Authorization": "Bearer test-internal", "X-Control-Owner": "mpc"}, timeout=5)
        self.assertEqual(r.json()["payload"], {"resource": "hydraulics"})
        self.assertEqual(self.control.owner, "mpc")

    def test_metadata_values_and_history_compatibility(self):
        j = self.session.get(self.base + "/api/tags", timeout=5).json()
        self.assertTrue(j["success"])
        self.assertEqual(j["data"], j["tags"])
        j = self.session.get(self.base + "/api/tags/values", params={"tag_ids": "cdu_s7_t_8"}, timeout=5).json()
        self.assertEqual(j["data"][0]["quality"], 192)
        q = {"tag_ids": "cdu_s7_t_8", "from_ts": int(time.time()*1000)-60000, "to_ts": int(time.time()*1000)+1, "interval_ms": 0}
        j = self.session.get(self.base + "/api/history/query", params=q, timeout=5).json()
        self.assertTrue(j["success"])
        self.assertFalse(j["empty"])
        self.assertIn("qual", j["data"][0]["points"][0])
        csv = self.session.get(self.base + "/api/history/export", params=q, timeout=5).text
        self.assertIn("truncated", csv)
        self.assertIn("cdu_s7_t_8", csv)

    def test_missing_operator_secret_is_readonly(self):
        self.auth.operator_token = ""
        self.assertEqual(self.login().status_code, 403)

    def test_protection_heartbeat_blocks_start_but_allows_stop(self):
        self.login()
        self.control.status = lambda: {"protection_alive": False, "protection_age_s": 10}
        r = self.session.post(self.base + "/api/device/action", json={"action": "pump_start"}, timeout=5)
        self.assertEqual(r.status_code, 400)
        r = self.session.post(self.base + "/api/device/action", json={"action": "estop"}, timeout=5)
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__": unittest.main()
