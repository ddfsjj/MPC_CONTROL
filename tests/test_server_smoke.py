"""Boot the actual console against simulation; no PLC or public network access."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import requests


class ServerSmokeTests(unittest.TestCase):
    def test_boot_is_readonly_and_no_device_auto_start(self):
        root = Path(__file__).resolve().parent.parent
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, MPC_STATE_DIR=tmp, PLATFORM_PORT=str(port), PLATFORM_GATEWAY=base,
                       PLATFORM_NO_BROWSER="1", MPC_OPERATOR_TOKEN="smoke-operator-secret-32-characters", PYTHONUTF8="1")
            # This smoke must never be run against a config set to real S7.
            import yaml
            cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
            if cfg.get("device", {}).get("mode", "sim") != "sim":
                self.skipTest("server smoke only permitted with explicit sim config")
            with (Path(tmp) / "server.log").open("w+", encoding="utf-8") as log:
                child = subprocess.Popen([sys.executable, "-X", "utf8", "dispatch/server.py"], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    for _ in range(80):
                        if child.poll() is not None:
                            log.seek(0); self.fail(log.read())
                        try:
                            state = requests.get(base + "/api/device/state", timeout=1).json()
                            if state["control"].get("protection_age_s") is not None: break
                            time.sleep(.1)
                        except requests.RequestException:
                            time.sleep(.1)
                    else:
                        self.fail("server did not start")
                    self.assertEqual(state["mode"], "sim")
                    self.assertFalse(state["control"]["permit"])
                    self.assertFalse(state["control"]["heat_active"])
                    self.assertIsNone(state["control"]["sequence"])
                    self.assertFalse(state["control"]["owners"])
                    self.assertTrue(state["control"]["commissioning_missing"])
                    self.assertEqual(requests.post(base + "/api/device/action", json={"action": "pump_start"}, timeout=5).status_code, 403)
                    session = requests.Session()
                    self.assertEqual(session.post(base + "/api/auth/login", json={"token": env["MPC_OPERATOR_TOKEN"]}, timeout=5).status_code, 200)
                    r = session.post(base + "/api/device/action", json={"action": "permit", "payload": {"enabled": True, "physical_switch_confirmed": True}}, timeout=5)
                    self.assertEqual(r.status_code, 409)
                    self.assertIn("commissioning", r.json()["error"])
                    self.assertEqual(session.get(base + "/", timeout=5).status_code, 200)
                    # Exercise the real V4 child, CSV/state production and continuous stop.
                    started=session.post(base+"/api/start",json={"mode":"dry","minutes":0},timeout=5)
                    self.assertEqual(started.status_code,200,started.text)
                    for _ in range(150):
                        m=session.get(base+"/api/state",timeout=5).json()
                        if m["state"].get("running"): break
                        if m["exit_code"] is not None:
                            self.fail((Path(tmp)/"logs/console.log").read_text(encoding="utf8"))
                        time.sleep(.1)
                    else: self.fail("V4 child produced no running state")
                    self.assertEqual(session.post(base+"/api/start",json={"mode":"dry"},timeout=5).status_code,409)
                    self.assertEqual(session.post(base+"/api/stop",json={},timeout=5).status_code,200)
                    for _ in range(100):
                        m=session.get(base+"/api/state",timeout=5).json()
                        if not m["running"]: break
                        time.sleep(.1)
                    self.assertFalse(m["running"])
                    self.assertEqual(m["exit_code"],0,(Path(tmp)/"logs/console.log").read_text(encoding="utf8"))
                    self.assertTrue(list((Path(tmp)/"logs").glob("*.csv")))
                    session.close()
                finally:
                    if os.name == "nt":
                        # Windows venv python.exe may launch a base interpreter.
                        # Terminate only this test's known process tree.
                        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    else:
                        child.terminate()
                    try: child.wait(timeout=10)
                    except subprocess.TimeoutExpired: child.kill(); child.wait()
                    time.sleep(.25)  # Windows closes the descendant's SQLite handles asynchronously.


if __name__ == "__main__": unittest.main()
