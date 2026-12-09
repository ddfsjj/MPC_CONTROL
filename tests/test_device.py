"""Offline transport/history acceptance: never opens a socket."""
import json
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from pathlib import Path

from device.catalog import ROOT, compile_catalog, load_catalog
from device.history import History
from device.runtime import DeviceRuntime
from device.transport import MemoryClient, PLCTransport, decode, encode


class CatalogTests(unittest.TestCase):
    def test_manifest_reproducible_and_not_inferred(self):
        actual = compile_catalog(ROOT / "tags_export_1794795032444.xlsx")
        saved = json.loads((ROOT / "device/tags.json").read_text(encoding="utf-8"))
        self.assertEqual(actual, saved)
        self.assertEqual(len(actual["channels"]), 24)
        tags = load_catalog()
        self.assertEqual((tags["cdu_s7_pump2_state"]["db"], tags["cdu_s7_pump2_state"]["offset"]), (10, 276))
        self.assertEqual(tags["power_s7_g1_c1_feedback_current"]["db"], 1)
        self.assertEqual(tags["power_s7_g3_c8_feedback_current"]["db"], 137)
        self.assertNotIn("db", tags["onekey_shutdown"])
        self.assertFalse(tags["power_s7_g4_c1_start_signal"]["installed"])


class TransportTests(unittest.TestCase):
    def test_reconnect_backoff_does_not_extend_and_recovers(self):
        mem = MemoryClient()
        bus = PLCTransport("offline", client=mem, reconnect_s=2)
        tag = dict(id="b", type="bool", db=70, offset=22, bit=0)
        mem.online = False
        with patch("device.transport.time.monotonic", return_value=10):
            with self.assertRaises(ConnectionError): bus.write(tag, True)
        mem.online = True
        with patch("device.transport.time.monotonic", return_value=11):
            with self.assertRaises(ConnectionError): bus.write(tag, True)
        self.assertEqual(bus.retry_after, 12)
        with patch("device.transport.time.monotonic", return_value=12.1):
            self.assertTrue(bus.write(tag, True))

    def test_bit_write_preserves_neighbors_and_big_endian(self):
        mem = MemoryClient()
        bus = PLCTransport("offline", client=mem)
        tag = dict(id="b", type="bool", db=70, offset=22, bit=0)
        mem.db_write(70, 22, bytes([0b10101010]))
        bus.write(tag, True)
        self.assertEqual(mem.db_read(70, 22, 1), bytes([0b10101011]))
        bus.write(tag, False)
        self.assertEqual(mem.db_read(70, 22, 1), bytes([0b10101010]))
        real = dict(type="real", scale=1)
        self.assertEqual(encode(real, 1), b"\x3f\x80\x00\x00")
        self.assertEqual(decode(dict(type="dint"), b"\xff\xff\xff\xfe"), -2)
        with self.assertRaises(ValueError): encode(tag, 2)
        with self.assertRaises(ValueError): encode(real, float("nan"))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runtime = DeviceRuntime({"mode": "sim", "stale_s": .02, "history": {"min_free_mb": 0}}, self.tmp.name)

    def tearDown(self):
        self.runtime.stop()
        self.tmp.cleanup()

    def test_partial_failure_virtual_uninstalled_and_stale(self):
        runtime = self.runtime
        runtime.poll_once()
        a = "power_s7_g1_c1_manual_voltage"
        b = "power_s7_g1_c2_manual_voltage"
        tag = runtime.catalog[b]
        runtime.transports[tag["device"]].client.fail_writes.add((tag["db"], tag["offset"]))
        results = runtime.write([dict(id=a, value=25), dict(id=b, value=30), dict(id="onekey_shutdown", value=1), dict(id="power_s7_g4_c1_start_signal", value=1)])
        self.assertTrue(results[0]["ok"])
        self.assertFalse(results[1]["ok"])
        self.assertTrue(results[1]["state_unknown"])
        self.assertFalse(results[2]["ok"])
        self.assertFalse(results[3]["ok"])
        time.sleep(.03)
        row = runtime.values(["cdu_s7_t_8"])[0]
        self.assertEqual(row["quality"], 0)
        self.assertIsNone(row["value"])

    def test_output_feedback_requires_start_and_stop_clears_it(self):
        runtime = self.runtime
        prefix = "power_s7_g1_c1_"
        runtime.write([dict(id=prefix + "manual_voltage", value=50), dict(id=prefix + "manual_current", value=4)])
        runtime.poll_once()
        self.assertEqual(runtime.values([prefix + "feedback_voltage"])[0]["value"], 0)
        runtime.write([dict(id=prefix + "start_signal", value=1)])
        runtime.poll_once()
        self.assertEqual(runtime.values([prefix + "feedback_voltage"])[0]["value"], 50)
        runtime.write([dict(id=prefix + "stop_signal", value=1)])
        runtime.poll_once()
        self.assertEqual(runtime.values([prefix + "feedback_current"])[0]["value"], 0)

    def test_real_runtime_default_never_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = DeviceRuntime({"mode": "s7"}, folder)
            result = runtime.write([dict(id="cdu_s7_pump2_state", value=1)])
            self.assertFalse(result[0]["ok"])
            self.assertTrue(all(t.client is None for t in runtime.transports.values()))
            runtime.stop()

    def test_disconnect_marks_bad_and_records_quality(self):
        runtime = self.runtime
        runtime.poll_once()
        runtime.transports["192.168.5.10"].client.online = False
        runtime.poll_once()
        row = runtime.values(["cdu_s7_t_8"])[0]
        self.assertEqual(row["quality"], 0)
        self.assertIsNone(row["value"])
        points = runtime.history.query([row["id"]], 0, int(time.time()*1000)+1)[0]["points"]
        self.assertEqual(points[-1]["qual"], 0)

    def test_single_owner_and_background_collection(self):
        self.runtime.start()
        with self.assertRaises(RuntimeError):
            other = DeviceRuntime({"mode": "sim"}, self.tmp.name)
            try: other.start()
            finally: other.stop()
        time.sleep(.08)
        self.assertTrue(self.runtime.history.status()["count"] > 0)

    def test_slow_cdu_does_not_starve_power_acquisition(self):
        runtime = self.runtime
        runtime.poll_s = .02
        runtime.stale_s = 1
        release = threading.Event()
        entered = threading.Event()
        original = runtime.transports["192.168.5.10"].read
        def slow_read(tags):
            entered.set()
            release.wait(1)
            return original(tags)
        runtime.transports["192.168.5.10"].read = slow_read
        try:
            runtime.start()
            self.assertTrue(entered.wait(.5))
            deadline = time.monotonic() + .5
            while time.monotonic() < deadline:
                if runtime.values(["power_s7_g1_c1_remote_state"])[0]["quality"] == 192: break
                time.sleep(.01)
            self.assertEqual(runtime.values(["power_s7_g1_c1_remote_state"])[0]["quality"], 192)
            self.assertIsNone(runtime.values(["cdu_s7_t_8"])[0]["value"])
        finally:
            release.set()


class HistoryTests(unittest.TestCase):
    def test_empty_bad_samples_retention_and_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            h = History(path, retention_days=1, min_free_mb=0)
            self.assertEqual(h.query(["t"], 0, 99999)[0]["points"], [])
            for ts, value, quality in [(1000, 1, 192), (1100, None, 0), (3100, 3, 192)]:
                h.append([dict(id="t", value=value, quality=quality, timestamp=ts)], ts)
            rows = h.query(["t"], 0, 5000, 1000)[0]["points"]
            self.assertEqual([r["ts"] for r in rows], [1000, 3000])
            self.assertIsNone(rows[0]["val"])
            self.assertEqual(rows[0]["qual"], 0)
            self.assertTrue(h.query(["t"], 0, 5000, limit=1)[0]["truncated"])
            self.assertIn("quality", h.export_csv(["t"], 0, 5000))
            h.close()
            h = History(path, retention_days=1, min_free_mb=0)
            self.assertEqual(h.status()["count"], 3)
            h.prune(86400000 + 2000)
            self.assertEqual(h.status()["count"], 1)
            h.close()


if __name__ == "__main__": unittest.main()
