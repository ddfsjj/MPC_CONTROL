"""Independent regressions from review of command and failure paths.

All fixtures are synthetic; no transport or real PLC is involved.
"""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from device.control import CHANNELS, Control, tag
from test_control import FakeRuntime, fixture_config


class IndependentControlReview(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rt = FakeRuntime()
        self.cfg = fixture_config()
        self.now = 0
        self.ctl = Control(self.rt, self.cfg, Path(self.temp.name) / "latch.json", clock=lambda: self.now)
        self.assertTrue(self.ctl.action("permit", {"enabled": True, "physical_switch_confirmed": True})["ok"])

    def tick(self, seconds=0):
        self.now += seconds
        time.sleep(.002)
        self.ctl.tick()

    def test_start_rejects_plc_residual_voltage_over_limit(self):
        self.rt.data[tag("1:1", "manual_voltage")] = 140
        self.rt.data[tag("1:1", "manual_current")] = 2
        result = self.ctl.action("heat_start", {"channels": ["1:1"]})
        self.assertFalse(result["ok"])
        self.assertFalse(any(r["id"].endswith("start_signal") and r["value"] for r in self.rt.rows))

    def test_start_rejects_plc_residual_current_over_limit(self):
        self.rt.data[tag("1:1", "manual_voltage")] = 50
        self.rt.data[tag("1:1", "manual_current")] = 99
        result = self.ctl.action("heat_start", {"channels": ["1:1"]})
        self.assertFalse(result["ok"])
        self.assertFalse(any(r["id"].endswith("start_signal") and r["value"] for r in self.rt.rows))

    def test_heat_stop_releases_cancelled_shutdown_ownership(self):
        self.assertTrue(self.ctl.action("shutdown")["ok"])
        self.assertTrue(self.ctl.action("heat_stop")["ok"])
        self.assertIsNone(self.ctl.sequence)
        self.assertFalse(any(r["owner"] == "sequence" for r in self.ctl.owners.values()))

    def test_shutdown_supersedes_previous_start_feedback(self):
        self.rt.data[tag("1:1", "manual_voltage")] = 50
        self.rt.data[tag("1:1", "manual_current")] = 2
        self.assertTrue(self.ctl.action("heat_start", {"channels": ["1:1"]})["ok"])
        self.assertEqual(self.ctl.pending_feedback["kind"], "on")
        self.assertTrue(self.ctl.action("shutdown")["ok"])
        self.assertIsNone(self.ctl.pending_feedback)

    def test_latch_disk_failure_does_not_skip_emergency_output_commands(self):
        with patch.object(self.ctl, "_persist", side_effect=OSError("synthetic disk full")):
            try:
                self.ctl.action("estop")
            except OSError:
                pass  # Output attempts matter even if API reports storage failure.
        self.assertIsNotNone(self.ctl.fault)
        for channel in CHANNELS:
            self.assertTrue(any(r["id"] == tag(channel, "stop_signal") and r["value"] == 1 for r in self.rt.rows))

    def test_restored_link_retries_unconfirmed_emergency_stop(self):
        for channel in CHANNELS:
            self.rt.data[tag(channel, "manual_voltage")] = 50
            self.rt.data[tag(channel, "manual_current")] = 2
            for suffix in ("start_signal", "stop_signal", "manual_voltage", "manual_current"):
                self.rt.fail.add(tag(channel, suffix))
        self.rt.feedback()
        self.ctl.action("estop")
        count = len(self.rt.rows)
        self.assertTrue(self.ctl.last_stop["write_errors"])
        self.rt.fail.clear()
        self.tick(5)
        self.assertTrue(any(r["id"].endswith("stop_signal") and r["value"] == 1 for r in self.rt.rows[count:]))
        self.assertFalse(self.ctl.permit)

    def test_large_negative_output_feedback_is_not_off(self):
        for channel in CHANNELS:
            self.rt.data[tag(channel, "feedback_current")] = -5
            self.rt.data[tag(channel, "feedback_voltage")] = -50
        self.assertFalse(self.ctl._off(self.ctl._snapshot()))
        self.assertFalse(self.ctl._on(self.ctl._snapshot(), {ch: 0 for ch in CHANNELS}))
        self.assertFalse(self.ctl.action("reset")["ok"])

    def test_cold_start_detects_voltage_even_without_load_current(self):
        self.ctl.permit = False
        self.ctl.heat_active = False
        self.rt.data[tag("1:1", "feedback_voltage")] = 100
        self.rt.data[tag("1:1", "feedback_current")] = 0
        self.tick()
        self.assertIsNotNone(self.ctl.fault)
        self.assertTrue(any(r["id"] == tag("1:1", "stop_signal") and r["value"] == 1 for r in self.rt.rows))


if __name__ == "__main__": unittest.main()
