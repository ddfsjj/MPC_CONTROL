"""Synthetic commissioning/PLC fixtures; these values are NOT field settings."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from device.control import Control, CHANNELS, tag


def fixture_config():
    c = json.loads((Path(__file__).resolve().parents[1]/"device/control_config.json").read_text(encoding="utf-8"))
    c.update(commissioned=True, hardware_protection_confirmed=True, f4_units_confirmed=True)
    c["pump"].update(start_value=1,stop_value=0,mode="level",feedback_tag="sim_independent_pump",running_value=1,stopped_value=0)
    c["heat_command"].update(mode="pulse",active_value=1,inactive_value=0,pulse_s=0.1)
    c["remote"]["enabled_value"] = 1
    c["channel_permits"] = [{"suffix":"allow_out","expected":1}]
    c["channel_faults"] = [{"suffix":"power_fault","active_value":1}]
    c["feedback"].update(timeout_s=3,current_on_min=0.1,current_off_max=0.01,voltage_off_max=0.1,voltage_tolerance=1)
    c["flow_rules"] = [{"tag":"sim_flow","scale":1,"minimum":5,"hold_s":2}]
    c["protection_limits"] = []
    c["board_temperature_max"] = None
    c["shutdown"].update(step_v=20,hold_s=1,cooldown_min_s=2,cooldown_timeout_s=20,cooldown_tag="sim_temperature",cooldown_max=30)
    c["soft_start"].update(confirmed=True,steps=[{"voltage":50,"hold_s":5},{"voltage":70,"hold_s":0}])
    return c


class FakeRuntime:
    def __init__(self):
        self.data = {"sim_flow":10,"sim_independent_pump":1,"sim_temperature":28}
        self.rows = []; self.fail = set(); self.stale = set()
        for ch in CHANNELS:
            for suffix in ("manual_voltage","manual_current","feedback_voltage","feedback_current","start_signal","stop_signal","power_fault"):
                self.data[tag(ch,suffix)] = 0
            for suffix in ("allow_out","remote_state"): self.data[tag(ch,suffix)] = 1
    def values(self):
        return [{"id":k,"value":v,"quality":"good","timestamp":time.time()*1000,"age_s":99 if k in self.stale else 0} for k,v in self.data.items()]
    def write(self, tags):
        result=[]
        for row in tags:
            self.rows.append(copy.deepcopy(row)); key=row["id"]
            if key not in self.fail: self.data[key]=row["value"]
            result.append({"id":key,"ok":key not in self.fail})
        return result
    def feedback(self):
        for ch in CHANNELS:
            for suffix in ("voltage","current"):
                self.data[tag(ch,"feedback_"+suffix)]=self.data[tag(ch,"manual_"+suffix)]


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.rt=FakeRuntime();self.now=0.;self.cfg=fixture_config()
        self.ctl=Control(self.rt,self.cfg,Path(self.tmp.name)/"state.json",clock=lambda:self.now)
        self.assertTrue(self.ctl.action("permit",{"enabled":True,"physical_switch_confirmed":True})["ok"])
    def tick(self, seconds=0):
        time.sleep(.002)  # distinct acquisition time after the preceding command
        self.now+=seconds;self.ctl.tick()
    def test_default_uncommissioned_blocks_writes(self):
        c=Control(self.rt,state_path=Path(self.tmp.name)/"new.json")
        self.assertFalse(c.action("permit",{"enabled":True,"physical_switch_confirmed":True})["ok"])
        self.assertFalse(c.action("pump_start")["ok"]);self.assertEqual(self.rt.rows,[])
    def test_domains_allow_mpc_plus_heat_but_not_manual_hydraulics(self):
        self.assertTrue(self.ctl.action("claim",{"resource":"hydraulics"},"mpc")["ok"])
        self.assertFalse(self.ctl.write([{"id":"cdu_s7_pump2_write_0","value":55}])["ok"])
        self.assertTrue(self.ctl.action("heat_set",{"voltage":20,"current":2})["ok"])
        self.assertTrue(self.ctl.write([{"id":"cdu_s7_pump2_write_0","value":55}],"mpc")["ok"])
    def test_invalid_batch_is_atomic_before_io(self):
        rows=[{"id":"cdu_s7_eev_2","value":20},{"id":"onekey_shutdown","value":1}]
        self.assertFalse(self.ctl.write(rows)["ok"]);self.assertEqual(self.rt.rows,[])
    def test_24_installed_and_explicit_command_only(self):
        self.assertFalse(self.ctl.action("heat_set",{"channels":["4:1"],"voltage":20})["ok"])
        self.assertFalse(self.ctl.write([{"id":tag("1:1","start_signal"),"value":1}])["ok"])
        self.assertFalse(self.ctl.write([{"id":"cdu_s7_pump2_state","value":1}])["ok"])
    def test_timer_waits_for_all_output_feedback(self):
        self.assertTrue(self.ctl.action("soft_start")["ok"]);self.tick()
        self.assertEqual(self.ctl.sequence["phase"],"feedback")
        self.tick(1);self.assertNotIn("hold_started",self.ctl.sequence)
        self.rt.feedback();self.rt.data[tag("3:8","feedback_current")]=0
        self.tick(1);self.assertEqual(self.ctl.sequence["phase"],"feedback")
        self.rt.feedback();self.tick(.5)
        self.assertEqual(self.ctl.sequence["hold_started"],2.5)
        self.tick(4);self.assertEqual(self.ctl.sequence["step"],0)
    def test_partial_write_trips_and_stops_remaining_channels(self):
        self.rt.fail.add(tag("1:1","manual_voltage"))
        self.assertFalse(self.ctl.action("heat_set",{"voltage":20,"current":2})["ok"])
        self.assertIsNotNone(self.ctl.fault)
        self.assertTrue(any(r["id"]==tag("3:8","stop_signal") for r in self.rt.rows))
        self.assertFalse(any(r["id"]=="cdu_s7_pump2_state" for r in self.rt.rows))
    def test_fault_persists_and_reset_never_reheats(self):
        self.ctl.action("estop");n=len(self.rt.rows)
        reopened=Control(self.rt,self.cfg,self.ctl.path)
        self.assertIsNotNone(reopened.fault)
        self.assertFalse(reopened.action("reset")["ok"])
        reopened.tick();n=len(self.rt.rows)
        time.sleep(.002)
        self.assertTrue(reopened.action("reset")["ok"])
        self.assertFalse(reopened.permit);self.assertEqual(n,len(self.rt.rows))
        self.assertFalse(reopened.action("heat_start")["ok"])
    def test_active_reboot_latches(self):
        self.ctl.action("soft_start")
        reopened=Control(self.rt,self.cfg,self.ctl.path)
        self.assertIsNotNone(reopened.fault);self.assertIsNone(reopened.sequence)
    def test_stale_feedback_trips(self):
        self.ctl.action("soft_start");self.tick()
        self.rt.stale.add(tag("1:1","feedback_current"));self.tick()
        self.assertIn("stale",self.ctl.fault["reason"])
    def test_low_flow_duration_and_latch(self):
        self.ctl.action("soft_start");self.tick();self.rt.feedback();self.tick(.1)
        self.rt.data["sim_flow"]=1;self.tick(.2);self.assertIsNone(self.ctl.fault)
        self.tick(2.01);self.assertIn("low flow",self.ctl.fault["reason"])
    def test_shutdown_never_raises_low_current_voltage(self):
        for ch in CHANNELS:
            self.rt.data[tag(ch,"manual_voltage")]=10
            self.rt.data[tag(ch,"manual_current")]=.2
        self.assertTrue(self.ctl.action("shutdown")["ok"]);self.tick()
        self.assertTrue(all(r["value"]==0 for r in self.rt.rows if "manual_" in r["id"]))
        self.rt.feedback();self.tick();self.tick();self.assertEqual(self.ctl.sequence["phase"],"cooldown")
        self.assertFalse(any(r["id"]=="cdu_s7_pump2_state" for r in self.rt.rows))
        self.tick(2);self.assertEqual(self.ctl.sequence["phase"],"pump_feedback")
        self.rt.data["sim_independent_pump"]=0;self.tick()
        self.assertEqual(self.ctl.last_sequence["status"],"complete")
        self.assertFalse(self.ctl.permit)
    def test_shutdown_preempts_scenario_and_mpc(self):
        self.ctl.action("claim",{"resource":"hydraulics"},"mpc")
        self.ctl.action("soft_start");self.tick()
        self.assertTrue(self.ctl.action("shutdown")["ok"])
        self.assertFalse(self.ctl.write([{"id":"cdu_s7_pump2_write_0","value":55}],"mpc")["ok"])
        self.assertEqual(self.ctl.last_sequence["status"],"cancelled_for_shutdown")
    def test_cancel_does_not_emit_later_start(self):
        self.ctl.action("soft_start");self.tick();self.ctl.action("cancel")
        n=len(self.rt.rows);self.tick(1)
        self.assertFalse(any(r["id"].endswith("start_signal") and r["value"] for r in self.rt.rows[n:]))
    def test_lease_expiry_stops_heat(self):
        self.ctl.action("claim",{"resource":"hydraulics"},"mpc");self.tick(16)
        self.assertIn("lease expired",self.ctl.fault["reason"])
    def test_revoked_mpc_cannot_reacquire_by_write_or_heartbeat(self):
        self.ctl.action("claim",{"resource":"hydraulics"},"mpc")
        self.ctl.action("release",{"resource":"hydraulics"},"mpc")
        self.assertFalse(self.ctl.action("heartbeat",owner="mpc")["ok"])
        self.assertFalse(self.ctl.write([{"id":"cdu_s7_pump2_write_0","value":55}],"mpc")["ok"])
    def test_old_output_snapshot_cannot_start_timer(self):
        self.ctl.action("soft_start");self.tick();self.rt.feedback()
        old_values=self.rt.values
        def stale_time():
            rows=old_values()
            for r in rows:r["timestamp"]=self.ctl.sequence["sent_ms"]-1
            return rows
        self.rt.values=stale_time
        self.tick(1);self.assertEqual(self.ctl.sequence["phase"],"feedback")
    def test_heat_set_and_pump_start_survive_restart_as_latch(self):
        self.ctl.action("heat_set",{"voltage":20,"current":2})
        self.assertIsNotNone(Control(self.rt,self.cfg,self.ctl.path).fault)
        self.ctl.heat_active=False
        self.ctl.action("pump_start")
        self.assertIsNotNone(Control(self.rt,self.cfg,self.ctl.path).fault)


if __name__ == "__main__": unittest.main()
