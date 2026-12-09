"""One process owns all commands. Feedback is never inferred from command echoes.

Commissioning parameters intentionally default to null. A simulated transport does
not bypass commissioning: tests supply their own explicitly synthetic parameters.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = tuple(f"{g}:{c}" for g in (1, 2, 3) for c in range(1, 9))


class ControlError(RuntimeError):
    pass


def tag(channel, suffix):
    g, c = channel.split(":")
    return f"power_s7_g{g}_c{c}_{suffix}"


class Control:
    def __init__(self, runtime, config=None, state_path=None, clock=time.monotonic):
        self.runtime = runtime
        self.config = copy.deepcopy(config if config is not None else json.loads(
            (ROOT / "device/control_config.json").read_text(encoding="utf-8")))
        self.path = Path(state_path or ROOT / "data/control_state.json")
        self.clock = clock
        self.lock = threading.RLock()
        self.exit = threading.Event()
        self.thread = None
        self.last_tick = None
        self.permit = False  # never restore permission or control after reboot
        self.owners = {}
        self.low_since = {}
        self.pulses = []
        self.sequence = None
        self.last_sequence = None
        self.pending_feedback = None
        self.fault = None
        self.last_stop = None
        self.stop_retry_at = 0
        self.heat_active = False
        self.pump_active = False
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.fault = saved.get("fault")
            if saved.get("active"):
                self.fault = self.fault or {"reason":"service restarted with active control; inspect output before reset", "time":time.time()}
        except FileNotFoundError:
            pass
        except Exception as exc:
            self.fault = {"reason":f"cannot read safety latch: {exc}", "time":time.time()}

    def _persist(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"fault":self.fault,"active":bool(self.heat_active or self.pump_active or self.sequence or self.owners)}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        if os.name != "nt":
            fd = os.open(str(self.path.parent),os.O_RDONLY)
            try: os.fsync(fd)
            finally: os.close(fd)

    def missing(self):
        c = self.config
        missing = []
        for key in ("commissioned", "hardware_protection_confirmed", "f4_units_confirmed"):
            if not c.get(key): missing.append(key)
        fields = {"pump":("start_value","stop_value","mode","feedback_tag","running_value","stopped_value"),
                  "heat_command":("mode","active_value","inactive_value"),
                  "remote":("enabled_value",),
                  "feedback":("timeout_s","current_on_min","current_off_max","voltage_off_max","voltage_tolerance")}
        for group, keys in fields.items():
            for key in keys:
                if c.get(group, {}).get(key) is None: missing.append(f"{group}.{key}")
        for group in ("pump", "heat_command"):
            cmd = c.get(group, {})
            if cmd.get("mode") not in ("pulse", "level"):
                missing.append(f"{group}.mode(pulse/level)")
            if cmd.get("mode") == "pulse" and (cmd.get("pulse_s") is None or not 0 < cmd["pulse_s"] <= 2):
                missing.append(f"{group}.pulse_s(0..2]")
        if c.get("pump", {}).get("mode") == "pulse" and c["pump"].get("reset_value") is None:
            missing.append("pump.reset_value")
        if c.get("pump", {}).get("feedback_tag") in (c.get("pump", {}).get("command_tag"), "cdu_s7_pump2_read_0", "cdu_s7_pump2_write_0"):
            missing.append("pump.independent_feedback_required")
        catalog = getattr(self.runtime,"catalog",{})
        fb = catalog.get(c.get("pump",{}).get("feedback_tag"))
        if fb:
            address = lambda r: tuple(r.get(k) for k in ("device","db","offset","bit","type"))
            if any(address(fb)==address(catalog.get(k,{})) for k in (c.get("pump",{}).get("command_tag"),"cdu_s7_pump2_write_0")):
                missing.append("pump.feedback_address_is_command_alias")
        if not c.get("flow_rules"): missing.append("flow_rules")
        for i, rule in enumerate(c.get("flow_rules", [])):
            for key in ("minimum","hold_s","scale"):
                if rule.get(key) is None: missing.append(f"flow_rules[{i}].{key}")
        for group, key in (("channel_permits","expected"),("channel_faults","active_value")):
            for rule in c.get(group,[]):
                if rule.get(key) is None: missing.append(f"{group}.{rule['suffix']}.{key}")
        for group, keys in (("feedback",("timeout_s","current_on_min","current_off_max","voltage_off_max","voltage_tolerance")),
                            ("limits",("voltage_max","current_max")),
                            ("soft_start",("resistance_ohm","current_margin"))):
            for key in keys:
                v = c.get(group,{}).get(key)
                if v is not None and (not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 or (key in ("timeout_s","voltage_max","current_max","resistance_ohm","current_margin") and v==0)):
                    missing.append(f"{group}.{key}(invalid)")
        for group in ("pump","heat_command"):
            spec = c.get(group,{})
            a,b = ("start_value","stop_value") if group=="pump" else ("active_value","inactive_value")
            if spec.get(a) is not None and spec.get(a)==spec.get(b): missing.append(f"{group}.commands_must_differ")
        for i, rule in enumerate(c.get("flow_rules",[])):
            for key in ("minimum","hold_s","scale"):
                v=rule.get(key)
                if v is not None and (not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 or (key=="scale" and v==0)):
                    missing.append(f"flow_rules[{i}].{key}(invalid)")
        return missing

    def _snapshot(self):
        return {r["id"]:r for r in self.runtime.values()}

    def _value(self, values, key):
        r = values.get(key, {})
        age = r.get("age_s")
        if age is None:
            ts = r.get("timestamp", 0)
            if isinstance(ts, (int,float)):
                age = time.time() - ts / (1000 if ts > 1e11 else 1)
            else: age = math.inf
        value = r.get("value")
        if r.get("quality") not in ("good", "GOOD", 192, "192") or age > self.config.get("stale_s",3) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ControlError(f"missing/stale/bad signal: {key}")
        return float(value)

    def _ready(self, values, heating=False):
        missing = self.missing()
        if missing: raise ControlError("commissioning incomplete: " + ", ".join(missing))
        if self.fault: raise ControlError("fault latched; reset after investigation")
        if not self.permit: raise ControlError("operator physical-switch/remote permission not granted")
        if heating:
            p = self.config["pump"]
            if self._value(values,p["feedback_tag"]) != p["running_value"]: raise ControlError("independent pump running feedback absent")
            for rule in self.config["flow_rules"]:
                if self._value(values,rule["tag"]) * rule["scale"] < rule["minimum"]:
                    raise ControlError("flow below heating permit: " + rule["tag"])
            self._limits_check(values)

    def _limits_check(self, values):
        for rule in self.config.get("protection_limits",[]):
            v = self._value(values,rule["tag"])
            if (rule.get("min") is not None and v < rule["min"]) or (rule.get("max") is not None and v > rule["max"]):
                raise ControlError("protection limit: " + rule["tag"])
        limit = self.config.get("board_temperature_max")
        if limit is not None:
            for ch in CHANNELS:
                for n in range(1,5):
                    if self._value(values,tag(ch,f"t_temperature_{n}")) > limit:
                        raise ControlError("board overtemperature: " + ch)

    def _channels(self, payload):
        channels = payload.get("channels", list(CHANNELS))
        if not channels or any(ch not in CHANNELS for ch in channels): raise ControlError("only installed channels 1:1..3:8 may be operated")
        return list(dict.fromkeys(channels))

    def _own(self, resource, owner):
        record = self.owners.get(resource)
        if record and record["owner"] != owner: raise ControlError(f"{resource} owned by {record['owner']}")
        self.owners[resource] = {"owner":owner,"expires":self.clock()+self.config.get("lease_s",15)}

    def _raw(self, tags, trip=True):
        result = self.runtime.write(tags)
        failed = [r for r in result if not r.get("ok")]
        if len(result) != len(tags) or failed:
            if trip: self._trip("partial/failed write: " + str(failed))
            raise ControlError("device write incomplete: " + str(failed))
        return result

    def write(self, tags, owner="manual"):
        with self.lock:
            try:
                self._write(tags,owner)
                return {"ok":True,"success":True,"data":[{"id":t["id"],"ok":True} for t in tags]}
            except (ControlError,ValueError,TypeError) as exc:
                return {"ok":False,"success":False,"error":str(exc),"message":str(exc)}

    def _write(self, tags, owner):
        values = self._snapshot()
        self._ready(values)
        resources = set()
        heating = False
        normalized = []
        heat_channels = set()
        for row in tags:
            key, value = row["id"], float(row["value"])
            if not math.isfinite(value): raise ControlError("non-finite write")
            match = next(((ch,suffix) for ch in CHANNELS for suffix in ("manual_voltage","manual_current") if key == tag(ch,suffix)),None)
            if match:
                maximum = self.config["limits"]["voltage_max" if match[1] == "manual_voltage" else "current_max"]
                if not 0 <= value <= maximum: raise ControlError("heat setting outside configured limits: " + key)
                resources.add("heat")
                heating |= value > 0
                heat_channels.add(match[0])
            elif key in self.config.get("limits",{}) and isinstance(self.config["limits"][key],list):
                lo, hi = self.config["limits"][key]
                if not lo <= value <= hi: raise ControlError("actuator setting outside limits: " + key)
                resources.add("hydraulics")
            else: raise ControlError("command unavailable through generic write: " + key)
            normalized.append({"id":key,"value":value})
        # Validate all tags and ownership BEFORE emitting any command.
        incoming = {r["id"]:r["value"] for r in normalized}
        for ch in heat_channels:
            for kind in ("voltage","current"):
                key=tag(ch,"manual_"+kind)
                effective=incoming[key] if key in incoming else self._value(values,key)
                if not 0<=effective<=self.config["limits"][kind+"_max"]:
                    raise ControlError("companion heat setting is outside limits; set V and I together: " + key)
        for resource in resources:
            record = self.owners.get(resource)
            if record and record["owner"] != owner: raise ControlError(resource + " owned by " + record["owner"])
            if owner != "manual" and not record: raise ControlError(resource + " lease absent; claim before writing")
        if heating:
            self._ready(values,heating=True)
            self._check_remote(values,CHANNELS)
        for resource in resources:
            if owner != "manual": self._own(resource,owner)
        if heating: self.heat_active = True
        self._persist()  # durable active intent before a device command
        self._raw(normalized)

    def _command(self, key, value, spec, reset):
        self._raw([{"id":key,"value":value}])
        if spec["mode"] == "pulse":
            self.pulses.append((self.clock()+spec["pulse_s"],key,reset))

    def _heat_command(self, channels, start):
        spec = self.config["heat_command"]
        if any(spec.get(k) is None for k in ("mode","active_value","inactive_value")):
            raise ControlError("heat START/STOP semantics unconfigured")
        suffix, opposite = ("start_signal","stop_signal") if start else ("stop_signal","start_signal")
        for ch in channels:
            self._raw([{"id":tag(ch,opposite),"value":spec["inactive_value"]}])
            self._command(tag(ch,suffix),spec["active_value"],spec,spec["inactive_value"])

    def _after(self, values, keys, sent_ms):
        if sent_ms is None: return True
        return all(isinstance(values.get(key,{}).get("timestamp"),(int,float)) and values[key]["timestamp"] > sent_ms for key in keys)

    def _off(self, values, channels=CHANNELS, sent_ms=None):
        c = self.config["feedback"]
        if c.get("current_off_max") is None or c.get("voltage_off_max") is None: return False
        if not self._after(values,[tag(ch,s) for ch in channels for s in ("feedback_current","feedback_voltage")],sent_ms): return False
        try:
            return all(abs(self._value(values,tag(ch,"feedback_current"))) <= c["current_off_max"] and
                       abs(self._value(values,tag(ch,"feedback_voltage"))) <= c["voltage_off_max"] for ch in channels)
        except ControlError: return False

    def _trip(self, reason):
        # Persist first. Loss of network/power cannot be repaired via the same link.
        self.fault = self.fault or {"reason":reason,"time":time.time()}
        self.permit = False
        self.owners.clear()
        if self.sequence:
            self.last_sequence = dict(self.sequence,status="fault",reason=reason)
        self.sequence = None
        self.pending_feedback = None
        self.pulses.clear()  # no old START edge may be emitted later
        errors = []
        try: self._persist()
        except OSError as exc: errors.append("cannot persist safety latch: " + str(exc))
        spec = self.config.get("heat_command",{})
        # Continue across individual failures: one broken channel must not skip the rest.
        for ch in CHANNELS:
            rows = []
            if all(spec.get(k) is not None for k in ("mode","active_value","inactive_value")):
                rows.extend([{"id":tag(ch,"start_signal"),"value":spec["inactive_value"]},
                             {"id":tag(ch,"stop_signal"),"value":spec["active_value"]}])
                if spec["mode"] == "pulse" and spec.get("pulse_s") is not None:
                    self.pulses.append((self.clock()+spec["pulse_s"],tag(ch,"stop_signal"),spec["inactive_value"]))
            for suffix in ("manual_voltage","manual_current"):
                rows.append({"id":tag(ch,suffix),"value":0})
            for row in rows:
                try: self._raw([row],trip=False)
                except Exception as exc: errors.append(str(exc))
        for key, value in self.config.get("fallback",{}).items():
            if value is None: continue
            try: self._raw([{"id":key,"value":value}],trip=False)
            except Exception as exc: errors.append(str(exc))
        self.last_stop = {"requested_at":time.time(),"sent_ms":time.time()*1000,"write_errors":errors,"feedback_confirmed":False,
                          "hardware_boundary":"PLC/hardware protection required when communication or RK power is lost"}
        self.stop_retry_at = self.clock()+2

    def action(self, name, payload=None, owner="manual"):
        with self.lock:
            try:
                self._action(name,payload or {},owner)
                return {"ok":True,"success":True,"state":self.status()}
            except (ControlError,ValueError,TypeError,KeyError) as exc:
                return {"ok":False,"success":False,"error":str(exc),"message":str(exc)}

    def _action(self, name, payload, owner):
        values = self._snapshot()
        if name in ("estop","fault_stop"):
            self._trip(payload.get("reason","operator emergency heat stop")); return
        if name == "reset":
            if self.fault and not self.last_stop: raise ControlError("wait for safety thread to issue and verify STOP before reset")
            if not self._off(values,sent_ms=self.last_stop["sent_ms"] if self.last_stop else None): raise ControlError("all 24 post-STOP actual output feedbacks must confirm off before reset")
            self._limits_check(values)
            self.fault = None; self.heat_active = False; self.pump_active = False; self.last_stop = None; self.permit = False
            self._persist(); return
        if name == "permit":
            if payload.get("enabled"):
                if self.fault: raise ControlError("fault latched")
                if self.missing(): raise ControlError("commissioning incomplete: " + ", ".join(self.missing()))
                if not payload.get("physical_switch_confirmed"): raise ControlError("physical switch confirmation required")
                self.permit = True
            elif self.heat_active or self.sequence: self._trip("operator permission withdrawn")
            else: self.permit = False
            return
        if name == "heartbeat":
            if not any(record["owner"] == owner for record in self.owners.values()): raise ControlError("controller lease revoked or absent")
            for resource, record in list(self.owners.items()):
                if record["owner"] == owner: self._own(resource,owner)
            return
        if name == "release":
            resource = payload.get("resource","hydraulics")
            if self.owners.get(resource,{}).get("owner") == owner: self.owners.pop(resource)
            self._persist(); return
        if name == "cancel":
            if self.sequence: self._trip("operator cancelled active heating sequence")
            return
        if name == "heat_stop":
            if self.sequence and self.sequence["name"] == "shutdown":
                self._trip("manual heat STOP interrupted normal shutdown; cooling pump retained"); return
            channels = self._channels(payload)
            self._heat_command(channels,False)
            self._raw([{"id":tag(ch,s),"value":0} for ch in channels for s in ("manual_voltage","manual_current")])
            if self.sequence:
                self.last_sequence = dict(self.sequence,status="cancelled")
                self.sequence = None
                self.owners.pop("heat",None)
            self.pending_feedback = {"kind":"off","channels":channels,"sent_ms":time.time()*1000,"deadline":self.clock()+float(self.config["feedback"]["timeout_s"])}
            return
        self._ready(values)
        if name == "claim":
            resource = payload.get("resource","hydraulics")
            if resource not in ("hydraulics","heat"): raise ControlError("unknown resource")
            if resource == "hydraulics": self._ready(values,heating=True)
            self._own(resource,owner); self._persist(); return
        if name in ("setpoint","write"):
            self._write(payload["tags"],owner); return
        if name in ("pump_start","pump_stop"):
            if name == "pump_stop":
                self._start_sequence("shutdown",payload,owner,values); return
            self._own("hydraulics",owner)
            p = self.config["pump"]
            self.pump_active = True; self._persist()
            self._command(p["command_tag"],p["start_value"],p,p.get("reset_value"))
            self.pending_feedback = {"kind":"pump_on","sent_ms":time.time()*1000,"deadline":self.clock()+self.config["feedback"]["timeout_s"]}
            if owner == "manual": self.owners.pop("hydraulics",None)
            return
        if name == "heat_set":
            channels = self._channels(payload)
            rows = [{"id":tag(ch,"manual_"+key),"value":payload[key]} for ch in channels for key in ("voltage","current") if key in payload]
            if not rows: raise ControlError("voltage/current required")
            self._write(rows,owner); return
        if name == "heat_start":
            self._ready(values,heating=True)
            channels = self._channels(payload)
            self._check_remote(values,channels)
            if self.owners.get("heat",{}).get("owner",owner) != owner: raise ControlError("heat owned by another controller")
            targets = {ch:self._value(values,tag(ch,"manual_voltage")) for ch in channels}
            currents = {ch:self._value(values,tag(ch,"manual_current")) for ch in channels}
            if any(not 0<v<=self.config["limits"]["voltage_max"] for v in targets.values()): raise ControlError("START requires voltage within configured positive limits")
            if any(not 0<v<=self.config["limits"]["current_max"] for v in currents.values()): raise ControlError("START requires current within configured positive limits")
            self.heat_active = True; self._persist()
            self._heat_command(channels,True)
            self.pending_feedback = {"kind":"on","targets":targets,"sent_ms":time.time()*1000,"deadline":self.clock()+self.config["feedback"]["timeout_s"]}
            return
        if name in ("soft_start","scenario","shutdown"):
            self._start_sequence(name,payload,owner,values); return
        raise ControlError("unknown action: " + name)

    def _check_remote(self, values, channels):
        r = self.config["remote"]
        for ch in channels:
            if self._value(values,tag(ch,r.get("suffix","remote_state"))) != r["enabled_value"]:
                raise ControlError("channel not in remote mode: " + ch)
            for rule in self.config.get("channel_permits",[]):
                if self._value(values,tag(ch,rule["suffix"])) != rule["expected"]:
                    raise ControlError("channel output permit absent: " + ch + "/" + rule["suffix"])
            for rule in self.config.get("channel_faults",[]):
                if self._value(values,tag(ch,rule["suffix"])) == rule["active_value"]:
                    raise ControlError("physical PLC channel fault: " + ch + "/" + rule["suffix"])

    def _start_sequence(self, name, payload, owner, values):
        if self.sequence and name != "shutdown": raise ControlError("a sequence is already running; cancel or shutdown first")
        if name == "shutdown":
            cfg = self.config["shutdown"]
            if any(cfg.get(k) is None for k in ("step_v","hold_s","cooldown_min_s","cooldown_timeout_s","cooldown_max")):
                raise ControlError("shutdown ramp/cooldown parameters unconfigured")
            if any(not isinstance(cfg[k],(int,float)) or not math.isfinite(cfg[k]) or cfg[k]<0 for k in ("step_v","hold_s","cooldown_min_s","cooldown_timeout_s")):
                raise ControlError("shutdown timing/ramp configuration invalid")
            if cfg["cooldown_timeout_s"] <= cfg["cooldown_min_s"]: raise ControlError("cooldown timeout must exceed minimum cooling time")
            if not math.isfinite(cfg["step_v"]) or cfg["step_v"] <= 0: raise ControlError("shutdown.step_v must be positive")
            settings = {ch:self._value(values,tag(ch,"manual_voltage")) for ch in CHANNELS}
            measured = {ch:self._value(values,tag(ch,"feedback_voltage")) for ch in CHANNELS}
            if any(not 0<=v<=self.config["limits"]["voltage_max"] for v in [*settings.values(),*measured.values()]):
                self._trip("abnormal current voltage prevents shutdown ramp"); return
            current = {ch:min(settings[ch],measured[ch]) for ch in CHANNELS}
            count = math.ceil(max(current.values())/cfg["step_v"])
            if count>1000: raise ControlError("shutdown step size produces more than 1000 steps")
            steps = []
            for _ in range(count):
                current = {ch:max(0,v-cfg["step_v"]) for ch,v in current.items()}
                steps.append({"targets":dict(current),"hold_s":cfg["hold_s"] if max(current.values()) > 0 else 0})
            if not steps: steps = [{"targets":current,"hold_s":0}]
            if self.sequence: self.last_sequence = dict(self.sequence,status="cancelled_for_shutdown")
            self.owners.clear()  # atomically revoke MPC and heat leases before ramp
        else:
            self._ready(values,heating=True)
            self._check_remote(values,CHANNELS)
            if name == "soft_start":
                if not self.config["soft_start"].get("confirmed"): raise ControlError("soft_start profile needs field confirmation")
                raw = self.config["soft_start"]["steps"]
                steps = [{"targets":{ch:s["voltage"] for ch in CHANNELS},"hold_s":s["hold_s"]} for s in raw]
            else:
                raw = payload.get("steps",[])
                if not raw or len(raw)>2000: raise ControlError("scenario requires 1..2000 steps")
                steps = [{"targets":{ch:float(s["voltages"][ch.split(":")[0]]) for ch in CHANNELS},"hold_s":float(s["hold_s"])} for s in raw]
            for s in steps:
                if s["hold_s"]<0 or not math.isfinite(s["hold_s"]) or any(not math.isfinite(v) or not 0<=v<=self.config["limits"]["voltage_max"] for v in s["targets"].values()):
                    raise ControlError("invalid scenario step")
        self._own("heat","sequence")
        if name == "shutdown": self._own("hydraulics","sequence")
        self.pending_feedback = None
        self.sequence = {"name":name,"status":"running","phase":"apply","step":0,"steps":steps,"started":self.clock()}
        self.heat_active = True; self._persist()

    def _on(self, values, targets, sent_ms=None):
        c = self.config["feedback"]
        if not self._after(values,[tag(ch,s) for ch in targets for s in ("feedback_current","feedback_voltage")],sent_ms): return False
        try:
            return all((self._value(values,tag(ch,"feedback_current")) >= c["current_on_min"] and
                        abs(self._value(values,tag(ch,"feedback_voltage"))-v) <= c["voltage_tolerance"]) if v > 0 else
                       (abs(self._value(values,tag(ch,"feedback_current"))) <= c["current_off_max"] and
                        abs(self._value(values,tag(ch,"feedback_voltage"))) <= c["voltage_off_max"]) for ch,v in targets.items())
        except ControlError: return False

    def _sequence_tick(self, values, now):
        s = self.sequence
        for resource, record in list(self.owners.items()):
            if record["owner"] == "sequence": self._own(resource,"sequence")
        phase = s["phase"]
        if phase == "apply":
            targets = s["steps"][s["step"]]["targets"]
            profile = self.config["soft_start"]
            rows = []
            for ch,v in targets.items():
                current = round(v/profile["resistance_ohm"]*profile["current_margin"],1)
                if s["name"] == "shutdown": current = min(current,self._value(values,tag(ch,"manual_current")))
                rows += [{"id":tag(ch,"manual_voltage"),"value":v},{"id":tag(ch,"manual_current"),"value":current}]
            self._write(rows,"sequence")
            if s["step"] == 0 and s["name"] != "shutdown": self._heat_command(list(CHANNELS),True)
            if max(targets.values()) == 0: self._heat_command(list(CHANNELS),False)
            s.update(phase="feedback",sent_ms=time.time()*1000,deadline=now+self.config["feedback"]["timeout_s"])
        elif phase == "feedback":
            if self._on(values,s["steps"][s["step"]]["targets"],s["sent_ms"]):
                # Timer starts only AFTER all installed outputs actually respond.
                s.update(phase="hold",hold_started=now)
            elif now >= s["deadline"]: self._trip("sequence output feedback timeout")
        elif phase == "hold":
            if not self._on(values,s["steps"][s["step"]]["targets"]):
                raise ControlError("output feedback lost during timed hold")
            if now-s["hold_started"] >= s["steps"][s["step"]]["hold_s"]:
                if s["step"]+1 < len(s["steps"]): s.update(phase="apply",step=s["step"]+1)
                elif s["name"] == "shutdown":
                    self._heat_command(list(CHANNELS),False)
                    s.update(phase="cooldown",cooldown_started=now)
                else: self._finish_sequence()
        elif phase == "cooldown":
            cfg = self.config["shutdown"]
            if not self._off(values): self._trip("output became active during cooldown"); return
            elapsed = now-s["cooldown_started"]
            if elapsed >= cfg["cooldown_timeout_s"]: self._trip("cooldown timeout; pump retained"); return
            if elapsed >= cfg["cooldown_min_s"] and self._value(values,cfg["cooldown_tag"]) <= cfg["cooldown_max"]:
                p = self.config["pump"]
                self._command(p["command_tag"],p["stop_value"],p,p.get("reset_value"))
                s.update(phase="pump_feedback",sent_ms=time.time()*1000,deadline=now+self.config["feedback"]["timeout_s"])
        elif phase == "pump_feedback":
            p = self.config["pump"]
            if self._after(values,[p["feedback_tag"]],s["sent_ms"]) and self._value(values,p["feedback_tag"]) == p["stopped_value"]:
                self.heat_active = False; self.pump_active = False; self.permit = False; self._finish_sequence()
            elif now>=s["deadline"]: self._trip("pump stop feedback timeout")

    def _finish_sequence(self):
        self.last_sequence = dict(self.sequence,status="complete")
        self.sequence = None
        self.owners = {k:v for k,v in self.owners.items() if v["owner"] != "sequence"}
        self._persist()

    def tick(self):
        with self.lock:
            try:
                now = self.clock(); values = self._snapshot()
                for due,key,value in list(self.pulses):
                    if now >= due:
                        try:
                            self._raw([{"id":key,"value":value}],trip=False)
                            self.pulses.remove((due,key,value))
                        except Exception:
                            self.pulses.remove((due,key,value))
                            self.pulses.append((now+2,key,value))
                            if not self.fault: raise
                if self.fault:
                    if self.last_stop is None: self._trip(self.fault["reason"])
                    self.last_stop["feedback_confirmed"] = self._off(values,sent_ms=self.last_stop["sent_ms"])
                    if not self.last_stop["feedback_confirmed"] and now >= self.stop_retry_at:
                        self._trip(self.fault["reason"])
                    return
                for resource, record in list(self.owners.items()):
                    if record["owner"] != "sequence" and now >= record["expires"]:
                        self._trip(resource+" controller lease expired"); return
                # Detect heat left on by PLC/external operator even without an RK sequence.
                feedback_on = any(isinstance(values.get(tag(ch,"feedback_"+kind),{}).get("value"),(int,float)) and
                                  abs(values[tag(ch,"feedback_"+kind)]["value"]) > (self.config["feedback"].get(kind+"_off_max") or 0)
                                  for ch in CHANNELS for kind in ("current","voltage"))
                active = self.heat_active or self.sequence or feedback_on
                if active:
                    if not self.permit: self._trip("output present without operator permission"); return
                    self._limits_check(values)
                    self._check_remote(values,CHANNELS)
                    # Stale/missing feedback is a fault, never an implicit zero.
                    for ch in CHANNELS:
                        self._value(values,tag(ch,"feedback_current")); self._value(values,tag(ch,"feedback_voltage"))
                    cooling = self.sequence and self.sequence["phase"] == "pump_feedback"
                    if not cooling:
                        p = self.config["pump"]
                        if self._value(values,p["feedback_tag"]) != p["running_value"]: raise ControlError("pump running feedback lost")
                    for rule in self.config["flow_rules"]:
                        if cooling: break
                        if self._value(values,rule["tag"]) * rule["scale"] < rule["minimum"]:
                            self.low_since.setdefault(rule["tag"],now)
                            if now-self.low_since[rule["tag"]] >= rule["hold_s"]: raise ControlError("sustained low flow: " + rule["tag"])
                        else: self.low_since.pop(rule["tag"],None)
                if self.pending_feedback:
                    p = self.pending_feedback
                    if p["kind"] == "on": complete = self._on(values,p["targets"],p["sent_ms"])
                    elif p["kind"] == "off": complete = self._off(values,p["channels"],p["sent_ms"])
                    else: complete = self._after(values,[self.config["pump"]["feedback_tag"]],p["sent_ms"]) and self._value(values,self.config["pump"]["feedback_tag"]) == self.config["pump"]["running_value"]
                    if complete:
                        if p["kind"] == "off" and self._off(values): self.heat_active = False; self._persist()
                        self.pending_feedback = None
                    elif now >= p["deadline"]: raise ControlError("command feedback timeout")
                if self.sequence: self._sequence_tick(values,now)
            except Exception as exc:
                if not self.fault: self._trip(str(exc))
            finally:
                self.last_tick = time.monotonic()

    def status(self):
        with self.lock:
            def brief(s):
                return {k:v for k,v in s.items() if k != "steps"} if s else None
            return {"permit":self.permit,"fault":self.fault,"heat_active":self.heat_active,
                    "protection_alive":bool(self.thread and self.thread.is_alive()),
                    "protection_age_s":None if self.last_tick is None else max(0,time.monotonic()-self.last_tick),
                    "owners":copy.deepcopy(self.owners),"sequence":brief(self.sequence),"last_sequence":brief(self.last_sequence),
                    "pending_feedback":self.pending_feedback,"last_stop":self.last_stop,
                    "commissioning_missing":self.missing(),"channels":list(CHANNELS)}

    def start(self):
        if self.thread and self.thread.is_alive(): return
        self.exit.clear()
        def run():
            while not self.exit.wait(0.2): self.tick()
        self.thread = threading.Thread(target=run,name="heat-protection",daemon=True)
        self.thread.start()

    def close(self):
        self.exit.set()
        if self.thread: self.thread.join(timeout=5)
        with self.lock:
            if self.heat_active or self.pump_active or self.sequence or self.owners: self._trip("service stopping")
            self._persist()

    stop = close
