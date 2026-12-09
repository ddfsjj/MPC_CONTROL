"""One owning process continuously acquires both PLCs and records local history."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from device.catalog import ROOT, load_catalog
from device.history import History
from device.transport import MemoryClient, PLCTransport


class DeviceRuntime:
    def __init__(self, config=None, state_dir=None):
        self.config = dict(config or {})
        self.mode = self.config.get("mode", "sim")
        if self.mode not in ("sim", "s7"): raise ValueError("device.mode must be sim or s7")
        self.state_dir = Path(state_dir or ROOT / "runtime")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.catalog = load_catalog(self.config.get("catalog"))
        self.poll_s = float(self.config.get("poll_s", 1.0))
        self.stale_s = float(self.config.get("stale_s", 3.0))
        if self.poll_s <= 0 or self.stale_s <= 0: raise ValueError("Invalid poll/freshness periods")
        self.cache = {}
        self.cache_lock = threading.RLock()
        self.write_lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.sampler_threads = []
        self.transports = {}
        self.groups = {}
        self.last_error = None
        self._closed = False
        self._lease = None
        self._last_success = {}
        for tag in self.catalog.values():
            if tag["protocol"] != "s7" or not tag["installed"]: continue
            key = tag["device"]
            self.groups.setdefault(key, []).append(tag)
            if key not in self.transports:
                self.transports[key] = PLCTransport(key, tag["rack"], tag["slot"],
                    client=MemoryClient() if self.mode == "sim" else None,
                    timeout_ms=int(self.config.get("timeout_ms", 1500)),
                    reconnect_s=float(self.config.get("reconnect_s", 2.0)))
        hist = self.config.get("history") or {}
        self.history = History(self.state_dir / ("history-sim.sqlite3" if self.mode == "sim" else "history.sqlite3"),
            retention_days=hist.get("retention_days", 7), max_mb=hist.get("max_mb", 512), min_free_mb=hist.get("min_free_mb", 128))
        if self.mode == "sim": self._seed_simulation()

    def _seed_simulation(self):
        # These are simulated fixtures only, never commissioning defaults.
        for tag in self.catalog.values():
            if tag["protocol"] != "s7" or not tag["installed"]: continue
            tag_id = tag["id"]
            value = 0
            if tag_id.startswith("cdu_s7_t_") or "_t_temperature_" in tag_id: value = 28
            elif tag_id.startswith("cdu_s7_p_"): value = 180
            elif tag_id.startswith("cdu_s7_flow_"): value = 10
            elif tag_id.endswith(("_remote_state", "_allow_out")): value = 1
            # Synthetic V4 operating-point fixture, never copied into field parameters.
            value = {"cdu_s7_p_3":366., "cdu_s7_p_4":160., "cdu_s7_p_7":150.,
                     "cdu_s7_p_8":180., "cdu_s7_t_8":27., "cdu_s7_t_9":25.,
                     "cdu_s7_t_10":29., "cdu_s7_flow_4":4.,
                     "cdu_s7_pump2_write_0":60., "cdu_s7_eev_2":10.,
                     "tag_1785493045407":60.}.get(tag_id,value)
            self.transports[tag["device"]].write(tag, value)

    def _acquire_lease(self):
        # OS advisory lock is released on crash; file remains for diagnosis.
        lease = open(self.state_dir / "device-owner.lock", "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                lease.seek(0)
                if not lease.read(1): lease.write(b"0"); lease.flush()
                lease.seek(0)
                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, IOError):
            lease.close()
            raise RuntimeError("Another device runtime already owns this state directory")
        self._lease = lease

    def start(self):
        if self.thread and self.thread.is_alive(): return
        if self._closed: raise RuntimeError("Runtime is closed")
        self._acquire_lease()
        self.stop_event.clear()
        self.sampler_threads = [threading.Thread(target=self._sample_loop, args=(key,), name="plc-"+key, daemon=True) for key in self.groups]
        for sampler in self.sampler_threads: sampler.start()
        self.thread = threading.Thread(target=self._run, name="device-historian", daemon=True)
        self.thread.start()

    def _sample_loop(self, key):
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._sample_group(key)
            except Exception as exc:
                self.last_error = str(exc)
            self.stop_event.wait(max(0.01, self.poll_s - (time.monotonic() - t0)))

    def _run(self):
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._record_history()
            except Exception as exc:
                self.last_error = str(exc)
            self.stop_event.wait(max(0.01, self.poll_s - (time.monotonic() - t0)))

    def poll_once(self):
        for key in self.groups: self._sample_group(key)
        self._record_history()

    def _sample_group(self, key):
        # Use scan START, so a command interleaved with a multi-DB scan cannot
        # turn a pre-command observation into apparently post-command feedback.
        now = int(time.time() * 1000)
        monotonic = time.monotonic()
        values = self.transports[key].read(self.groups[key])
        with self.cache_lock:
            for tag_id, (value, error) in values.items():
                if not error: self._last_success[tag_id] = monotonic
                self.cache[tag_id] = dict(id=tag_id, value=value, quality=0 if error else 192,
                    timestamp=now, error=error, simulated=self.mode == "sim")

    def _record_history(self):
        # Acquisition continues even if history storage fails; visible error is retained.
        try:
            self.history.append([r for r in self.values() if self.catalog[r["id"]]["protocol"] == "s7" and self.catalog[r["id"]]["installed"]])
            self.last_error = None
        except Exception as exc:
            self.last_error = f"History: {exc}"

    def metadata(self):
        return [dict(t) for t in self.catalog.values()]

    def values(self, tag_ids=None):
        if isinstance(tag_ids, str): tag_ids = [t for t in tag_ids.split(",") if t]
        ids = list(self.catalog) if tag_ids is None else list(tag_ids)
        now = time.monotonic()
        result = []
        with self.cache_lock:
            for tag_id in ids:
                tag = self.catalog.get(tag_id)
                row = dict(self.cache.get(tag_id, dict(id=tag_id, value=None, quality=0, timestamp=None, simulated=self.mode == "sim")))
                row["age_s"] = max(0, now - self._last_success[tag_id]) if tag_id in self._last_success else None
                if not tag: row["error"] = "Unknown tag"
                elif not tag["installed"]: row["error"] = "Not installed"
                elif tag["protocol"] != "s7": row["error"] = "External/virtual definition; no device address or evaluator"
                elif row["age_s"] is None or row["age_s"] > self.stale_s:
                    row.update(value=None, quality=0, error="Stale or not yet acquired")
                result.append(row)
        return result

    def write(self, tags):
        """Low-level API for Control only. Results distinguish rejected vs uncertain writes."""
        results = []
        with self.write_lock:
            for item in tags:
                tag_id = item.get("id")
                tag = self.catalog.get(tag_id)
                error = None
                if not tag: error = "Unknown tag"
                elif tag["protocol"] != "s7": error = "Virtual/external point cannot be written to a PLC"
                elif not tag["installed"]: error = "Channel not installed"
                elif tag["readOnly"]: error = "Point is read-only"
                elif self.mode == "s7" and self.config.get("write_enabled") is not True: error = "Real PLC writes are disabled"
                elif self.mode == "s7" and self._lease is None: error = "Device ownership has not been acquired"
                if error:
                    results.append(dict(id=tag_id, ok=False, error=error, state_unknown=False))
                    continue
                try:
                    value = self.transports[tag["device"]].write(tag, item["value"])
                    if self.mode == "sim": self._simulate_output(tag, value)
                    # Command echo is not substituted for actuator feedback. Next scan observes it.
                    results.append(dict(id=tag_id, ok=True, value=value, feedback_kind="command_readback"))
                except Exception as exc:
                    with self.cache_lock:
                        self.cache[tag_id] = dict(id=tag_id, value=None, quality=0, timestamp=int(time.time()*1000), error=str(exc))
                    results.append(dict(id=tag_id, ok=False, error=str(exc), state_unknown=True))
        return results

    def _simulate_output(self, tag, value):
        if "tray" not in tag: return
        prefix = f"power_s7_g{tag['tray']}_c{tag['channel']}_"
        transport = self.transports[tag["device"]]
        def read(field):
            return transport.read([self.catalog[prefix + field]])[prefix + field][0]
        def put(field, value):
            transport.write(self.catalog[prefix + field], value)
        if tag["field"] == "start_signal" and value:
            put("start_now", 1)
        if tag["field"] == "stop_signal" and value:
            put("start_now", 0)
        running = read("start_now")
        put("feedback_voltage", read("manual_voltage") if running else 0)
        put("feedback_current", read("manual_current") if running else 0)
        put("zero_output", int(not running))

    def status(self):
        return dict(mode=self.mode, simulated=self.mode == "sim", write_enabled=self.mode == "sim" or bool(self.config.get("write_enabled")),
                    error=self.last_error, history=self.history.status(), acquisition_alive=bool(self.thread and self.thread.is_alive()))

    def stop(self):
        if self._closed: return
        self.stop_event.set()
        if self.thread: self.thread.join(timeout=15)
        if self.thread and self.thread.is_alive(): raise RuntimeError("Acquisition did not stop within timeout")
        for sampler in self.sampler_threads: sampler.join(timeout=5)
        if any(sampler.is_alive() for sampler in self.sampler_threads): raise RuntimeError("PLC sampler did not stop within timeout")
        for transport in self.transports.values(): transport.close()
        self.history.close()
        if self._lease:
            self._lease.close()
            self._lease = None
        self._closed = True

    close = stop
