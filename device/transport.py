"""Serialized S7 DB access and a byte-accurate, explicitly simulated backend."""
from __future__ import annotations

import math
import struct
import threading
import time

FORMATS = {"real": ">f", "dint": ">i", "int": ">h"}


def size(tag):
    return 1 if tag["type"] == "bool" else struct.calcsize(FORMATS[tag["type"]])


def decode(tag, data):
    value = bool(data[0] & (1 << tag["bit"])) if tag["type"] == "bool" else struct.unpack(FORMATS[tag["type"]], data)[0]
    if not math.isfinite(float(value)): raise ValueError("Non-finite PLC value")
    return value if tag["type"] == "bool" else value * tag.get("scale", 1)


def encode(tag, value, old=b"\0"):
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("Expected finite numeric value")
    if tag["type"] == "bool":
        if value not in (0, 1): raise ValueError("BOOL must be 0 or 1")
        return bytes([(old[0] & ~(1 << tag["bit"])) | (int(value) << tag["bit"])])
    raw = value / tag.get("scale", 1)
    if tag["type"] != "real":
        if raw != int(raw): raise ValueError("Integer point requires integral value")
        raw = int(raw)
    return struct.pack(FORMATS[tag["type"]], raw)


class MemoryClient:
    """No network. Failure hooks are used by acceptance tests."""
    def __init__(self):
        self.blocks = {}
        self.online = True
        self.fail_writes = set()

    def db_read(self, db, offset, length):
        if not self.online: raise ConnectionError("simulated PLC offline")
        block = self.blocks.setdefault(db, bytearray(65536))
        return bytearray(block[offset:offset + length])

    def db_write(self, db, offset, value):
        if not self.online or (db, offset) in self.fail_writes: raise ConnectionError("simulated write failure")
        block = self.blocks.setdefault(db, bytearray(65536))
        block[offset:offset + len(value)] = value

    def disconnect(self): pass


class PLCTransport:
    def __init__(self, device, rack=0, slot=1, client=None, timeout_ms=1500, reconnect_s=2.0):
        self.device, self.rack, self.slot = device, rack, slot
        self.client = client
        self.timeout_ms = timeout_ms
        self.lock = threading.RLock()
        self.reconnect_s = max(0.1, float(reconnect_s))
        self.retry_after = 0.0

    def _client(self):
        if time.monotonic() < self.retry_after:
            raise ConnectionError("PLC reconnect backoff active")
        if self.client is None:
            import snap7
            try:
                from snap7.type import Parameter
            except ImportError:
                from snap7.types import Parameter
            client = snap7.client.Client()
            for name in ("PingTimeout", "SendTimeout", "RecvTimeout"):
                client.set_param(getattr(Parameter, name), self.timeout_ms)
            try:
                client.connect(self.device, self.rack, self.slot)
            except Exception:
                client.destroy()
                raise
            self.client = client
        return self.client

    def _failed(self):
        now = time.monotonic()
        # Fail-fast callers must not keep extending the retry window forever.
        if now >= self.retry_after: self.retry_after = now + self.reconnect_s
        if self.client is not None and not isinstance(self.client, MemoryClient):
            try: self.client.disconnect()
            except Exception: pass
            try: self.client.destroy()
            except Exception: pass
            self.client = None

    def read(self, tags):
        """Bounded contiguous DB reads; one failure marks only that batch bad."""
        batches = []
        for tag in sorted(tags, key=lambda t: (t["db"], t["offset"])):
            end = tag["offset"] + size(tag)
            if batches and batches[-1][0] == tag["db"] and tag["offset"] - batches[-1][2] <= 8 and end - batches[-1][1] <= 200:
                batches[-1][2] = max(batches[-1][2], end)
                batches[-1][3].append(tag)
            else:
                batches.append([tag["db"], tag["offset"], end, [tag]])
        result = {}
        connection_failed = None
        for db, start, end, members in batches:
            try:
                if connection_failed: raise ConnectionError(connection_failed)
                with self.lock:
                    block = self._client().db_read(db, start, end - start)
                for tag in members:
                    try:
                        offset = tag["offset"] - start
                        result[tag["id"]] = (decode(tag, block[offset:offset + size(tag)]), None)
                    except Exception as exc:
                        result[tag["id"]] = (None, str(exc))
            except Exception as exc:
                # Avoid retrying connection for every DB in an offline scan.
                connection_failed = str(exc)
                with self.lock: self._failed()
                result.update({t["id"]: (None, str(exc)) for t in members})
        return result

    def write(self, tag, value):
        with self.lock:
            try:
                client = self._client()
                old = client.db_read(tag["db"], tag["offset"], 1) if tag["type"] == "bool" else b"\0"
                data = encode(tag, value, old)
                client.db_write(tag["db"], tag["offset"], bytearray(data))
                readback = client.db_read(tag["db"], tag["offset"], len(data))
                # BOOL compare only its own bit, other PLC logic may update adjacent bits.
                actual = decode(tag, readback)
                if not math.isclose(float(actual), float(value), rel_tol=1e-5, abs_tol=1e-5):
                    raise IOError(f"Command readback mismatch: {actual}")
                return actual
            except Exception:
                self._failed()
                raise

    def close(self):
        with self.lock:
            if self.client is not None:
                self.client.disconnect()
                if not isinstance(self.client, MemoryClient): self.client.destroy()
                self.client = None
