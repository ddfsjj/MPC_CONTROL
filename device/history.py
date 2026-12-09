"""Bounded SQLite historian. A bad sample stays bad; no gap interpolation."""
from __future__ import annotations

import csv
import io
import math
import shutil
import sqlite3
import threading
import time
from pathlib import Path


class History:
    def __init__(self, path, retention_days=7, max_mb=512, min_free_mb=128):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = float(retention_days)
        self.max_bytes = int(float(max_mb) * 1024 ** 2)
        self.min_free_bytes = int(float(min_free_mb) * 1024 ** 2)
        if self.retention_days <= 0 or self.max_bytes < 1024 ** 2 or self.min_free_bytes < 0:
            raise ValueError("Invalid historian capacity limits")
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self.db.execute("PRAGMA auto_vacuum=INCREMENTAL")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS samples(tag TEXT NOT NULL, ts INTEGER NOT NULL, value REAL, quality INTEGER NOT NULL, source_ts INTEGER, PRIMARY KEY(tag,ts)) WITHOUT ROWID")
        self.db.execute("CREATE INDEX IF NOT EXISTS samples_time ON samples(ts)")
        self.db.commit()
        self.last_prune = 0.0
        self.last_error = None
        self._status_cache = None

    def append(self, samples, timestamp=None):
        now = int(time.time() * 1000) if timestamp is None else int(timestamp)
        with self.lock:
            if time.monotonic() - self.last_prune > 60:
                self.prune(now)
            if shutil.disk_usage(self.path.parent).free < self.min_free_bytes:
                self.last_error = "History paused: free disk below configured reserve"
                raise OSError(self.last_error)
            rows = []
            for sample in samples:
                value = sample.get("value")
                if value is not None and not math.isfinite(float(value)): value = None
                rows.append((sample["id"], now, value, int(sample.get("quality", 0)), sample.get("timestamp")))
            self.db.executemany("INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?)", rows)
            self.db.commit()
            self.last_error = None

    def prune(self, now=None):
        now = int(time.time() * 1000) if now is None else int(now)
        with self.lock:
            self.db.execute("DELETE FROM samples WHERE ts < ?", (now - int(self.retention_days * 86400000),))
            self.db.commit()
            # Bound retained live pages, also reclaim pages after deleting old data.
            page_size = self.db.execute("PRAGMA page_size").fetchone()[0]
            for _ in range(20):
                used = (self.db.execute("PRAGMA page_count").fetchone()[0] - self.db.execute("PRAGMA freelist_count").fetchone()[0]) * page_size
                if used <= self.max_bytes: break
                span = self.db.execute("SELECT MIN(ts),MAX(ts) FROM samples").fetchone()
                if span[0] is None: break
                cutoff = span[0] + max(1000, (span[1] - span[0]) // 5)
                self.db.execute("DELETE FROM samples WHERE ts <= ?", (cutoff,))
                self.db.commit()
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.db.execute("PRAGMA incremental_vacuum(10000)")
            self.db.commit()
            self.last_prune = time.monotonic()
            self._status_cache = None

    def query(self, tag_ids, from_ts, to_ts, interval_ms=0, limit=10000):
        if isinstance(tag_ids, str): tag_ids = [t for t in tag_ids.split(",") if t]
        if tag_ids is None:
            with self.lock: tag_ids = [r[0] for r in self.db.execute("SELECT DISTINCT tag FROM samples")]
        if len(tag_ids) > 1500: raise ValueError("Too many history tags")
        begin, end, step = int(from_ts), int(to_ts), int(interval_ms)
        if begin > end or step < 0: raise ValueError("Invalid history time range")
        limit = max(1, min(int(limit), 10000))
        # Bound the entire response as well as each tag.
        limit = min(limit, max(1, 100000 // max(1, len(tag_ids))))
        out = []
        with self.lock:
            for tag in tag_ids:
                if step:
                    rows = self.db.execute("SELECT (ts / ?) * ?, CASE WHEN MIN(quality)=192 THEN AVG(value) ELSE NULL END, MIN(quality), COUNT(*) FROM samples WHERE tag=? AND ts>=? AND ts<=? GROUP BY ts / ? ORDER BY ts / ? LIMIT ?", (step, step, tag, begin, end, step, step, limit + 1)).fetchall()
                else:
                    rows = self.db.execute("SELECT ts,value,quality,1 FROM samples WHERE tag=? AND ts>=? AND ts<=? ORDER BY ts LIMIT ?", (tag, begin, end, limit + 1)).fetchall()
                out.append(dict(tag_id=tag, points=[dict(ts=r[0], val=r[1], qual=r[2], count=r[3]) for r in rows[:limit]], truncated=len(rows) > limit))
        return out

    def export_csv(self, tag_ids, from_ts, to_ts, interval_ms=0):
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(["tag_id", "timestamp_ms", "value", "quality", "truncated"])
        for series in self.query(tag_ids, from_ts, to_ts, interval_ms):
            for point in series["points"]:
                writer.writerow([series["tag_id"], point["ts"], point["val"], point["qual"], series["truncated"]])
        return buf.getvalue()

    def status(self):
        with self.lock:
            now = time.monotonic()
            if self._status_cache is None or now - self._status_cache[0] > 30:
                first = self.db.execute("SELECT ts FROM samples ORDER BY ts LIMIT 1").fetchone()
                last = self.db.execute("SELECT ts FROM samples ORDER BY ts DESC LIMIT 1").fetchone()
                count = self.db.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
                self._status_cache = (now, first[0] if first else None, last[0] if last else None, count)
            sampled, first, last, count = self._status_cache
        return dict(first_ts=first, last_ts=last, count=count, empty=count == 0,
                    size_bytes=sum(p.stat().st_size for p in self.path.parent.glob(self.path.name + "*") if p.is_file()),
                    retention_days=self.retention_days, max_bytes=self.max_bytes, error=self.last_error, statistics_age_s=now-sampled,
                    gap_policy="Missing timestamps remain gaps; quality <192 is invalid, never filled")

    def close(self):
        with self.lock:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.db.close()
