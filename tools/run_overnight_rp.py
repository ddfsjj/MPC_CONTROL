"""
tools/run_overnight_rp.py —— 本机独立运行的过夜随机负载编排器（纯随机激励，不加额外保护）
====================================================================================
设计口径（完全对标 11/30 过夜 RP 总结 + docs/07 规则）：
  1. 功率范围：2.4 – 36.0 kW 混合随机（不含 0 kW）
       · 30% 从关键锚点 [2.4, 12.0, 19.2, 36.0] 抽取
       · 70% 从 2.4 – 36.0 kW 按 0.5 kW 步长连续抽取
  2. 保持时长：120 – 420 s 随机（最短保持按功率线性插值：2.4/12 → 120 s，19.2 → 180 s，36 → 240 s，上限 420 s）
  3. 周期稳态：每 240 min（4 h）插入一段 25 min 稳态（36.0 / 19.2 kW 轮换）
  4. 纯随机激励：不叠加额外的 SC / 扬程 / P4 保护，全部设备保护交由闭环一级安全壳（safety.yaml）；
     本脚本仅做两项基本防呆：① 闭环退出时停止继续切载；② 总功率读数 > 40.5 kW（写错自检）。
  5. 到点停靠：到达 --park-at（如 2026-12-02 10:40:00）后平稳切至 --park-kw（默认 12.0 kW）并正常退出。
  6. 防休眠：启动时调用 Windows SetThreadExecutionState 锁定系统不睡眠。
"""
from __future__ import annotations
raise SystemExit("旧外部网关自动化已停用；请使用独立平台设备页操作，避免绕过控制权限。")


import argparse
import ctypes
import datetime as dt
import json
import os
import random
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dispatch.loop import BASE                      # noqa: E402
from heat_ramp import voltages, write               # noqa: E402
from v2p import v_of_kw                             # noqa: E402

STATE_FILE = ROOT / "dispatch" / "state.json"
STOP_FILE = ROOT / "excite" / "STOP_LOAD"
PW = [f"power_s7_g{g}_c{c}_power_calculation" for g in (1, 2, 3) for c in range(1, 9)]
MON = ["cdu_s7_p_3", "cdu_s7_p_4", "cdu_s7_p_7", "cdu_s7_t_8", "cdu_s7_t_9", "cdu_s7_flow_1", "cdu_s7_pump2_read_0", "tag_1785493045407"]
_HTTP = requests.Session()

ANCHORS = [2.4, 12.0, 19.2, 36.0]
CONT_LEVELS = [round(2.4 + 0.5 * i, 1) for i in range(int(round((36.0 - 2.4) / 0.5)) + 1)]


def keep_awake():
    """Windows 防休眠锁（ES_CONTINUOUS | ES_SYSTEM_REQUIRED）。"""
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass


def loop_running() -> bool:
    """检查闭环是否存活（3 次短重试，避免撞上 loop.py 正在覆盖写入 state.json 的瞬间）。"""
    for _ in range(3):
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return bool(st.get("running"))
        except Exception:
            time.sleep(0.3)
    return True


def snap() -> dict:
    for i in range(3):
        try:
            r = _HTTP.get(f"{BASE}/api/tags/values", params=dict(tag_ids=",".join(PW + MON)), timeout=8)
            d = {x["id"]: x.get("value") for x in r.json().get("data", [])}
            def g(k):
                try: return float(d[k])
                except (TypeError, ValueError): return float("nan")
            p = sum(g(k) for k in PW if g(k) == g(k)) / 1000.0
            return dict(P=p, dp=g("cdu_s7_p_3") - g("cdu_s7_p_4"), P4=g("cdu_s7_p_4"),
                        P7=g("cdu_s7_p_7"), T8=g("cdu_s7_t_8"), T9=g("cdu_s7_t_9"),
                        F1=g("cdu_s7_flow_1"), Hz=g("cdu_s7_pump2_read_0"), ETV1=g("tag_1785493045407"))
        except Exception:
            if i == 2:
                return dict(P=float("nan"), dp=float("nan"), P4=float("nan"), P7=float("nan"),
                            T8=float("nan"), T9=float("nan"), F1=float("nan"), Hz=float("nan"), ETV1=float("nan"))
            time.sleep(1.0)


def min_hold_for_kw(kw: float) -> int:
    if kw <= 12.0:
        return 120
    if kw <= 19.2:
        return int(round(120 + (kw - 12.0) / (19.2 - 12.0) * 60))
    return int(round(180 + (kw - 19.2) / (36.0 - 19.2) * 60))


def max_hold_for_kw(kw: float) -> int:
    if kw <= 12.0:
        return 260
    if kw <= 19.2:
        return 360
    return 420


def pick_next(rng: random.Random, prev_kw: float, elapsed_since_steady: float, steady_idx: int):
    if elapsed_since_steady >= 240 * 60:
        kw = 36.0 if (steady_idx % 2 == 0) else 19.2
        return kw, 25 * 60, "steady", steady_idx + 1
    if rng.random() < 0.30:
        kw = rng.choice(ANCHORS)
        kind = "anchor"
    else:
        kw = rng.choice(CONT_LEVELS)
        kind = "cont"
    lo = min_hold_for_kw(kw)
    hi = max_hold_for_kw(kw)
    hold_s = rng.randint(lo, hi)
    return kw, hold_s, kind, steady_idx


def main() -> int:
    ap = argparse.ArgumentParser(description="本机过夜随机负载编排器（2.4–36 kW）")
    ap.add_argument("--park-at", required=True, help="随机段结束并停靠的本地时间，如 '2026-12-02 10:40:00'")
    ap.add_argument("--park-kw", type=float, default=12.0, help="结束时停靠功率 kW（默认 12.0）")
    ap.add_argument("--warmup-s", type=int, default=600, help="开局 36 kW 热身秒数（默认 600 s = 10 min）")
    ap.add_argument("--seed", type=int, default=None, help="随机种子")
    ap.add_argument("--gateway", type=str, default=None, help="可选：强制网关 URL")
    ap.add_argument("--log-file", type=str, default=None, help="可选：重定向 stdout/stderr 到 UTF-8 日志文件")
    a = ap.parse_args()
    global BASE
    if a.gateway:
        os.environ["PLATFORM_GATEWAY"] = a.gateway
        BASE = a.gateway.rstrip("/")
    if a.log_file:
        lp = Path(a.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lf = open(lp, "w", encoding="utf-8", buffering=1)
        sys.stdout = lf
        sys.stderr = lf

    keep_awake()
    park_dt = dt.datetime.strptime(a.park_at, "%Y-%m-%d %H:%M:%S")
    seed = a.seed if a.seed is not None else int(time.time()) % 100000
    rng = random.Random(seed)

    log_dir = ROOT / "excite" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_csv = log_dir / f"rp_overnight_{stamp}.csv"
    state_json = log_dir / "rp_state.json"

    print(f"=== 本机过夜随机负载编排器启动（seed={seed}） ===", flush=True)
    print(f"  网关：{BASE}", flush=True)
    print(f"  范围：2.4 – 36.0 kW（30% 锚点 + 70% 连续，不含 0 kW），保持 120 – 420 s，每 4h 插 25 min 稳态", flush=True)
    print(f"  截止停靠：{park_dt:%Y-%m-%d %H:%M:%S} → 停靠 {a.park_kw:g} kW ({v_of_kw(a.park_kw)} V)", flush=True)
    print(f"  日志：{log_csv}", flush=True)

    seg = 0
    steady_idx = 0
    last_steady_t = time.time()
    prev_kw = 36.0

    with open(log_csv, "w", encoding="utf-8") as fh:
        fh.write("ts,seg,kind,target_kw,target_v,hold_s,P_kW,dp,P4,P7,T8,T9,F1,Hz,ETV1,note\n")

        def run_segment(kind: str, kw: float, hold_s: int) -> bool:
            nonlocal seg, prev_kw
            if STOP_FILE.exists():
                print(f"[{time.strftime('%H:%M:%S')}] 检测到 STOP_LOAD，正常退出。", flush=True)
                return False
            if not loop_running():
                print(f"[{time.strftime('%H:%M:%S')}] ⚠️ 闭环已停止，中止随机切载。", flush=True)
                return False
            seg += 1
            v = v_of_kw(kw)
            s = snap()
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] #{seg:03d} [{kind:6s}] → {kw:4.1f} kW ({v:5.1f} V) 保持 {hold_s:4d}s "
                f"| 切前 P={s['P']:.1f} dp={s['dp']:.1f} P4={s['P4']:.1f} T8={s['T8']:.2f} T9={s['T9']:.2f}",
                flush=True,
            )
            write(voltages(v))
            prev_kw = kw
            state_json.write_text(json.dumps({
                "running": True, "seg": seg, "kind": kind, "kw": kw, "v": v, "hold_s": hold_s,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "park_at": a.park_at, "log": str(log_csv),
            }, ensure_ascii=False), encoding="utf-8")
            fh.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')},{seg},{kind},{kw},{v},{hold_s},"
                f"{s['P']:.2f},{s['dp']:.1f},{s['P4']:.1f},{s['P7']:.1f},{s['T8']:.2f},{s['T9']:.2f},"
                f"{s['F1']:.1f},{s['Hz']:.1f},{s['ETV1']:.1f},switch\n"
            )
            fh.flush()

            t_end = time.time() + hold_s
            while time.time() < t_end:
                time.sleep(min(15.0, max(1.0, t_end - time.time())))
                if STOP_FILE.exists():
                    print(f"[{time.strftime('%H:%M:%S')}] 检测到 STOP_LOAD，退出。", flush=True)
                    return False
                if not loop_running():
                    print(f"[{time.strftime('%H:%M:%S')}] ⚠️ 闭环运行中退出，停止切载。", flush=True)
                    return False
                s = snap()
                if s["P"] == s["P"] and s["P"] > 40.5:
                    print(f"[{time.strftime('%H:%M:%S')}] ⚠️ 功率读数异常 {s['P']:.1f} kW > 40.5，停止切载。", flush=True)
                    return False
                fh.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')},{seg},{kind},{kw},{v},-1,"
                    f"{s['P']:.2f},{s['dp']:.1f},{s['P4']:.1f},{s['P7']:.1f},{s['T8']:.2f},{s['T9']:.2f},"
                    f"{s['F1']:.1f},{s['Hz']:.1f},{s['ETV1']:.1f},ok\n"
                )
                fh.flush()
            return True

        # 1. 开局 36 kW 热身
        rem = (park_dt - dt.datetime.now()).total_seconds()
        if rem > a.warmup_s:
            if not run_segment("warmup", 36.0, a.warmup_s):
                return 0

        # 2. 随机负载主循环
        while True:
            rem = (park_dt - dt.datetime.now()).total_seconds()
            if rem < 120:
                break
            kw, hold_s, kind, new_sidx = pick_next(rng, prev_kw, time.time() - last_steady_t, steady_idx)
            if hold_s > rem:
                if rem >= min_hold_for_kw(kw):
                    hold_s = int(rem)
                else:
                    break
            if kind == "steady":
                steady_idx = new_sidx
                last_steady_t = time.time()
            if not run_segment(kind, kw, hold_s):
                return 0

        # 3. 停靠到目标功率（默认 12 kW）
        if loop_running() and not STOP_FILE.exists():
            vp = v_of_kw(a.park_kw)
            s = snap()
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ✅ 随机段结束（共 {seg} 段）→ 停靠 {a.park_kw:g} kW ({vp} V)", flush=True)
            write(voltages(vp))
            fh.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')},{seg + 1},park,{a.park_kw},{vp},0,"
                f"{s['P']:.2f},{s['dp']:.1f},{s['P4']:.1f},{s['P7']:.1f},{s['T8']:.2f},{s['T9']:.2f},"
                f"{s['F1']:.1f},{s['Hz']:.1f},{s['ETV1']:.1f},park\n"
            )
            fh.flush()
            state_json.write_text(json.dumps({
                "running": False, "done": True, "total_segs": seg, "park_kw": a.park_kw,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "log": str(log_csv),
            }, ensure_ascii=False), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
