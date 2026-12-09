"""
tools/run_deep_drops.py —— 随机顺序 + 随机保持时间执行 36→0 / 36→2.4 / 36→12 kW 三组实机深降跳变
================================================================================================
安全保护（完全继承 tools/step_36_0.py）：
  1. 每次切功率前检查闭环是否仍在运行（dispatch/state.json running=True），若闭环退出则立即停止切载。
  2. 低载段（0 / 2.4 / 12 kW）每 2 秒检查：
       - 三路托盘流量最低 < 8.5 L/min
       - 过冷度 SC < 1.0 K
       - 归一化扬程 (P3-P8)/(Hz/55)^2 < 110
     任一触发 → 立即恢复 36 kW（134.4 V），而不是切 0 V（0 kW 下唯一有效止损是恢复热量）。
  3. 高载段检查总功率读数 > 40 kW（写错自检）。
  4. 每次切换记录带时间戳的 CSV 到 excite/logs/deep_drops_*.csv，方便与闭环 CSV 精确分段对齐。
"""
from __future__ import annotations
raise SystemExit("旧外部网关自动化已停用；请使用独立平台设备页操作，避免绕过控制权限。")


import argparse
import json
import random
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dispatch.loop import BASE                      # noqa: E402
from health import refrig                           # noqa: E402
from heat_ramp import voltages, write               # noqa: E402
from v2p import v_of_kw                             # noqa: E402

FLUID, GAUGE = refrig.from_config()
V36 = 134.4
SC_MIN, FLOW_MIN, HEAD_MIN = 1.0, 8.5, 110.0
STATE_FILE = ROOT / "dispatch" / "state.json"

TAGS = [
    "cdu_s7_p_3", "cdu_s7_p_8", "cdu_s7_t_8", "cdu_s7_p_7", "cdu_s7_p_4",
    "cdu_s7_flow_15", "cdu_s7_flow_16", "cdu_s7_flow_17", "cdu_s7_pump2_read_0",
    "cdu_s7_t_9", "cdu_s7_flow_4",
]
PW = [f"power_s7_g{g}_c{c}_power_calculation" for g in (1, 2, 3) for c in range(1, 9)]


def loop_running() -> bool:
    try:
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return bool(st.get("running"))
    except Exception:
        return True


def snap() -> dict:
    r = requests.get(f"{BASE}/api/tags/values", params=dict(tag_ids=",".join(TAGS + PW)), timeout=8)
    d = {x["id"]: x.get("value") for x in r.json().get("data", [])}

    def g(k):
        try:
            return float(d[k])
        except (TypeError, ValueError):
            return float("nan")

    hz = g("cdu_s7_pump2_read_0")
    head = (g("cdu_s7_p_3") - g("cdu_s7_p_8")) / ((hz / 55.0) ** 2 + 1e-9)
    p3, p4 = g("cdu_s7_p_3"), g("cdu_s7_p_4")
    return dict(
        P=sum(g(k) for k in PW if g(k) == g(k)) / 1000.0,
        SC=refrig.tsat(g("cdu_s7_p_8"), FLUID, gauge=GAUGE) - g("cdu_s7_t_8"),
        dp=p3 - p4, head=head,
        f15=g("cdu_s7_flow_15"), f16=g("cdu_s7_flow_16"), f17=g("cdu_s7_flow_17"),
        P4=p4, P7=g("cdu_s7_p_7"), T8=g("cdu_s7_t_8"), hz=hz,
        F4=g("cdu_s7_flow_4"), T9=g("cdu_s7_t_9"),
    )


def low_bad(s: dict) -> str | None:
    if s["f15"] == s["f15"] and min(s["f15"], s["f16"], s["f17"]) < FLOW_MIN:
        return f"托盘流量 {s['f15']:.1f}/{s['f16']:.1f}/{s['f17']:.1f}"
    if s["SC"] == s["SC"] and s["SC"] < SC_MIN:
        return f"SC {s['SC']:.2f} < {SC_MIN}"
    if s["head"] == s["head"] and s["head"] < HEAD_MIN:
        return f"扬程比 {s['head']:.0f} < {HEAD_MIN}"
    return None


def make_plan(seed: int | None, short: bool = False) -> list[dict]:
    rng = random.Random(seed)
    if short:
        groups = [
            ("36→0 kW", 0.0, 0.0, rng.randint(90, 130), rng.randint(150, 190)),
            ("36→2.4 kW", 2.4, v_of_kw(2.4), rng.randint(100, 140), rng.randint(150, 190)),
            ("36→12 kW", 12.0, v_of_kw(12.0), rng.randint(110, 150), rng.randint(150, 190)),
        ]
        init_s = 120
    else:
        groups = [
            ("36→0 kW", 0.0, 0.0, rng.randint(100, 150), rng.randint(200, 250)),
            ("36→2.4 kW", 2.4, v_of_kw(2.4), rng.randint(120, 180), rng.randint(200, 250)),
            ("36→12 kW", 12.0, v_of_kw(12.0), rng.randint(150, 210), rng.randint(200, 250)),
        ]
        init_s = 150
    rng.shuffle(groups)
    plan = [{"phase": "init_36", "label": "起始36kW热身", "kw": 36.0, "v": V36, "hold_s": init_s, "is_low": False}]
    for i, (name, kw, v, low_s, rec_s) in enumerate(groups, 1):
        plan.append({"phase": f"drop{i}_{kw:g}kw", "label": f"第{i}组降载 {name}", "kw": kw, "v": v, "hold_s": low_s, "is_low": True})
        plan.append({"phase": f"rec{i}_36kw", "label": f"第{i}组回升 36 kW", "kw": 36.0, "v": V36, "hold_s": rec_s, "is_low": False})
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description="随机顺序+随机保持时间的 36→0 / 2.4 / 12 kW 三组实机深降测试")
    ap.add_argument("--seed", type=int, default=None, help="随机种子（不传则按当前时间随机）")
    ap.add_argument("--short", action="store_true", help="紧凑模式（总计约 15 分钟）")
    ap.add_argument("--print-only", action="store_true", help="只打印随机计划并退出，不写台")
    a = ap.parse_args()

    seed = a.seed if a.seed is not None else int(time.time()) % 100000
    plan = make_plan(seed, short=a.short)
    tot_s = sum(p["hold_s"] for p in plan)
    print(f"=== 随机深降测试计划（seed={seed}，总时长 {tot_s}s ≈ {tot_s/60:.1f} min） ===", flush=True)
    for idx, p in enumerate(plan, 1):
        print(f"  {idx}. {p['label']:18s} | {p['kw']:4.1f} kW ({p['v']:5.1f} V) | 保持 {p['hold_s']:3d} s ({p['hold_s']/60:.2f} min)", flush=True)
    if a.print_only:
        print(f"TOTAL_SECONDS={tot_s}", flush=True)
        return 0

    log_dir = ROOT / "excite" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"deep_drops_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print(f"日志：{log}", flush=True)

    with open(log, "w", encoding="utf-8") as fh:
        fh.write("ts,phase,label,target_kw,target_v,hold_s,P_kW,dp,SC,head,P4,P7,T8,Hz,F4,T9,F15,F16,F17,note\n")
        for idx, p in enumerate(plan, 1):
            if not loop_running():
                print(f"  [{time.strftime('%H:%M:%S')}] ⚠️ 检测到闭环已停止，中止后续切载！", flush=True)
                return 2
            s = snap()
            print(
                f"  [{time.strftime('%H:%M:%S')}] [{idx}/{len(plan)}] {p['label']} → {p['v']} V ({p['kw']} kW), 保持 {p['hold_s']} s "
                f"(切前 P={s['P']:.1f}kW dp={s['dp']:.1f} P4={s['P4']:.1f} SC={s['SC']:.2f} T8={s['T8']:.2f} T9={s['T9']:.2f})",
                flush=True,
            )
            write(voltages(p["v"]))
            fh.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')},{p['phase']},{p['label']},{p['kw']},{p['v']},{p['hold_s']},"
                f"{s['P']:.2f},{s['dp']:.1f},{s['SC']:.2f},{s['head']:.0f},{s['P4']:.1f},{s['P7']:.1f},{s['T8']:.2f},"
                f"{s['hz']:.1f},{s['F4']:.2f},{s['T9']:.2f},{s['f15']:.1f},{s['f16']:.1f},{s['f17']:.1f},switch\n"
            )
            fh.flush()

            t_end = time.time() + p["hold_s"]
            dt_poll = 2.0 if p["is_low"] else 5.0
            aborted_early = False
            while time.time() < t_end:
                time.sleep(min(dt_poll, max(0.5, t_end - time.time())))
                if not loop_running():
                    print(f"  [{time.strftime('%H:%M:%S')}] ⚠️ 闭环运行中退出，立即停止脚本！", flush=True)
                    return 2
                s = snap()
                note = "ok"
                if p["is_low"]:
                    why = low_bad(s)
                    if why:
                        note = f"early_recover:{why}"
                        print(f"  [{time.strftime('%H:%M:%S')}] ⚠️ 低载触发保护（{why}）→ 立刻提前回升 36 kW！", flush=True)
                        aborted_early = True
                elif s["P"] > 40.0:
                    note = f"power_err:{s['P']:.1f}"
                    print(f"  [{time.strftime('%H:%M:%S')}] ⚠️ 功率读数异常 {s['P']:.1f} kW → 退出！", flush=True)
                    return 3
                fh.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')},{p['phase']},{p['label']},{p['kw']},{p['v']},-1,"
                    f"{s['P']:.2f},{s['dp']:.1f},{s['SC']:.2f},{s['head']:.0f},{s['P4']:.1f},{s['P7']:.1f},{s['T8']:.2f},"
                    f"{s['hz']:.1f},{s['F4']:.2f},{s['T9']:.2f},{s['f15']:.1f},{s['f16']:.1f},{s['f17']:.1f},{note}\n"
                )
                fh.flush()
                if aborted_early:
                    break

    print(f"[{time.strftime('%H:%M:%S')}] ✅ 全部三组随机深降跳变走完，停靠在 36 kW；日志：{log}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
