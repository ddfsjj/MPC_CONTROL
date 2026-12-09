"""36 → 0 kW 短时跳变（带专用保护：越线时恢复 36 kW，而不是写 0）

为什么不能复用 step_seq：0 kW 段本身就没有热量，越线时"写 0 V"是空动作。
零载下 SC 掉的唯一有效止损是**把热量加回去**（抬 T10 → 抬 P8 → SC 回升）。

保护判据（任一触发 → 立刻恢复 36 kW 并退出）：
  SC < 2.5 K                       （安全壳是 2.0 / 5 s，这里留 0.5 余量）
  托盘流量最低 < 8.5 L/min          （PLC 联锁线 9）
  归一化扬程 (P3−P8)/(Hz/55)² < 110 （正常 ~173，今天 15:09 崩到 76.6）

用法：
  ../.venv/bin/python -X utf8 tools/run_shim.py tools/step_36_0.py --zero-s 180 --back-s 300
"""
from __future__ import annotations
raise SystemExit("旧外部网关自动化已停用；请使用独立平台设备页操作，避免绕过控制权限。")


import argparse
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

FLUID, GAUGE = refrig.from_config()
V36 = 134.4
SC_MIN, FLOW_MIN, HEAD_MIN = 1.0, 8.5, 110.0   # 11/23：SC 线跟 safety.yaml 一起降到 1.0（判据改成"有流量+能恢复"，硬判据是扬程比）
TAGS = ["cdu_s7_p_3", "cdu_s7_p_8", "cdu_s7_t_8", "cdu_s7_p_7", "cdu_s7_p_4",
        "cdu_s7_flow_15", "cdu_s7_flow_16", "cdu_s7_flow_17", "cdu_s7_pump2_read_0",
        "cdu_s7_t_9", "cdu_s7_flow_4"]
PW = [f"power_s7_g{g}_c{c}_power_calculation" for g in (1, 2, 3) for c in range(1, 9)]


def snap():
    r = requests.get(f"{BASE}/api/tags/values", params=dict(tag_ids=",".join(TAGS + PW)), timeout=8)
    d = {x["id"]: x.get("value") for x in r.json().get("data", [])}

    def g(k):
        try:
            return float(d[k])
        except (TypeError, ValueError):
            return float("nan")
    hz = g("cdu_s7_pump2_read_0")
    head = (g("cdu_s7_p_3") - g("cdu_s7_p_8")) / ((hz / 55.0) ** 2 + 1e-9)
    return dict(P=sum(g(k) for k in PW if g(k) == g(k)) / 1000.0,
                SC=refrig.tsat(g("cdu_s7_p_8"), FLUID, gauge=GAUGE) - g("cdu_s7_t_8"),
                head=head, f15=g("cdu_s7_flow_15"), f16=g("cdu_s7_flow_16"), f17=g("cdu_s7_flow_17"),
                P4=g("cdu_s7_p_4"), P7=g("cdu_s7_p_7"), hz=hz, F4=g("cdu_s7_flow_4"), T9=g("cdu_s7_t_9"))


def bad(s):
    if s["f15"] == s["f15"] and min(s["f15"], s["f16"], s["f17"]) < FLOW_MIN:
        return f"托盘流量 {s['f15']:.1f}/{s['f16']:.1f}/{s['f17']:.1f}"
    if s["SC"] == s["SC"] and s["SC"] < SC_MIN:
        return f"SC {s['SC']:.2f} < {SC_MIN}"
    if s["head"] == s["head"] and s["head"] < HEAD_MIN:
        return f"扬程比 {s['head']:.0f} < {HEAD_MIN}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero-s", type=float, default=180)
    ap.add_argument("--back-s", type=float, default=300)
    a = ap.parse_args()
    log = ROOT / "excite/logs" / f"step_36_0_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print(f"36 → 0 保持 {a.zero_s:.0f} s → 回 36 保持 {a.back_s:.0f} s；日志 {log.name}", flush=True)
    s = snap()
    print(f"  切前：功率 {s['P']:.2f} kW  SC {s['SC']:.2f}  P4 {s['P4']:.1f}  ETV/F4 {s['F4']:.2f}"
          f"  泵 {s['hz']:.1f}  扬程比 {s['head']:.0f}", flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        fh.write("t,phase,P_kW,SC,head,P4,P7,Hz,F4,T9,F15,F16,F17,note\n")
        write(voltages(0.0))
        t0 = time.time()
        why = None
        while time.time() - t0 < a.zero_s:
            time.sleep(2)
            s = snap()
            why = bad(s)
            fh.write(f"{time.strftime('%H:%M:%S')},zero,{s['P']:.2f},{s['SC']:.2f},{s['head']:.0f},"
                     f"{s['P4']:.1f},{s['P7']:.1f},{s['hz']:.1f},{s['F4']:.2f},{s['T9']:.2f},"
                     f"{s['f15']:.1f},{s['f16']:.1f},{s['f17']:.1f},{why or 'ok'}\n")
            fh.flush()
            if why:
                print(f"  [{time.strftime('%H:%M:%S')}] 越线（{why}）→ 恢复 36 kW", flush=True)
                break
        write(voltages(V36))
        print(f"  [{time.strftime('%H:%M:%S')}] 回 36 kW", flush=True)
        t0 = time.time()
        while time.time() - t0 < a.back_s:
            time.sleep(5)
            s = snap()
            fh.write(f"{time.strftime('%H:%M:%S')},back,{s['P']:.2f},{s['SC']:.2f},{s['head']:.0f},"
                     f"{s['P4']:.1f},{s['P7']:.1f},{s['hz']:.1f},{s['F4']:.2f},{s['T9']:.2f},"
                     f"{s['f15']:.1f},{s['f16']:.1f},{s['f17']:.1f},ok\n")
            fh.flush()
    print(f"[{time.strftime('%H:%M:%S')}] 结束{'（提前因越线）' if why else ''}", flush=True)


if __name__ == "__main__":
    main()
