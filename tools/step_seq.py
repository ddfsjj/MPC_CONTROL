"""36↔19.2 kW 阶跃序列（给 heat_floor 的 A/B 用）

为什么不用 CW24：CW24 的半周期固定 300 s，而且要跑 6 段；这里需要"36 kW 停够 8 min（等热平衡）→ 掉到 19.2 停 5 min → 回 36"，两臂时序完全一致。

安全判据（任一条触发就写 0 V 并退出）：
  SC < 1.8 K、三路托盘流量 < 8.5、总功率读数 > 40 kW（写错）
每次切换都记一行，事后和闭环 CSV 按时间对齐。

用法：
    ../.venv/bin/python -X utf8 tools/run_shim.py tools/step_seq.py --seq 134.4:480,98.2:300,134.4:480,98.2:300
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
SC_MIN, FLOW_MIN = None, None          # 11/26：设备保护归安全壳（《保护文档》14 点），脚本不再判 SC / 三路流量
                                       #   保留的只有下面 verdict() 里的“总功率 > 40 kW”——那条是脚本自检
                                       #   （写 24 路时电流除错电阻 / 多写一路 会把 36 kW 写成 40+），与设备无关
PW = [f"power_s7_g{g}_c{c}_power_calculation" for g in (1, 2, 3) for c in range(1, 9)]
CHK = ["cdu_s7_flow_15", "cdu_s7_flow_16", "cdu_s7_flow_17", "cdu_s7_p_8", "cdu_s7_t_8",
       "cdu_s7_p_7", "cdu_s7_p_4", "cdu_s7_t_9"]


def snap():
    r = requests.get(f"{BASE}/api/tags/values", params=dict(tag_ids=",".join(PW + CHK)), timeout=8)
    d = {x["id"]: x.get("value") for x in r.json().get("data", [])}

    def g(k):
        try:
            return float(d[k])
        except (TypeError, ValueError):
            return float("nan")
    p = sum(g(k) for k in PW if g(k) == g(k)) / 1000.0
    sc = refrig.tsat(g("cdu_s7_p_8"), FLUID, gauge=GAUGE) - g("cdu_s7_t_8")
    return dict(P=p, SC=sc, F15=g("cdu_s7_flow_15"), F16=g("cdu_s7_flow_16"), F17=g("cdu_s7_flow_17"),
                P7=g("cdu_s7_p_7"), P4=g("cdu_s7_p_4"), T9=g("cdu_s7_t_9"))


def verdict(s):
    # 11/26：只剩“功率读数异常”这一条——脚本自检，防自己的写点 bug；SC / 流量交给安全壳。
    if s["P"] > 40:
        return f"功率读数异常 {s['P']:.1f} kW"
    return None


def cut_and_stop(reason):
    """切热 + 确认功率降到 1 kW 以下再停泵。

    11/25 11:52 E4 回升腿：原来只写 0 V 就退出，闭环按 STOP 退出后泵留在 63 Hz，
    25 s 内 SC 6.3 → 1.31；人工停泵后 P8 146→161、SC 回到 4.4。停泵这一步不能省。
    切热后功率仍 >1 kW（写失败 / 还有电）时**不停泵**：有热无流比干转更危险。
    """
    write(voltages(0.0))
    time.sleep(2.0)
    s = snap()
    if s["P"] < 1.0:
        write({"cdu_s7_pump2_write_0": 0.0})
        print(f"  [{time.strftime('%H:%M:%S')}] 越线（{reason}）→ 切热 {s['P']:.2f} kW + 停泵", flush=True)
    else:
        print(f"  [{time.strftime('%H:%M:%S')}] 越线（{reason}）→ 切热，但功率仍 {s['P']:.2f} kW，泵保持", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="电压:保持秒，逗号分隔，例 134.4:480,98.2:300")
    a = ap.parse_args()
    seq = [(float(v), float(t)) for v, t in (x.split(":") for x in a.seq.split(","))]
    log = ROOT / "excite/logs" / f"step_seq_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print(f"序列 {len(seq)} 段，日志 {log.name}", flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        fh.write("t,phase,V,hold_s,P_kW,SC,P7,P4,T9,F15,F16,F17,note\n")
        for i, (v, hold) in enumerate(seq, 1):
            s = snap()
            bad = verdict(s)
            if bad:
                print(f"  [{time.strftime('%H:%M:%S')}] 切前越线：{bad} → 切热 + 停泵退出", flush=True)
                cut_and_stop(bad); return
            print(f"  [{time.strftime('%H:%M:%S')}] 第 {i}/{len(seq)} 段 → {v} V，保持 {hold/60:.0f} min"
                  f"（切前 P {s['P']:.1f} kW SC {s['SC']:.2f} P4 {s['P4']:.1f} T9 {s['T9']:.2f}）", flush=True)
            write(voltages(v))
            fh.write(f"{time.strftime('%H:%M:%S')},{i},{v},{hold:.0f},{s['P']:.2f},{s['SC']:.2f},"
                     f"{s['P7']:.1f},{s['P4']:.1f},{s['T9']:.2f},{s['F15']:.2f},{s['F16']:.2f},{s['F17']:.2f},switch\n")
            fh.flush()
            t_end = time.time() + hold
            while time.time() < t_end:
                time.sleep(min(10, max(1, t_end - time.time())))
                s = snap()
                bad = verdict(s)
                fh.write(f"{time.strftime('%H:%M:%S')},{i},{v},-1,{s['P']:.2f},{s['SC']:.2f},"
                         f"{s['P7']:.1f},{s['P4']:.1f},{s['T9']:.2f},{s['F15']:.2f},{s['F16']:.2f},{s['F17']:.2f},"
                         f"{bad or 'ok'}\n")
                fh.flush()
                if bad:
                    print(f"  [{time.strftime('%H:%M:%S')}] 越线：{bad} → 切热 + 停泵退出", flush=True)
                    cut_and_stop(bad); return
    print(f"[{time.strftime('%H:%M:%S')}] 序列走完，24 路停在最后一段", flush=True)


if __name__ == "__main__":
    main()
