"""电压 ↔ 功率换算（全项目唯一实现）。

物理模型
--------
24 路加热，各路同一电压 V、单路电阻 R：

    P_total = 24 · V² / R        (W)

R 不是常数（电阻温度系数 + 接线接触电阻）：实测三档

    36 kW   V = 134.4 V  →  R = 12.26 Ω
    19.2 kW V =  98.2 V  →  R = 12.11 Ω
    2.4 kW  V =  34.7 V  →  R = 11.96 Ω   （σ 0.04–0.19，见 --calib）

所以在电压上做分段线性插值（端点外 clamp），而不是用一个固定值。

为什么要有这个文件
------------------
11/23 之前同一个换算散在三处、R 硬编码三次：
    tools/heat_ramp.py       R_OHM = 12.05
    excite/load_pattern.py   R_OHM = 12.05
    analysis/fig_e4_e5_1123.py  R_OHM = 12.1
R 一旦变（加热器老化 / 换托盘 / 改接线），三处要一起改，漏一个就静默偏 1–3 %。
现在统一到本模块。

两个方向要分清
--------------
- **写（下发）**：`v_of_kw()` 用 `R_TX`（= 12.05，历史沿用值），**刻意不给真值**——
  改它会让所有激励脚本的"36 kW"变成 36.0 而不是 35.4，历史数据就不可比了。
- **读（反推/画图）**：`p_kw()` / `p_kw_of_phases()` 用 `r_of()`，按实测分档，误差 ≤1.5 %。

命令行
------
    python -X utf8 tools/v2p.py --v 134.4          # 单点：电压 → 功率
    python -X utf8 tools/v2p.py --kw 36            # 反解：功率 → 下发电压
    python -X utf8 tools/v2p.py --calib reports/day_1120/figs/power_1120_full.csv --v 134.4 --min-kw 33
"""
from __future__ import annotations

import argparse
import csv
import statistics as st

R_TX = 12.05                     # 下发用标称值（历史值，不要改；见文件头说明）
R_NOM = 12.1                     # 报告/兼容用的典型值
N_CH = 24                        # 加热总路数（3 托盘 × 8 路）
# (电压 V, 等效电阻 Ω)，按电压升序；实测三档
R_TABLE = ((34.7, 11.96), (98.2, 12.11), (134.4, 12.25))   # 11/23 --calib 实测：11.960 / 12.112 / 12.251


def r_of(v: float) -> float:
    """该电压下的等效电阻 Ω（分段线性，端点外 clamp）。"""
    if v <= R_TABLE[0][0]:
        return R_TABLE[0][1]
    if v >= R_TABLE[-1][0]:
        return R_TABLE[-1][1]
    for (v0, r0), (v1, r1) in zip(R_TABLE, R_TABLE[1:]):
        if v0 <= v <= v1:
            t = (v - v0) / (v1 - v0)
            return r0 + t * (r1 - r0)
    return R_NOM


def p_kw(v: float) -> float:
    """整机电功率 kW（按实测分档电阻）。"""
    return N_CH * v * v / r_of(v) / 1000.0


def p_kw_of_phases(v1: float, v2: float, v3: float) -> float:
    """三相电压（各 8 路）→ 整机 kW。给只有 v1/v2/v3 的日志用。"""
    vm = (v1 + v2 + v3) / 3.0
    return 8.0 * (v1 * v1 + v2 * v2 + v3 * v3) / r_of(vm) / 1000.0


def v_of_kw(kw: float, r: float = R_TX) -> float:
    """功率 → 下发电压（保留 1 位，与历史写入一致）。默认用 R_TX，保持历史可比。"""
    return round((kw * 1000.0 * r / N_CH) ** 0.5, 1)


def i_of_v(v: float, r: float = R_TX, margin: float = 1.0) -> float:
    """单路电流指令 A。"""
    return round(v / r * margin, 3)


# ---------------------------------------------------------------- 标定
def calib(path, v: float, min_kw: float = 0.0, max_kw: float = 1e9) -> dict:
    """从「24 路 power_calculation」CSV 重标 R。

    CSV 需含表头 `power_s7_g{g}_c{c}_power_calculation`（24 列），首列为时间戳。
    只统计总功率落在 [min_kw, max_kw] 且 24 路齐全的行。
    """
    rows = []
    with open(path, encoding="utf-8-sig") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        cols = [j for j, h in enumerate(head) if "power_calculation" in h]
        if len(cols) != N_CH:
            raise SystemExit(f"{path}: 找到 {len(cols)} 路功率列，应为 {N_CH}")
        for r in rd:
            try:
                p = [float(r[j]) for j in cols]
            except (ValueError, IndexError):
                continue
            if len(p) != N_CH:
                continue
            tot = sum(p) / 1000.0
            if min_kw <= tot <= max_kw:
                rows.append(p)
    if not rows:
        raise SystemExit("没有落在该功率区间的行，检查 --v / --min-kw / --max-kw")
    tot = [sum(p) / 1000.0 for p in rows]
    r_eq = [N_CH * v * v / (t * 1000.0) for t in tot]            # 整机等效
    per_ch = [v * v / (x if x > 1 else 1e-9) for p in rows for x in p]   # 单路
    return dict(n=len(rows), p_med=st.median(tot), r_med=st.median(r_eq), r_sd=st.pstdev(r_eq),
                r_ch_med=st.median(per_ch), r_ch_lo=min(per_ch), r_ch_hi=max(per_ch))


def main() -> None:
    ap = argparse.ArgumentParser(description="电压 ↔ 功率换算 / R 标定")
    ap.add_argument("--v", type=float, help="电压 V")
    ap.add_argument("--kw", type=float, help="整机功率 kW（反解电压）")
    ap.add_argument("--calib", help="24 路功率 CSV，用于重标 R")
    ap.add_argument("--min-kw", type=float, default=0.0)
    ap.add_argument("--max-kw", type=float, default=1e9)
    a = ap.parse_args()

    if a.v is not None and a.kw is None and not a.calib:
        print(f"V {a.v:.1f} → R {r_of(a.v):.3f} Ω → P {p_kw(a.v):.3f} kW（单路 {a.v / r_of(a.v):.2f} A）")
    if a.kw is not None:
        v = v_of_kw(a.kw)
        print(f"{a.kw:.2f} kW → 下发电压 {v:.1f} V（R_TX {R_TX}）→ 实测口径功率 {p_kw(v):.2f} kW")
    if a.calib:
        d = calib(a.calib, a.v, a.min_kw, a.max_kw)
        print(f"{a.calib}")
        print(f"  V {a.v:.1f} V，n {d['n']} 行，P 中位 {d['p_med']:.2f} kW")
        print(f"  整机等效 R：中位 {d['r_med']:.3f} Ω，σ {d['r_sd']:.3f}")
        print(f"  单路 R：中位 {d['r_ch_med']:.3f} Ω，范围 {d['r_ch_lo']:.2f} ~ {d['r_ch_hi']:.2f}")


if __name__ == "__main__":
    main()
