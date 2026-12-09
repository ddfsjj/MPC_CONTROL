"""
tools/compare_rig_logs.py —— 上台实测日志一键对比工具（原版 OSQP vs 新版 SSN）
================================================================================
用法（在 platform/ 或 V4_优化版/code/ 目录下运行）：
  1) 对比两份日志（左=旧版，右=新版）：
       python -X utf8 tools/compare_rig_logs.py 旧版.csv 新版.csv
  2) 只体检单份日志（例如干跑完立刻看一份）：
       python -X utf8 tools/compare_rig_logs.py 新版.csv
  3) 可选参数：
       --skip-head 300       去掉开头 300 秒起步段再算指标（稳态验收口径）
       --dp-sp 206           压差设定值（默认 206 kPa）
       --save 报告.md        同时把对比表格保存成 Markdown 文件
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[col], errors="coerce").dropna()


def _rate_per_min(s: pd.Series, dt_s: float) -> float:
    if len(s) < 2 or dt_s <= 0:
        return float("nan")
    mins = (len(s) - 1) * dt_s / 60.0
    return float(s.diff().abs().sum() / mins) if mins > 0 else float("nan")


def analyze_csv(path: Path, skip_head: int = 0, dp_sp: float = 206.0) -> dict:
    df = pd.read_csv(path, low_memory=False)
    n_raw = len(df)
    if skip_head > 0 and n_raw > skip_head:
        df = df.iloc[skip_head:].reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise SystemExit(f"日志文件为空：{path}")

    dt_med = float(_num(df, "dt_s").median()) if len(_num(df, "dt_s")) else 1.0
    if not np.isfinite(dt_med) or dt_med <= 0:
        dt_med = 1.0
    dur_min = n * dt_med / 60.0

    # 工况前提
    t9 = _num(df, "act_cdu_s7_t_9")
    heat = _num(df, "heat_kw")

    # 求解实时性
    t_sv = _num(df, "t_solve") * 1000.0
    q_st = _num(df, "qp_stime") * 1000.0
    t_rd = _num(df, "t_read") * 1000.0
    t_wr = _num(df, "t_write") * 1000.0
    t_tk = _num(df, "t_tick") * 1000.0
    q_it = _num(df, "qp_iter")

    st = df["status"].fillna("").astype(str) if "status" in df.columns else pd.Series([""] * n)
    n_to = int(st.str.contains("time limit|maximum", case=False, regex=True).sum())
    n_over600 = int((t_sv > 600.0).sum()) if len(t_sv) else 0
    n_over1s = int((t_tk > 1000.0).sum()) if len(t_tk) else 0
    n_inacc = int((st == "solved inaccurate").sum())

    # 控制效果（交付口径）
    dp = _num(df, "y_dp34")
    dp10 = dp.rolling(max(1, int(round(10.0 / dt_med))), min_periods=1).mean() if len(dp) else dp
    p4 = _num(df, "y_cdu_s7_p_4")
    sc = _num(df, "y_derived_subcool_pump")
    sc10 = sc.rolling(max(1, int(round(10.0 / dt_med))), min_periods=1).mean() if len(sc) else sc
    t8 = _num(df, "y_cdu_s7_t_8")

    # 执行器动作与贴限
    pump = _num(df, "act_cdu_s7_pump2_write_0")
    etv1 = _num(df, "act_tag_1785493045407")
    eev2 = _num(df, "act_cdu_s7_eev_2")

    # 安全壳事件
    ev_raw = df["events"].fillna("").astype(str) if "events" in df.columns else pd.Series([""] * n)
    ev_toks = [x for row in ev_raw for x in row.split(";") if x]
    n_fb = sum(1 for x in ev_toks if "fallback" in x.lower() or "estop" in x.lower())
    n_rate = sum(1 for x in ev_toks if x.startswith("rate:"))
    n_clip = sum(1 for x in ev_toks if x.startswith("clip:"))

    return dict(
        file=path.name, n=n, n_raw=n_raw, dur_min=dur_min, dt_med=dt_med,
        t9_mean=float(t9.mean()) if len(t9) else np.nan,
        t9_min=float(t9.min()) if len(t9) else np.nan,
        t9_max=float(t9.max()) if len(t9) else np.nan,
        heat_mean=float(heat.mean()) if len(heat) else np.nan,
        heat_min=float(heat.min()) if len(heat) else np.nan,
        heat_max=float(heat.max()) if len(heat) else np.nan,
        tsolve_mean=float(t_sv.mean()) if len(t_sv) else np.nan,
        tsolve_p50=float(t_sv.median()) if len(t_sv) else np.nan,
        tsolve_p95=float(t_sv.quantile(0.95)) if len(t_sv) else np.nan,
        tsolve_max=float(t_sv.max()) if len(t_sv) else np.nan,
        qp_stime_p95=float(q_st.quantile(0.95)) if len(q_st) else np.nan,
        qp_iter_mean=float(q_it.mean()) if len(q_it) else np.nan,
        qp_iter_max=float(q_it.max()) if len(q_it) else np.nan,
        tread_p50=float(t_rd.median()) if len(t_rd) else np.nan,
        twrite_p50=float(t_wr.median()) if len(t_wr) else np.nan,
        twrite_p95=float(t_wr.quantile(0.95)) if len(t_wr) else np.nan,
        ttick_p95=float(t_tk.quantile(0.95)) if len(t_tk) else np.nan,
        ttick_max=float(t_tk.max()) if len(t_tk) else np.nan,
        to_cnt=n_to, to_pct=n_to / n * 100.0,
        over600_cnt=n_over600, over600_pct=n_over600 / n * 100.0,
        over1s_cnt=n_over1s, over1s_pct=n_over1s / n * 100.0,
        inacc_cnt=n_inacc,
        dp_in2_pct=float(((dp - dp_sp).abs() <= 2.0).mean() * 100.0) if len(dp) else np.nan,
        dp10_in2_pct=float(((dp10 - dp_sp).abs() <= 2.0).mean() * 100.0) if len(dp10) else np.nan,
        dp_in6_pct=float(((dp - dp_sp).abs() <= 6.0).mean() * 100.0) if len(dp) else np.nan,
        dp_mae=float((dp - dp_sp).abs().mean()) if len(dp) else np.nan,
        dp_p95_err=float((dp - dp_sp).abs().quantile(0.95)) if len(dp) else np.nan,
        dp_min=float(dp.min()) if len(dp) else np.nan,
        p4_p50=float(p4.median()) if len(p4) else np.nan,
        p4_p95=float(p4.quantile(0.95)) if len(p4) else np.nan,
        p4_max=float(p4.max()) if len(p4) else np.nan,
        p4_gt175_pct=float((p4 > 175.0).mean() * 100.0) if len(p4) else np.nan,
        sc_min=float(sc.min()) if len(sc) else np.nan,
        sc10_min=float(sc10.min()) if len(sc10) else np.nan,
        sc_lt3_pct=float((sc < 3.0).mean() * 100.0) if len(sc) else np.nan,
        sc_lt5_pct=float((sc < 5.0).mean() * 100.0) if len(sc) else np.nan,
        t8_mean=float(t8.mean()) if len(t8) else np.nan,
        t8_max=float(t8.max()) if len(t8) else np.nan,
        t8_gt275_pct=float((t8 > 27.5).mean() * 100.0) if len(t8) else np.nan,
        etv1_med=float(etv1.median()) if len(etv1) else np.nan,
        etv1_act=_rate_per_min(etv1, dt_med),
        etv1_hi_pct=float((etv1 >= 84.5).mean() * 100.0) if len(etv1) else np.nan,
        etv1_lo_pct=float((etv1 <= 15.5).mean() * 100.0) if len(etv1) else np.nan,
        pump_med=float(pump.median()) if len(pump) else np.nan,
        pump_act=_rate_per_min(pump, dt_med),
        eev2_med=float(eev2.median()) if len(eev2) else np.nan,
        eev2_act=_rate_per_min(eev2, dt_med),
        ev_total=len(ev_toks), ev_fb=n_fb, ev_rate=n_rate, ev_clip=n_clip,
    )


def _fmt(v, spec=".2f", suf=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:{spec}}{suf}"


def build_report(r1: dict, r2: dict | None = None, skip_head: int = 0) -> str:
    lines = []
    if r2 is None:
        lines.append(f"# 单份闭环日志体检：{r1['file']}")
    else:
        lines.append(f"# 上台实测对比：{r1['file']}（旧） vs {r2['file']}（新）")
    if skip_head > 0:
        lines.append(f"> 统计窗口：去掉开头 {skip_head} 拍起步段")
    lines.append("")

    rows = [
        ("── 工况前提（先核对是否可比） ──", "", "", ""),
        ("有效拍数 / 时长", f"{r1['n']} 拍（{r1['dur_min']:.1f} min）",
         f"{r2['n']} 拍（{r2['dur_min']:.1f} min）" if r2 else "", ""),
        ("进水温度 T9（均 / 范围）", f"{_fmt(r1['t9_mean'], '.1f')} ℃（{_fmt(r1['t9_min'], '.1f')}–{_fmt(r1['t9_max'], '.1f')}）",
         f"{_fmt(r2['t9_mean'], '.1f')} ℃（{_fmt(r2['t9_min'], '.1f')}–{_fmt(r2['t9_max'], '.1f')}）" if r2 else "",
         f"{r2['t9_mean'] - r1['t9_mean']:+.2f} ℃" if (r2 and np.isfinite(r1['t9_mean']) and np.isfinite(r2['t9_mean'])) else ""),
        ("估计热量 heat_kw（均 / 范围）", f"{_fmt(r1['heat_mean'], '.1f')} kW（{_fmt(r1['heat_min'], '.1f')}–{_fmt(r1['heat_max'], '.1f')}）",
         f"{_fmt(r2['heat_mean'], '.1f')} kW（{_fmt(r2['heat_min'], '.1f')}–{_fmt(r2['heat_max'], '.1f')}）" if r2 else "", ""),
        ("── 求解实时性（核心看这里） ──", "", "", ""),
        ("求解超时拍数 / 占比", f"{r1['to_cnt']} 拍（{r1['to_pct']:.2f}%）",
         f"{r2['to_cnt']} 拍（{r2['to_pct']:.2f}%）" if r2 else "",
         f"{r2['to_pct'] - r1['to_pct']:+.2f} pp" if r2 else ""),
        ("t_solve 均值 / 中位 p50", f"{_fmt(r1['tsolve_mean'], '.1f')} / {_fmt(r1['tsolve_p50'], '.1f')} ms",
         f"{_fmt(r2['tsolve_mean'], '.2f')} / {_fmt(r2['tsolve_p50'], '.2f')} ms" if r2 else "",
         f"快 {r1['tsolve_mean'] / max(r2['tsolve_mean'], 1e-6):.1f}×" if (r2 and np.isfinite(r1['tsolve_mean']) and np.isfinite(r2['tsolve_mean'])) else ""),
        ("t_solve p95 / 最大值", f"{_fmt(r1['tsolve_p95'], '.1f')} / {_fmt(r1['tsolve_max'], '.1f')} ms",
         f"{_fmt(r2['tsolve_p95'], '.2f')} / {_fmt(r2['tsolve_max'], '.2f')} ms" if r2 else "",
         f"p95 快 {r1['tsolve_p95'] / max(r2['tsolve_p95'], 1e-6):.1f}×" if (r2 and np.isfinite(r1['tsolve_p95']) and np.isfinite(r2['tsolve_p95'])) else ""),
        ("QP 迭代次数（均 / 最大）", f"{_fmt(r1['qp_iter_mean'], '.1f')} / {_fmt(r1['qp_iter_max'], '.0f')}",
         f"{_fmt(r2['qp_iter_mean'], '.2f')} / {_fmt(r2['qp_iter_max'], '.0f')}" if r2 else "", ""),
        ("写网关 t_write（p50 / p95）", f"{_fmt(r1['twrite_p50'], '.1f')} / {_fmt(r1['twrite_p95'], '.1f')} ms",
         f"{_fmt(r2['twrite_p50'], '.1f')} / {_fmt(r2['twrite_p95'], '.1f')} ms" if r2 else "", ""),
        ("整拍 t_tick（p95 / 最大 / >1s）", f"{_fmt(r1['ttick_p95'], '.0f')} / {_fmt(r1['ttick_max'], '.0f')} ms（>1s: {r1['over1s_cnt']}）",
         f"{_fmt(r2['ttick_p95'], '.0f')} / {_fmt(r2['ttick_max'], '.0f')} ms（>1s: {r2['over1s_cnt']}）" if r2 else "", ""),
        ("── 控制效果（验收指标） ──", "", "", ""),
        ("压差 dp 带内率（10s 均 ±2 kPa）", _fmt(r1["dp10_in2_pct"], ".1f", "%"),
         _fmt(r2["dp10_in2_pct"], ".1f", "%") if r2 else "",
         f"{r2['dp10_in2_pct'] - r1['dp10_in2_pct']:+.1f} pp" if (r2 and np.isfinite(r1['dp10_in2_pct'])) else ""),
        ("压差 dp 实时带内率（±2 / ±6）", f"{_fmt(r1['dp_in2_pct'], '.1f', '%')} / {_fmt(r1['dp_in6_pct'], '.1f', '%')}",
         f"{_fmt(r2['dp_in2_pct'], '.1f', '%')} / {_fmt(r2['dp_in6_pct'], '.1f', '%')}" if r2 else "", ""),
        ("压差 MAE / p95 偏差 / 最低", f"{_fmt(r1['dp_mae'], '.2f')} / {_fmt(r1['dp_p95_err'], '.2f')} / {_fmt(r1['dp_min'], '.1f')} kPa",
         f"{_fmt(r2['dp_mae'], '.2f')} / {_fmt(r2['dp_p95_err'], '.2f')} / {_fmt(r2['dp_min'], '.1f')} kPa" if r2 else "", ""),
        ("回液压力 P4（p50 / p95 / max）", f"{_fmt(r1['p4_p50'], '.1f')} / {_fmt(r1['p4_p95'], '.1f')} / {_fmt(r1['p4_max'], '.1f')} kPa（>175: {_fmt(r1['p4_gt175_pct'], '.1f', '%')}）",
         f"{_fmt(r2['p4_p50'], '.1f')} / {_fmt(r2['p4_p95'], '.1f')} / {_fmt(r2['p4_max'], '.1f')} kPa（>175: {_fmt(r2['p4_gt175_pct'], '.1f', '%')}）" if r2 else "", ""),
        ("过冷度 SC（逐秒最低 / 10s 均最低）", f"{_fmt(r1['sc_min'], '.2f')} / {_fmt(r1['sc10_min'], '.2f')} K（<3K: {_fmt(r1['sc_lt3_pct'], '.1f', '%')}）",
         f"{_fmt(r2['sc_min'], '.2f')} / {_fmt(r2['sc10_min'], '.2f')} K（<3K: {_fmt(r2['sc_lt3_pct'], '.1f', '%')}）" if r2 else "", ""),
        ("泵前液温 T8（均 / 最高 / >27.5）", f"{_fmt(r1['t8_mean'], '.2f')} / {_fmt(r1['t8_max'], '.2f')} ℃（{_fmt(r1['t8_gt275_pct'], '.1f', '%')}）",
         f"{_fmt(r2['t8_mean'], '.2f')} / {_fmt(r2['t8_max'], '.2f')} ℃（{_fmt(r2['t8_gt275_pct'], '.1f', '%')}）" if r2 else "", ""),
        ("── 执行器动作量与安全事件 ──", "", "", ""),
        ("ETV1 水阀动作量 / 中位开度", f"{_fmt(r1['etv1_act'], '.2f')} %/min（中位 {_fmt(r1['etv1_med'], '.1f', '%')}）",
         f"{_fmt(r2['etv1_act'], '.2f')} %/min（中位 {_fmt(r2['etv1_med'], '.1f', '%')}）" if r2 else "",
         f"{(r2['etv1_act'] / r1['etv1_act'] - 1) * 100:+.1f}%" if (r2 and np.isfinite(r1['etv1_act']) and r1['etv1_act'] > 1e-6) else ""),
        ("ETV1 贴上限(≥85) / 贴下限(≤15)", f"{_fmt(r1['etv1_hi_pct'], '.1f', '%')} / {_fmt(r1['etv1_lo_pct'], '.1f', '%')}",
         f"{_fmt(r2['etv1_hi_pct'], '.1f', '%')} / {_fmt(r2['etv1_lo_pct'], '.1f', '%')}" if r2 else "", ""),
        ("Pump2 动作量 / 中位频率", f"{_fmt(r1['pump_act'], '.2f')} Hz/min（中位 {_fmt(r1['pump_med'], '.1f')} Hz）",
         f"{_fmt(r2['pump_act'], '.2f')} Hz/min（中位 {_fmt(r2['pump_med'], '.1f')} Hz）" if r2 else "", ""),
        ("安全事件（回退急停 / 限速 / 限幅）", f"回退急停 {r1['ev_fb']} / 限速 {r1['ev_rate']} / 限幅 {r1['ev_clip']}",
         f"回退急停 {r2['ev_fb']} / 限速 {r2['ev_rate']} / 限幅 {r2['ev_clip']}" if r2 else "", ""),
    ]

    if r2 is None:
        lines.append("| 指标 | 实测结果 |")
        lines.append("|---|---|")
        for k, v1, _, _ in rows:
            lines.append(f"| **{k}** | {v1} |" if k.startswith("──") else f"| {k} | {v1} |")
    else:
        lines.append("| 指标 | 旧版（参考） | 新版（优化后） | 变化 |")
        lines.append("|---|---|---|---|")
        for k, v1, v2, dv in rows:
            lines.append(f"| **{k}** | | | |" if k.startswith("──") else f"| {k} | {v1} | {v2} | {dv} |")

    # 自动简评
    lines.append("")
    lines.append("## 自动简评")
    tgt = r2 if r2 is not None else r1
    if r2 is not None and np.isfinite(r1["t9_mean"]) and np.isfinite(r2["t9_mean"]) and abs(r2["t9_mean"] - r1["t9_mean"]) > 1.0:
        lines.append(f"- ⚠ **工况提醒**：两段冷却水进水温度 T9 均值相差 {abs(r2['t9_mean'] - r1['t9_mean']):.2f} ℃（超过 1 ℃），对比 P4 / 过冷度 / 阀位时请考虑 T9 差异。")
    if tgt["to_cnt"] == 0 and np.isfinite(tgt["tsolve_p95"]) and tgt["tsolve_p95"] < 50.0:
        lines.append(f"- ✅ **求解实时性达标**：超时 0 拍，t_solve p95 仅 {tgt['tsolve_p95']:.2f} ms（最大 {tgt['tsolve_max']:.2f} ms），远低于 600 ms 预算。")
    else:
        lines.append(f"- ⚠ **求解实时性需关注**：超时 {tgt['to_cnt']} 拍（{tgt['to_pct']:.2f}%），t_solve p95 = {_fmt(tgt['tsolve_p95'], '.1f')} ms。")
    if tgt["ev_fb"] == 0:
        lines.append("- ✅ **安全壳零回退/零急停**。")
    else:
        lines.append(f"- 🔴 **触发过安全壳回退/急停 {tgt['ev_fb']} 次**，请检查日志对应时刻。")
    if r2 is not None and np.isfinite(r1["etv1_act"]) and r1["etv1_act"] > 1e-6 and np.isfinite(r2["etv1_act"]):
        ch = (r2["etv1_act"] / r1["etv1_act"] - 1) * 100
        lines.append(f"- 水阀累计动作量变化：{r1['etv1_act']:.2f} → {r2['etv1_act']:.2f} %/min（{ch:+.1f}%）。")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="上台实测日志一键对比工具（原版 OSQP vs 新版 SSN）")
    ap.add_argument("csv1", type=Path, help="旧版 CSV（或单份待检 CSV）")
    ap.add_argument("csv2", type=Path, nargs="?", default=None, help="新版 CSV（可选；不填则只体检第一份）")
    ap.add_argument("--skip-head", type=int, default=0, help="跳过开头多少拍（稳态去头 300 s）")
    ap.add_argument("--dp-sp", type=float, default=206.0, help="压差目标值 kPa（默认 206）")
    ap.add_argument("--save", type=Path, default=None, help="将报告另存为 Markdown 文件")
    a = ap.parse_args()

    r1 = analyze_csv(a.csv1, skip_head=a.skip_head, dp_sp=a.dp_sp)
    r2 = analyze_csv(a.csv2, skip_head=a.skip_head, dp_sp=a.dp_sp) if a.csv2 else None
    md = build_report(r1, r2, skip_head=a.skip_head)
    print(md)
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(md, encoding="utf-8")
        print(f"已保存报告 → {a.save}")


if __name__ == "__main__":
    main()
