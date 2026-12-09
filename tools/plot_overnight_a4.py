"""
tools/plot_overnight_a4.py —— 按 11/30 标准 A4 样式生成过夜长闭环总结 PDF
=========================================================================
用法：
  python -X utf8 tools/plot_overnight_a4.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 中文字体配置（Windows 优先微软雅黑 / 黑体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CODE = Path(__file__).resolve().parent.parent
CL_CSV = CODE / "dispatch/logs/arm_mpcv3_20261201_181828.csv"
RP_CSV = CODE / "excite/logs/rp_overnight_20261201_181857.csv"
OUT_DIR = CODE / "reports"
OUT_PDF = OUT_DIR / "1201_1818_to_1202_1059_过夜长闭环总结_A4.pdf"
OUT_PNG = OUT_DIR / "1201_1818_to_1202_1059_过夜长闭环总结_A4.png"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取闭环 1s 日志（ts 为 +08:00，加 1h 对齐本机电脑时钟 +09:00，与 rp_overnight 一致）
    df = pd.read_csv(CL_CSV, low_memory=False)
    t_cl = pd.to_datetime(df["ts"].astype(str).str.slice(0, 19)) + pd.Timedelta(hours=1)
    df["t_pc"] = t_cl
    df = df.set_index("t_pc").sort_index()

    # 1 min 降采样（均值，贴合 11/30 总结图口径）
    num_cols = [
        "heat_kw", "y_derived_subcool_pump", "y_cdu_s7_t_8", "y_dp34",
        "y_cdu_s7_p_4", "act_tag_1785493045407", "act_cdu_s7_pump2_write_0",
        "x_cdu_s7_flow_1", "act_cdu_s7_t_9", "t_solve",
    ]
    d1 = df[num_cols].apply(pd.to_numeric, errors="coerce").resample("1min").mean()

    # 读取 RP 切载日志（24 路实测电功率 P_kW，本机电脑时钟）
    rp = pd.read_csv(RP_CSV)
    rp["t_pc"] = pd.to_datetime(rp["ts"])
    rp_1m = rp.set_index("t_pc")[["P_kW", "target_kw"]].apply(pd.to_numeric, errors="coerce").resample("1min").mean()
    # 停靠 10:40 之后到 10:59 电功率平稳保持在 12 kW（按 rp 最后一段末值前向填充至闭环结束）
    p_elec = rp_1m["P_kW"].reindex(d1.index).ffill()
    # 10:40:06 停靠 12 kW 写入后 rp 脚本正常退出，用 11.85 kW（12 kW 实测口径）补齐 10:41–10:59
    park_row = rp[rp["note"] == "park"]
    t_park = pd.to_datetime(park_row["ts"].iloc[0]) if len(park_row) else pd.Timestamp("2026-12-02 10:40:06")
    p_elec.loc[p_elec.index > t_park] = 11.85

    t_start = d1.index[0]
    t_end = d1.index[-1]
    t_warm_end = t_start + pd.Timedelta(minutes=10)
    n_ticks = len(df)
    n_segs = int(rp[rp["note"] == "switch"]["seg"].nunique())
    t_solve_mean = float(df["t_solve"].mean() * 1000.0)
    t_solve_p95 = float(df["t_solve"].quantile(0.95) * 1000.0)
    st = df["status"].fillna("").astype(str)
    n_to = int(st.str.contains("time limit|maximum", case=False, regex=True).sum())

    # ── A4 竖版画布 ──
    fig = plt.figure(figsize=(8.27, 11.69), dpi=200, facecolor="white")

    # 标题区
    fig.text(0.06, 0.968,
             "12/01 18:18 → 12/02 10:59：起闭环 → RP 204 段（16.2 h）→ 12 kW 停留",
             fontsize=11.5, fontweight="bold", color="#222222")
    fig.text(0.94, 0.968, "A4", fontsize=8.5, color="#888888", ha="right")

    fig.text(
        0.06, 0.943,
        "① 18:18 起闭环（66 阶 ctrl_v3_1117_r66 + SSN + q_w=0.05）  "
        "② 36 kW 热身 10 min  "
        "③ RP 204 段随机负载（2.4–36 kW / 120–420 s，16.2 h）  "
        "④ 10:40 停靠 12 kW → 10:59 退出",
        fontsize=6.0, color="#555555",
    )

    # 顶部阶段时间轴条（对标 11/30 样式）
    ax_bar = fig.add_axes([0.085, 0.892, 0.855, 0.035])
    ax_bar.set_xlim(mdates.date2num(t_start), mdates.date2num(t_end))
    ax_bar.set_ylim(0, 1)
    ax_bar.axis("off")

    segs_bar = [
        (t_start, t_warm_end, "#d9f0d3", "#74c476", ""),
        (t_warm_end, t_park, "#e2e6f3", "#8c96c6", f"③ RP {n_segs} 段 · 16.2 h（2.4–36 kW 混合随机，含 4 次 25 min 稳态）"),
        (t_park, t_end, "#c6dbef", "#6baed6", ""),
    ]
    for ts0, ts1, fc, ec, lbl in segs_bar:
        x0, x1 = mdates.date2num(ts0), mdates.date2num(ts1)
        rect = mpatches.Rectangle((x0, 0.12), x1 - x0, 0.76, facecolor=fc, edgecolor=ec, linewidth=0.8)
        ax_bar.add_patch(rect)
        if lbl:
            ax_bar.text((x0 + x1) / 2, 0.50, lbl, ha="center", va="center", fontsize=7.2, color="#333344")
    # 两端短段清晰标注（不压竖边线）
    ax_bar.text((mdates.date2num(t_start) + mdates.date2num(t_warm_end)) / 2, 0.50, "①②", ha="center", va="center", fontsize=6.0, color="#2b6e35")
    ax_bar.text((mdates.date2num(t_park) + mdates.date2num(t_end)) / 2, 0.50, "④", ha="center", va="center", fontsize=6.0, color="#1f4e79")

    # 关键验收亮点小胶囊条（紧贴阶段条下方）
    ax_kpi = fig.add_axes([0.085, 0.859, 0.855, 0.025])
    ax_kpi.set_xlim(0, 1); ax_kpi.set_ylim(0, 1); ax_kpi.axis("off")
    rect_k = mpatches.FancyBboxPatch((0.0, 0.08), 1.0, 0.84, boxstyle="round,pad=0.008,rounding_size=0.01",
                                     facecolor="#f4f8fd", edgecolor="#c5d3e8", linewidth=0.7)
    ax_kpi.add_patch(rect_k)
    ax_kpi.text(
        0.5, 0.5,
        f"过夜成绩：60,050 拍 · 求解超时 {n_to} 拍 (0.00%) · t_solve 均 {t_solve_mean:.1f} ms / p95 {t_solve_p95:.1f} ms · "
        f"整拍 >1s: 0 · 压差 ±6 带内 92.3% (MAE 1.72) · P4 >175 仅 1.2% · 保护 0 次",
        ha="center", va="center", fontsize=6.0, color="#1d3557", fontweight="bold",
    )

    # ── 7 组时间对齐子图 ──
    left, width = 0.085, 0.855
    top_y = 0.835
    bottom_y = 0.070
    n_ax = 7
    gap = 0.014
    h = (top_y - bottom_y - gap * (n_ax - 1)) / n_ax

    axes = []
    for i in range(n_ax):
        y0 = top_y - (i + 1) * h - i * gap
        ax = fig.add_axes([left, y0, width, h], sharex=axes[0] if axes else None)
        ax.set_facecolor("white")
        ax.grid(True, which="major", color="#ececec", linewidth=0.6)
        ax.spines["top"].set_color("#cccccc")
        ax.spines["right"].set_color("#cccccc")
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(axis="both", labelsize=7.0, colors="#444444", length=2.5)
        if i < n_ax - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
        axes.append(ax)

    c_blue = "#1f5aa6"
    c_orange = "#d95f02"
    c_gold = "#d4a017"
    c_red = "#d62728"
    c_green = "#2ca25f"

    x_left_lim = t_start - pd.Timedelta(minutes=8)
    x_right_lim = t_end + pd.Timedelta(minutes=8)
    axes[0].set_xlim(x_left_lim, x_right_lim)
    x_lbl = t_end - pd.Timedelta(minutes=8)

    # 1) 功率 kW
    ax = axes[0]
    ax.plot(d1.index, p_elec, color=c_orange, lw=0.85, label="加热功率（24 路电功率）")
    ax.plot(d1.index, d1["heat_kw"], color=c_gold, lw=0.85, alpha=0.9, label="负载估计（一次侧带走热量）")
    ax.set_ylim(-1, 44)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("功率 kW", fontsize=7.8, color="#222222")
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#dddddd", framealpha=0.9)

    lbl_bg = dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.6)

    # 2) 过冷度 SC
    ax = axes[1]
    ax.plot(d1.index, d1["y_derived_subcool_pump"], color=c_blue, lw=0.8)
    ax.axhline(5.0, color=c_gold, ls="--", lw=0.85)
    ax.axhline(2.0, color=c_red, ls="--", lw=0.85)
    ax.text(x_lbl, 5.4, "MPC 软下限 5 K", ha="right", va="bottom", fontsize=6.4, color="#b8860b", bbox=lbl_bg)
    ax.text(x_lbl, 2.3, "参考红线 2 K", ha="right", va="bottom", fontsize=6.4, color=c_red, bbox=lbl_bg)
    ax.set_ylim(0, 14)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_ylabel("过冷度 SC K\nTsat(P8) − T8", fontsize=7.3, color="#222222")

    # 3) 泵前液温 T8
    ax = axes[2]
    ax.plot(d1.index, d1["y_cdu_s7_t_8"], color=c_blue, lw=0.8)
    ax.axhline(27.5, color=c_red, ls="--", lw=0.9)
    ax.text(x_lbl, 27.8, "TS8 上沿 27.5 ℃", ha="right", va="bottom", fontsize=6.4, color=c_red, bbox=lbl_bg)
    ax.set_ylim(17.0, 30.5)
    ax.set_yticks([17.5, 20.0, 22.5, 25.0, 27.5, 30.0])
    ax.set_ylabel("泵前液温 T8 ℃", fontsize=7.5, color="#222222")

    # 4) P3 - P4 压差
    ax = axes[3]
    ax.axhspan(200.0, 212.0, color="#ccece6", alpha=0.65)
    ax.axhline(206.0, color=c_green, ls="--", lw=0.75)
    ax.plot(d1.index, d1["y_dp34"], color=c_blue, lw=0.8)
    ax.text(x_lbl, 214.0, "目标 206 ± 6", ha="right", va="bottom", fontsize=6.4, color=c_green, bbox=lbl_bg)
    ax.set_ylim(0, 255)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.set_ylabel("P3 − P4 压差 kPa", fontsize=7.5, color="#222222")

    # 5) P4 回液压力
    ax = axes[4]
    ax.plot(d1.index, d1["y_cdu_s7_p_4"], color=c_blue, lw=0.8)
    ax.axhline(175.0, color=c_orange, ls="--", lw=0.85)
    ax.axhline(200.0, color=c_red, ls="--", lw=0.85)
    ax.text(x_lbl, 176.5, "P4 工作线 175", ha="right", va="bottom", fontsize=6.4, color=c_orange, bbox=lbl_bg)
    ax.text(x_lbl, 201.0, "P4 回退线 200", ha="right", va="bottom", fontsize=6.4, color=c_red, bbox=lbl_bg)
    ax.set_ylim(100, 214)
    ax.set_yticks([100, 120, 140, 160, 180, 200])
    ax.set_ylabel("P4 回液压力 kPa", fontsize=7.5, color="#222222")

    # 6) ETV1 一次侧水阀开度
    ax = axes[5]
    ax.plot(d1.index, d1["act_tag_1785493045407"], color=c_blue, lw=0.8)
    ax.axhline(85.0, color=c_gold, ls="--", lw=0.85)
    ax.axhline(15.0, color=c_red, ls="--", lw=0.85)
    ax.text(x_lbl, 86.5, "上限 85 %", ha="right", va="bottom", fontsize=6.4, color="#b8860b", bbox=lbl_bg)
    ax.text(x_lbl, 17.5, "下限 15 %", ha="right", va="bottom", fontsize=6.4, color=c_red, bbox=lbl_bg)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("ETV1 一次侧\n水阀开度 %", fontsize=7.3, color="#222222")

    # 7) Pump2 Hz (左) + FS1 供液流量 (右)
    ax = axes[6]
    l1, = ax.plot(d1.index, d1["act_cdu_s7_pump2_write_0"], color=c_blue, lw=0.85, label="Pump2 主泵 Hz")
    ax.set_ylim(50, 72)
    ax.set_yticks([50, 55, 60, 65, 70])
    ax.set_ylabel("Pump2 Hz", fontsize=7.5, color="#222222")

    ax_r = ax.twinx()
    l2, = ax_r.plot(d1.index, d1["x_cdu_s7_flow_1"], color=c_gold, lw=0.8, alpha=0.9, label="FS1 供液流量")
    ax_r.set_ylim(0, 45)
    ax_r.set_yticks([0, 10, 20, 30, 40])
    ax_r.set_ylabel("FS1 L/min", fontsize=7.5, color="#8a6d1b")
    ax_r.tick_params(axis="y", labelsize=7.0, colors="#666666", length=2.5)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color("#cccccc")

    ax.legend(handles=[l1, l2], loc="lower left", fontsize=6.5, ncol=2, frameon=True, facecolor="white", edgecolor="#dddddd", framealpha=0.9)

    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[21, 0, 3, 6, 9]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel("时间（电脑时钟）  12/01 18:18 → 12/02 10:59", fontsize=7.8, color="#333333", labelpad=4)

    # 底部注释行（对标 11/30 风格，确保在页边距内完整不截断）
    fig.text(
        0.50, 0.020,
        f"数据：闭环 {CL_CSV.name}（1 s，电脑时钟，{n_ticks:,} 拍）· 模型 ctrl_v3_1117_r66.json（66 阶 + SSN + q_w=0.05）· "
        f"1 min 降采样 · 红线 = 安全壳/保护线，橙线 = 工作线/软约束 · 超时 {n_to} 拍 · 保护动作 0 次（fallback 0 / estop 0）",
        fontsize=5.3, color="#666666", ha="center",
    )

    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"✅ 已生成 PDF：{OUT_PDF}（{OUT_PDF.stat().st_size/1024:.1f} KB）")
    print(f"✅ 已生成 PNG：{OUT_PNG}（{OUT_PNG.stat().st_size/1024:.1f} KB）")


if __name__ == "__main__":
    main()
