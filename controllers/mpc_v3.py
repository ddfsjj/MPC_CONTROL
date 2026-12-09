"""
controllers/mpc_v3.py —— V3 控制器（保护 > C0 压差 P3 − P4 = 206 > TS8 温度范围），V3-控制器 第 ④ 步（11/06）
=========================================
小白解释：
  优化、限速、区间控制、软约束都沿用 controllers/mpc.py 的 MPC；V3 只加这几样（全部写进模型 / 约束 / 目标，不写 if，黄金法则 5）：
  ① 冷却水阀两种刻度（11/06 你定 A + 辨识结果）：模型里冷却水阀占两列——
       "热量 ÷ 冷却水流量"（TS6 / TS8 吃这列；控制器真正动的就是它，HeatFlowCurve，每拍 set_heat 换算），
       "冷却水流量"（P3 − P4、P7、过冷度、P4 吃这列；不是独立执行器，由同一开度算出）。
     观测器按实际开度算两列（模型状态准确）；预测时把"流量列"按当前开度线性化折进"热量列"：流量 = 热量 / x → d流量 / dx = −流量² / 热量。
     这个折算每拍随开度变，优化矩阵只改数值、不改结构（OSQP 原地更新）。
  ② 泵按 (Hz/55)² 刻度（辨识用的写法，折线表换算）。
  ③ 目标（优先级靠权重和软约束分层）：
       保护：TS6 ≤ Tset + 2.5 − 0.5（内部留 0.5 K）、P7 ≤ 166、过冷度 ≥ 3 → 软约束，松弛代价 1e4（远大于其余）；
       C0：P3 − P4 = 206，± 2 内轻拉（区间控制），出带重罚；
       温度：TS8 带 Tset ± 1.5，上沿出带正常罚、下沿出带罚 1/10（防低负载拿泵去凑温度），带内轻拉向 Tset ——
            用三行共享 TS8 测量的输出实现（上沿行 / 下沿行 / 中心行），观测器只用第一行的测量（另两行测量噪声设极大）。
     Tset 每拍可改（set_tset），为 X1（换设定）留口。
  ④ 预测 240 s（TS8 对冷却水阀 63 % 要 83–99 s，前面还有纯滞后，120 s 看不完）。
  ⑤ 观测器（11/06 晚，obs="load" 默认）：负载状态 w（P3 − P4 kPa 当量，P3 − P4 直接 = w，其余输出经快慢两个一阶）+ TS6 / TS8 / P7 / 过冷度 / P4 各一个慢偏差；
     预测里"冷却水热量会跟上负载"（两级 30 s 惯性，F = F0 + κ·F1）。obs="const" = ④ 的常值扰动（对照）。报告 reports/sim_1106/V3_5_观测器_1106.md。

    mpc = MPCv3.build(); mpc.reset(u_now, y_now); mpc.set_heat(q60); mpc.set_tset(27.0)
    u = mpc.step(mpc.meas(y), mpc.sp())
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.linalg import solve_discrete_are

from controllers.input_curve import InputCurve
from controllers.mpc import MPC
from controllers.mpc_v2 import HeatFlowCurve, heat_kw  # noqa: F401

ROOT = Path(__file__).parent.parent
PUMP, EEV2, ETV1, T9, EEV3, ETVF = "cdu_s7_pump2_write_0", "cdu_s7_eev_2", "tag_1785493045407", "cdu_s7_t_9", "cdu_s7_eev_3", "etv1_flow"
DP, TS6, TS8, P7, SC, P4 = "dp34", "cdu_s7_t_6", "cdu_s7_t_8", "cdu_s7_p_7", "derived_subcool_pump", "cdu_s7_p_4"
TS8_LO, TS8_MID = "ts8_lo", "ts8_mid"                      # TS8 的下沿行、中心行（和 TS8 共用一个测量）
SC2 = "sc_floor"                                           # 11/10 过冷度第二层（复制过冷度那一行、下限 sc_floor，越线代价单独取 slack_w_out）
CAV = "cav_margin"                                         # 防抽空余量 = 过冷度 − 3 ×［(Hz/55)² 刻度 − 60 Hz 时的值］/ 60 Hz 时的值（和过冷度共用测量，11/07）
V3_MODEL = ROOT / "sim/ctrl_v3_1117_r66.json"   # 12/02 正式定稿：66 阶正交可观子空间无损降阶模型（由 ctrl_v3_1117.json 292→66 阶，步响应误差 6.67e-14，卡尔曼观测器 100% 等价，12/01–12/02 16.7h / 60,050 拍实机过夜 0 超时均值 4.0 ms 验收通过；1 秒回退 = 改回 sim/ctrl_v3_1117.json 或用 PLATFORM_V3_OVER["model"] 覆盖）
BAND_H = 30.0                                               # 单边区间的"另一边"放多远（K）：带 = [上沿 − 2H, 上沿]，下面那边等于不管

# 11/15 约束收缩预设（rigid tube，K=0）：δ 取自 11/13 闭环日志 pred90 残差 P95（33 份日志按负载段加权）
# TS6 1.5 K（36 kW 段标定 1.54，独立复核过）——**只留 TS6 一路**，理由见下。
#
# 11/15 晚更正：11/14–11/15 白天所有收缩实验里，P7 与过冷两路其实一直没生效——
#   MPCv3.reset() 会按当前工作点用 _yb_eng 重建 y_lo/y_hi，把 set_tightening 压的 δ 抹掉，
#   只有 TS6 靠 _tset_apply() 自己减 δ 而幸存（reset() 已修：重建后刷新 _y_lo0/_y_hi0 再压一遍）。
# 修好之后逐路实测（d0 900 拍，失配 p7_bias=0/5/10）：
#   只 P7       P7max 177.9 / 171.7 / 172.3，TS6 冲 36.1 K、过冷掉到 1.40，且求解慢 3 倍（15 % 拍 >1 s）→ 有害
#   只过冷(+2)  P7max 比不收缩还高 3 kPa（抬过冷下限要开阀，阀一开就顶 P7），三路一起时把 P7 顶高 5.5 kPa → 有害
#   {P7,TS6}   P7max 155.1 / 160.7 / 159.5，TS6max 比只 TS6 再低 0.1–0.6 K，阀动作少 2–24 %
#   只 TS6      P7max 155.7 / 158.9 / 161.1（六点网格已验证 155.7–166.5、零穿 168），求解最快（均值 0.12 s）
# 11/15 晚补跑六点全程 + x1（reports/sim_1115/S0收尾_P7TS6与x1_1115.md）：
#   六点：{P7,TS6} 相对 {TS6} 改善 3 / 持平 1 / 退化 2，Δ −5.80 ~ +1.82（退化点余量 7–9 kPa，改善点贴线）；
#         最坏 166.53→160.73，穿 168 全 0，阀动作 −12.6 %，最差过冷 1.92→2.06
#   x1  ：旧「三条贴界→不可用」作废。不收缩 10.4 % → 只 TS6 7.9 % → {P7,TS6} 3.4 %（最差 Tset=29 段 27 %→11.3 %、
#         末段 6.0 %→0 %）；代价 solve 均值 2.1×、非最优 12.4→14.0 %（P95 1.83 s 与基线持平，基线本就 6.6 % 超预算）
#   为什么两路互补：TS6 在低负载长期在界外 1.8–6.5 K（松弛常驻、几乎无权限），d0 高负载段只在界外 1.5–3.1 K（真在起作用）
# 上台包暂仍取「只 TS6」——不是因为它更好，而是 {P7,TS6} 全押在 δ_P7=6.0 上，而 6.0 只是"最好情况"
#   （全量日志 P95 10.35、20–30 kW 段 13.47），且 11/15「δ_P7 6/10/14 逐位相同」是被 reset bug 造出来的假象，
#   δ_P7 至今未真正标定。先扫 δ_P7 再换预设；换之前 {P7,TS6} 只是候选。
V3_TIGHT = {TS6: (0.0, 1.5)}
V3_TIGHT_P7TS6 = {P7: (0.0, 6.0), TS6: (0.0, 1.5)}   # 候选：六点最坏 166.53→160.73、x1 >168 10.4%→3.4%，等 δ_P7 标定
# 弃用记录：原 {P7:(0,6), TS6:(0,1.5), SC:(2,0)} 在 reset 修好之后实测 d0 pb=0/5 得 160.6/165.3（只 TS6 是 155.7/158.9），
# 且求解 P95 1.2–1.8 s、15 % 的拍超过 1 s 预算 —— 过冷那一路是净负担，不要再加回来
# x1 已重判：只 TS6 把 >168 从 10.4 % 压到 7.9 %、{P7,TS6} 压到 3.4 %，"不可用"不成立；x1 求解本就吃紧（基线 6.6 % 拍超 1 s）

# 11/15 新息门控预设：只开压差（DP）。依据 analysis/innov_stats_1115.py 对 92 份闭环日志 / 50 h 的统计——
#   全通道 |z|>31σ 的拍数：DP 15 拍（80% 是孤立单点）、P4 8 拍（37.5%）、TS6 1 拍、TS8 1 拍、P7 1 拍、过冷 0 拍。
#   其余通道的大新息 94% 连续同号 = 真瞬态 / 模型失配，开门控只会把保护推迟一拍，所以不开。
#   DP 是负载状态 w 的直接测量（P3−P4），一个 +50 kPa 单点野值会被当成 +33 kW 假负载（离线实测 w 跳 30 kPa、阀动 21%）。
# k1 = k2 = 31（纯拒绝，无 Huber）：保证正常工况一次都不触发——可用"开 vs 不开逐拍相同"来验证。
V3_GATE = dict(persist=2, channels={DP: (31.0, 31.0)})

V3_DEFAULTS = dict(
    Np=240, Nc=10, dp_sp=206.0, dp_band=6.0, tset=27.0, ts8_band=1.5, ts6_above=2.5, ts6_margin=0.5,   # 11/23：dp 带 ±2 → ±6（原 2.0；回退 = 改回 2.0）
    Q={DP: 10.0, TS8: 3.0, TS8_LO: 0.3, TS8_MID: 0.1, TS6: 0.0, P7: 0.0, SC: 0.0, P4: 0.0, "cav_margin": 0.0},   # 没写的输出基础 MPC 默认权重 1 且拉在当前值——防抽空余量只当约束，必须写 0（11/07 漏写过一次）
    R={PUMP: 1.0, EEV2: 1.0, ETV1: 30.0},   # 11/07 冷却水阀 1 → 5（动作点拉开后阀动作太猛）；11/07 深夜修正离线接法后 5 → 30：5 时热量写法假台满载开局 TS6 30.3、阀 37–100 % 来回，30 时 TS6 ≤ 28.5（15 + 去掉温升上限也行，但 36 → 2.4 回带 212 s）
    zone_q_in={DP: 0.5, TS8: 0.0, TS8_LO: 0.0},   # 11/23：带内拉向 206 的权重 3 → 0.5（配合 ±6 的宽带；回退 = 改回 3.0）
    y_lim={P7: (-np.inf, 164.0), SC: (3.0, np.inf)}, slack_weight=1e4,   # 11/08 你同意：P7 内部守 164、166 兜底（同 TS6 留 0.5 K；11/08 离线冷水 / 换 Tset 时 P7 冲到 167–169）
    r_meas={DP: 0.5, TS6: 0.01, TS8: 0.01, P7: 1.0, SC: 0.02, P4: 1.0}, kf_qd={DP: 1e-2, TS6: 1e-4, TS8: 1e-4, P7: 1e-3, SC: 1e-4, P4: 1e-3},
    kf_q=1e-4, hold={EEV2: 50.0}, hold_ref={EEV2: 0.0},
    # 11/06 晚你定 B：温度两路的负载形状只留暂态（稳态为零，温度稳态交给实测冷却水热量那一路），温度偏差跟踪速度同 ④（1e-4）——平时负载估计慢漂时不把温度预测带偏
    obs="load", load_shape=ROOT / "sim/v3_load_shape_1107_mixA.json", q_w=0.05, q_c=0.0, d_outs=(TS6, TS8, P7, SC, P4),   # 12/01 实机优化：q_w 0.5→0.05，抑制真机1秒滞后引起的观测器2秒乒乓拉锯（原0.5可随时经 over["q_w"]=0.5 回退）；形状：TS6 / TS8 / P4 同 ⑤（_1106_hp），过冷度用 11/07 大降重拟的；P7 11/07 晚退回 _1106_hp
    q_out={TS6: 1e-4, TS8: 1e-4, P7: 1e-2, SC: 1e-5, P4: 1e-2},   # 11/08 修28：P7 / P4 偏差适应 1e-4 → 1e-2（托盘脱离时它们和负载形状对不上的部分由自己的偏差吸收，负载估计贴住压差）：2.5 第 1 次脱离 270 → 62 s，2.3 降 52 / 55 / 59 s；真台回放 G2 不变
    q_fc=dict(gain=1.5, tau=(30.0, 30.0)),   # 每 kPa 当量 w ≈ 1.5 kW 热量，两级 30 s；11/07 试过 2.5 kW / 两级 5 s，平时 TS6 预测 0.87 → 2.15 K，退回
    zero_in=tuple((o, u) for o in (TS6, TS8, P7) for u in (PUMP, EEV2)),   # 11/08 修26：去掉"泵 / 旁通 → TS6、TS8、P7"（模型里极小、方向不可靠；托盘脱离时被当救命稻草，推泵 + 开旁通到头、实际升温越线）；真台回放 G2 不变，托盘脱离 2.4 三次全守住，突降 / 2.2 / 2.3 / 稳态不变。原 ()
    q_heat=None,   # 冷却水带走热量当第 7 个测量（核对负载是不是真变了）：dict(r=测量噪声 kW², q_dp=压差偏差噪声)；None = 不用
    solve_time_limit=0.6,   # 求解器每拍最多算 0.6 s（1 s 一拍要留余量）；没算完就用当时的近似解，下一拍接着从它算（warm start）
    # 11/07 你定"突降后短时放松压差、不能让托盘流量崩"：预测前段压差权重轻（前 t1 s 乘 r，t1 → t2 线性回到 1），控制器不急着推泵补压差；
    # 压差另设下限 176 kPa（206 − 30）当保护（软约束，同过冷度级）——11/04 实测压差 ≥ 178 时三个托盘流量都是 100 %，只在泵抽空、压差塌到 13–40 时才崩；186 太高会逼着推泵，不设则泵降到 50 Hz、压差塌到 112
    # 11/08 改 None（不放松）：放松是 11/07 在接错的离线脚本上加的；接法改对 + 冷却水阀按预测热量算（q_sched）之后，放松反而拖慢回带——2.3 三个来回 36 → 0 回带 129/107/125 → 54/54/58 s、升载压差最高 226 → 216、回带 62–69 → 10–19 s；7 场回归全过（V3修_升载推泵_1108.md 第 8 节）。原值 dict(r=0.05, t1=20, t2=60)
    dp_relax=None, dp_floor=186.0,   # 11/07 你定先 176、能抬就抬：装上冷却水温升上限后 186 过冷度不变差（36 → 0 2.52 vs 2.61）、C0 带内 82.5 → 97 %
    # 11/07：10 个动作点在时间上拉开（原来是第 0–9 s 各一个）——能计划"先关阀、过几十秒再推泵"；只改动作的时间安排，不加判断
    move_times=(0, 1, 2, 3, 4, 6, 9, 13, 20, 30),   # 拉到 45 s 那版开局冷却水阀来回、TS6 冲到 30.4（热量写法假台）；这版 + 冷却水阀变动代价 ×5 三组都守住
    # 11/07 你同意加"泵越快、要求的过冷度越多"：要求的过冷度 = 3 K ×（泵频率 / 60）²（泵相似律：抽空余量需求 ∝ 转速²），
    # 写成"防抽空余量 = 过冷度 − 3 × (v − v60) / v60 ≥ 3"，v = (Hz/55)²·100 是模型里泵的刻度、v60 = 60 Hz 时的 v；原"过冷度 ≥ 3"保留
    # 11/25 用户定：**去掉**（cav_k 0.0 = 不构建 cav_margin 行、不加那条约束），改成对过冷度本身设固定软下限
    #   （`config.yaml: analysis.mpc_y_bounds.derived_subcool_pump = [5.0, null]`）。
    #   依据：与模型 `SC←泵 +0.2` 的符号错误叠加时，泵速补偿会把 MPC 推进"升泵抬 SC"的死循环
    #   （11/25 20:03 实测：泵 58.7→69.6、SC 1.12、cav 0.08，越修越糟）。
    cav_k=0.0,
    # 求解精度（OSQP 设置），None = 默认；11/07 曾以为是精度问题，实为防抽空余量漏写权重 0
    osqp=None,
    # 11/07 你同意"保护严格压过 C0"：越线代价在平方项（slack_weight）之外加一次项，单位越线的代价（工程单位）；保护之间：过冷度 / 防抽空 / TS6 最高，P7 次之，压差下限再次
    # 11/07 试过 {过冷度 / 防抽空 / TS6: 1e5、P7: 1e4、压差下限: 1e3}：求解器大量算不完（800+ 拍）、冷却水阀 20–100 % 来回、C0 带内 20–60 %，抽空边推泵也没压住 → 不用
    slack_lin=None,
    # 11/07：冷却水温升的物理上限 = 冷凝温度（按 P7 算）+ cw_cap − T9（K）；None = 不用。实测 T10 − 冷凝温度 99 % < 2.02 K；满载时阀关小冷凝温度会升，余量要留够，上限只在突降后热量已没、阀很小时才压住
    cw_cap=5.0,
    # 11/08：冷却水阀开大对温度的作用 = 热量 × (1/新流量 − 1/旧流量)，和热量成正比。原来按"现在"的热量算（0 → 36 kW 升载第 1 秒只有 0.5 kW → 开阀几乎没用 → 控制器改推泵、压差冲高 60 kPa）；
    # True = 预测里第 k 秒按那一秒预测的热量算（热量跟上那条通道已经在预测热量，只是之前没用到阀门效果上）。只改预测矩阵里的数，不加判断
    cut_pred=(("dp34", "etv1_flow"),),   # 11/09 晚你同意设默认（原 ()）：真台重放 6 次降载前 10 s 想关冷却水阀 2/6 → 6/6；T9 25 闭环 V21 / V22 / V23 不退步（V23 回带 55–59 vs 51–61 s、过冷度 2.6–2.9 vs 2.6–2.8），代价满载 TS6 +0.9 K / P7 +5 kPa、V23 没算完的拍 170 vs 29（reports/sim_1109/night/）。11/09：决策用的预测表里切掉的"输入 → 输出"对（只改预测矩阵里的数，不加判断；zero_in 只切直连、状态耦合会绕回来切不干净）；() = 不切
    q_sched=True,   # 11/07 试 2.5 / 4 / 5 / 6：2.5、4 时满载开局（热量写法假台）TS6 冲到 30.0 / 29.7；6 时 36 → 0 C0 带内 77 %；5：TS6 最高 29.06、C0 97 %、真台关阀突降 TS6 预测 +1.59 / 实测 +1.04（原 +10.45）
    tset_rate=0.02,   # 11/09 你定 0.02（11/08 先 0.05）：运行中往下改 Tset 时生效值每秒最多降 0.02 K（降 2 K 约 100 s），往上改立即生效；离线 X1 29→27 超线 0 / 4 s（0.05 时 22 / 9 s）；None = 立即生效
    # 11/10 你定「突变时过冷度优先」：过冷度分两层——过冷度 ≥ sc_floor（2 K）这条越线代价取 slack_w_out 里的大数，比 TS6 / P7 / 过冷度 ≥ 3 都重；None = 不加（原样）
    sc_floor=None, slack_w_out=None,
    # 11/11 起步平滑（默认 None = 原样）：dict(offset=K, rate=K/s)。起闭环时只给 TS8 范围三行用的生效设定一条轨迹
    # = min(Tset, 起闭环时 TS8 实测 + offset + rate × 已走秒数)，走到 Tset 后就等于 Tset（往下改仍按 tset_rate 慢降、往上改立即生效）；
    # TS6 / P7 / 过冷度保护线不跟着动（仍按 Tset）。是设定值轨迹（同 V1 跟踪曲线），不是切换逻辑
    tset_start=None,
    # 11/15 约束收缩（默认 None = 关闭，轨迹与原来逐拍相同）。dict = {tag: (抬下界, 收上界)}，**工程单位**；
    # 开法：build(tightening=V3_TIGHT) 或 tightening={P7: (0, 6.0), TS6: (0, 1.5), SC: (2.0, 0)}
    # δ 的来源是 11/13 闭环日志 pred90 残差（见 analysis/tighten_calib.py），不依赖任何估计量，所以 w 被污染也不受影响
    tightening=None,
    # 11/26 **关闭**（原 11/25 晚开：ETV1 阈值 3 点）。理由：2A（P4 slack 1e5 → 3e4）把 P4 越线时的开阀速度
    #   从约 1.2 点/拍降到约 0.36 点/拍，**小于死区 3 点** → `_deadband` 每拍都把这次微动吞掉、want 冻在上一拍，
    #   一直冻结到误差累积够 3 点才跳一步，P4 的连续压制被改成"每 8 s 跳 3 点"的台阶，保护反而变钝、还多出小阶跃。
    #   另外 11/25 实测 want 每拍变化中位 0.00、>3 点只占 7 %——它昨天本来就没起作用（那 7 % 的死区不介入）。
    #   重开 = 改回 {"tag_1785493045407": 3.0}；若要保留吞微动、又不钝化 2A，阈值必须 ≤ 0.3 点（小于 2A 的每拍步长）。
    move_dead=None,
    ddu=0.0,   # 11/26：动作加速度惩罚（0 = 关）。昨晚 3636 拍阀反向 302 次、间隔中位 1 s——R 只罚 Δu 不罚反向，
               #   小幅反复几乎免费。>0 时在 QP 里加 ρ‖ΔΔu‖²，治"1 秒来回"这种抖动，不影响大行程保护动作。
    # 11/15 新息门控（默认 None = 关闭，轨迹与原来逐拍相同）。dict(persist=, channels={tag: (k1, k2)})，
    # 判据是归一化新息 z = ν / √diag(S)（单位方差）：|z|≤k1 全信、k1–k2 Huber、>k2 单点丢 / 连续 persist 拍同号收。
    # 阈值不能手调：analysis/innov_stats_1115.py 用真台日志标定，只有"孤立点为主"的通道才建议开。
    # 开法：build(innov_gate=V3_GATE) 或运行时 mpc.set_innov_gate(...)
    innov_gate=None,
    q_lead=None,   # 11/10 晚加 mix（0 = 原样，1 = 直接用负载状态 w，见 _correct）。11/09 晚「降载热量滞后」：dict(tau=60) = 冷却水阀刻度用的热量 = 实测 + 每 kPa 热量 ×（负载状态 − 它的 τ 秒一阶滞后）；None = 只用实测（原样）
    solver="ssn")  # 求解器选择："ssn" = 精确消去松弛 + 30 变量半光滑牛顿（与 OSQP 数学严格等价，快 50–150×、零超时）；"osqp" = 原版全量 OSQP（可随时一键回退）


class HeatFlowUACurve(HeatFlowCurve):
    """冷却水阀刻度 x = q / F4 + q^0.32 / (0.485 · F4^0.36)：冷却水温升 + 冷凝器换热温差（10/28 拟的 UA = 0.485 × q^0.68 × F4^0.36），
    和 analysis/v3_ident_1106.py 的 hfua 写法逐字相同（11/07 换写法）。阀开大 → F4 大 → x 小（单调递减）"""
    A, B, C = 0.32, 0.485, 0.36

    def fwd(self, u):
        f = self._f(u); q = max(self.q, 1e-6); return q / f + q ** self.A / (self.B * f ** self.C)

    def slope(self, u):
        f = self._f(u); q = max(self.q, 1e-6); return -(q / f ** 2 + self.C * q ** self.A / (self.B * f ** (self.C + 1))) * self._df(u)

    def inv(self, v):
        g = np.linspace(-20.0, 140.0, 1601); x = self.fwd(g)                     # 单调递减 → 反查
        return np.interp(np.asarray(v, float), x[::-1], g[::-1])

    def to_dict(self): return {"kind": "heatflowua", "q": self.q}


class HeatFlowSatCurve(HeatFlowCurve):
    """热量 ÷ 冷却水流量 r = q / F4，再平滑地压在物理上限 a 以下：x = r / (1 + (r/a)^p)^(1/p)（p = 4，r ≤ 0.4a 时偏差 < 1 %，严格单调）。
    物理：冷却水出水温度不可能高过冷凝温度（+ 余量），所以冷却水温升 r/1.161 ≤ 冷凝温度 + 2.5 − T9；阀关很小、热量还没降时 r 会虚高，
    按 r 线性外推就会把关阀后的液温升高算大很多倍（11/07：突降后关阀 TS6 实测 +1.0 ~ +1.2 K，模型算 +9 K）。a 每拍由 set_cap 用 P7 / T9 更新。"""
    P = 4.0

    def __init__(self, tu, tf, q: float = 20.0, a: float = 1e6):
        super().__init__(tu, tf, q); self.a = float(a)

    def _r(self, u): return self.q / self._f(u)

    def fwd(self, u):
        r = self._r(u); return r / (1.0 + (r / self.a) ** self.P) ** (1.0 / self.P)

    def slope(self, u):
        r = self._r(u); dr = -self.q * self._df(u) / self._f(u) ** 2
        return dr * (1.0 + (r / self.a) ** self.P) ** (-1.0 / self.P - 1.0)

    def inv(self, v):
        """解析精确反函数：x = r / (1 + (r/a)^p)^(1/p) ⇒ r = x / (1 - (x/a)^p)^(1/p)，再由 F4 = q / r 反查开度。
        替代原 3201 点网格插值，无网格误差且速度快几十倍。"""
        x = np.asarray(v, float)
        r_p = np.clip((np.maximum(x, 0.0) / self.a) ** self.P, 0.0, 1.0 - 1e-12)
        r = np.maximum(x, 1e-12) / (1.0 - r_p) ** (1.0 / self.P)
        f = np.maximum(self.q / r, self.F_MIN)
        u = np.interp(f, self.tf, self.tu) + np.minimum(f - self.tf[0], 0.0) / self.k_lo + np.maximum(f - self.tf[-1], 0.0) / self.k_hi
        return np.clip(u, -20.0, 140.0)

    def to_dict(self): return {"kind": "heatflowsat", "q": self.q, "a": self.a}


def pump_curve() -> InputCurve:
    u = np.arange(30.0, 80.5, 1.0); return InputCurve.table(u, (u / 55.0) ** 2 * 100.0)


class MPCv3(MPC):
    def __init__(self, *a, r_meas: dict | None = None, model_meta: dict | None = None, solve_time_limit: float = 0.0,
                 load_shape: dict | None = None, q_w: float = 0.5, q_c: float = 1e-5, d_outs: tuple = (), q_out: dict | None = None,
                 q_fc: dict | None = None, q_heat: dict | None = None, dp_relax: dict | None = None, move_times: tuple | None = None,
                 osqp: dict | None = None, q_sched: bool = False, dp_bias: dict | None = None, solver: str = "ssn", **kw):
        self._osqp = dict(osqp or {})
        self._solver = str(solver or "osqp").lower()
        self._in_ssn = False
        self._ssn_dirty = True
        self._dead: dict[str, float] = {}; self._u_last: dict[str, float] = {}   # 11/15 动作死区（build 里由 move_dead 填）
        self._relax = dp_relax; self._mt = tuple(move_times) if move_times else None; self._qs = bool(q_sched); self._stepping = False; self._dpb = dp_bias
        self._r = dict(r_meas or {}); self._meta = model_meta or {}; self.solve_time_limit = float(solve_time_limit); self._tl_on = False
        self._shape, self._q_w, self._q_c, self._d_outs, self._q_out = load_shape, float(q_w), float(q_c), tuple(d_outs), dict(q_out or {})
        self._yb_eng = dict(kw.get("y_bounds") or {}); self._qfc = q_fc if load_shape else None
        self._qh = q_heat if (load_shape and q_fc) else None; self._q_raw = 0.0; self._q_ref = 0.0
        if self._qh: self._d_outs = tuple(self._d_outs) + (DP,); self._q_out = {**self._q_out, DP: float(self._qh["q_dp"])}   # 压差也配慢偏差（热量不跟的压差变化归它）
        super().__init__(*a, **kw)
        self.kx, self.kf = self.in_tags.index(ETV1), self.in_tags.index(ETVF)
        self.tu = np.array(self._meta["etv1_table_u"], float); self.tf = np.array(self._meta["etv1_table_f"], float)
        self._lin_setup()

    # ---------- 构造 ----------
    @classmethod
    def build(cls, model=V3_MODEL, **over) -> "MPCv3":
        """读 V3_MODEL（默认 sim/ctrl_v3_1117.json），加 TS8 下沿 / 中心两行（复制 TS8 那一行），套 V3_DEFAULTS。"""
        P = dict(V3_DEFAULTS); P.update(over)
        m = json.loads(Path(model).read_text(encoding="utf-8"))
        if not m.get("zero_in_applied"):
            for o, tag in P.get("zero_in", ()):                                                  # 去掉某一路"输入 → 输出"（该输出那块状态的 B 列和 D 置 0）；降阶模型已预生效时跳过，防误清混合状态
                ko, ki = m["out_tags"].index(o), m["in_tags"].index(tag)
                rows = [i for i, c in enumerate(m["C"][ko]) if abs(c) > 0]
                for i in rows: m["B"][i][ki] = 0.0
                m["D"][ko][ki] = 0.0
        k8 = m["out_tags"].index(TS8)
        m["C"] = m["C"] + [m["C"][k8], m["C"][k8]]; m["D"] = m["D"] + [m["D"][k8], m["D"][k8]]
        m["out_tags"] = m["out_tags"] + [TS8_LO, TS8_MID]; m["y0"] = m["y0"] + [0.0, 0.0]; m["ys"] = m["ys"] + [1.0, 1.0]
        if P.get("cav_k"):                                                                       # 防抽空余量行：过冷度那一行 − k_v ×（泵刻度 − v60），k_v = cav_k / v60
            ks, kp = m["out_tags"].index(SC), m["in_tags"].index(PUMP); v60 = (60.0 / 55.0) ** 2 * 100.0; kv = P["cav_k"] / v60
            Dc = list(m["D"][ks]); Dc[kp] = Dc[kp] - kv * m["us"][kp]
            m["C"] = m["C"] + [m["C"][ks]]; m["D"] = m["D"] + [Dc]; m["out_tags"] = m["out_tags"] + [CAV]
            m["y0"] = m["y0"] + [m["y0"][ks] - kv * (m["u0"][kp] - v60)]; m["ys"] = m["ys"] + [m["ys"][ks]]
        if P.get("sc_floor") is not None:                                                         # 过冷度第二层：复制过冷度那一行（和 CAV 同一做法）
            ks = m["out_tags"].index(SC)
            m["C"] = m["C"] + [m["C"][ks]]; m["D"] = m["D"] + [m["D"][ks]]; m["out_tags"] = m["out_tags"] + [SC2]
            m["y0"] = m["y0"] + [m["y0"][ks]]; m["ys"] = m["ys"] + [m["ys"][ks]]
        sw = [float(dict(P.get("slack_w_out") or {}).get(t, P["slack_weight"])) for t in m["out_tags"]]   # 每个输出的越线代价（没写的 = slack_weight）
        m["input_curves"] = {PUMP: pump_curve().to_dict(), ETV1: {"kind": "table", "u": [0, 100], "v": [0, 100]}}   # 冷却水阀的真曲线在下面换成 HeatFlowCurve
        fd, tmp = tempfile.mkstemp(suffix="_ctrl_v3_aug.json"); tmp = Path(tmp)                  # 每个进程各自一份，避免并行时互相覆盖
        with open(fd, "w", encoding="utf-8") as fh: fh.write(json.dumps(m))
        yb = {**P["y_lim"], **({TS6: (-np.inf, P["tset"] + P["ts6_above"] - P["ts6_margin"])} if P.get("ts6_above") is not None else {}), **({DP: (P["dp_floor"], np.inf)} if P.get("dp_floor") else {}), **({CAV: (3.0, np.inf)} if P.get("cav_k") else {}), **({SC2: (float(P["sc_floor"]), np.inf)} if SC2 in m["out_tags"] else {})}   # 11/26：ts6_above=None → 不建 TS6 上限（V4 口径：TS6 不进目标也不做约束，交安全壳）
        yb.update(P.get("y_bounds") or {})                                                       # 11/16 V4：外部（config analysis.mpc_y_bounds）覆盖，例 {P4: (-inf, 174), SC: (5.5, inf)}；不写 = 原样
        kw = dict(Np=P["Np"], Nc=P["Nc"], Q={**P["Q"], **({SC2: 0.0} if SC2 in m["out_tags"] else {})}, R=P["R"], zone={DP: P["dp_band"], TS8: BAND_H, TS8_LO: BAND_H},
                  zone_q_in={**{k: 0.1 for k in (DP,)}, **P["zone_q_in"]}, y_bounds=yb,
                  slack_weight=np.array(sw), kf_q=P["kf_q"], kf_qd={**P["kf_qd"], TS8_LO: 1e-10, TS8_MID: 1e-10, CAV: 1e-10, SC2: 1e-10},
                  hold=P["hold"], hold_ref=P["hold_ref"], ddu=float(P.get("ddu", 0.0)),
                  input_curves={PUMP: pump_curve(), ETV1: (HeatFlowUACurve if m.get("mode", {}).get(TS6) == "hfua" else (HeatFlowSatCurve if P.get("cw_cap") is not None else HeatFlowCurve))(m["etv1_table_u"], m["etv1_table_f"])},
                  r_meas={**P["r_meas"], TS8_LO: 1e8, TS8_MID: 1e8, CAV: 1e8, SC2: 1e8}, model_meta=m, solve_time_limit=P["solve_time_limit"], dp_relax=P.get("dp_relax"), move_times=P.get("move_times"), osqp=P.get("osqp"), q_sched=P.get("q_sched", False), dp_bias=P.get("dp_bias"),
                  bounds_override=P.get("bounds_override"), solver=P.get("solver", "ssn"))   # 11/27：透传 bounds_override；V4优化：支持 solver="ssn"/"osqp"
        if P["obs"] == "load":                                                                   # ⑤：负载 w + 冷凝器 c + 部分输出偏差（拍板-16）
            shp = {o: v for o, v in json.loads(Path(P["load_shape"]).read_text(encoding="utf-8"))["shape"].items() if o not in P.get("shape_drop", ())}
            kw.update(load_shape=shp, q_w=P["q_w"], q_c=P["q_c"],
                      d_outs=P["d_outs"], q_out=P["q_out"], q_fc=P["q_fc"], q_heat=P["q_heat"])
        try: mpc = cls.from_plant_json(tmp, mvs=[PUMP, EEV2, ETV1], **kw)
        finally: tmp.unlink(missing_ok=True)
        mpc.P = P; mpc.tset = P["tset"]
        if P.get("tightening"): mpc.set_tightening(P["tightening"])                            # 11/15 约束收缩（默认 None，不开时逐拍与原版相同）
        if P.get("innov_gate"): mpc.set_innov_gate(P["innov_gate"])                             # 11/15 新息门控（默认 None）
        if P.get("move_dead"): mpc._dead = {t: float(v) for t, v in P["move_dead"].items() if t in mpc.in_tags}   # 11/15 动作死区
        if P.get("cut_pred"):                                                                   # 11/09：切预测表（见 V3_DEFAULTS cut_pred）后按新表重建一次
            for it in P["cut_pred"]:                                                             # (输出, 输入[, 乘数 = 0[, 只改预测前 n 秒]])：11/09 晚加乘数（缩到真台量级而不是切成 0）和只改前段
                o, tag = it[0], it[1]; fac = float(it[2]) if len(it) > 2 else 0.0; n = int(it[3]) if len(it) > 3 and it[3] else mpc.Np
                ko, ki = mpc.out_tags.index(o), mpc.in_tags.index(tag); mpc.Gd0[ko:n * mpc.l:mpc.l, ki::mpc.m] *= fac
            mpc._apply_gain(mpc._lin_gain(), setup=True)
        if P.get("slack_lin"):
            mpc.slack_lin = np.array([float(P["slack_lin"].get(t, 0.0)) * mpc.ys[k] for k, t in enumerate(mpc.out_tags)])
        if P.get("cw_cap") is not None:
            from analysis.derived import DerivedSet
            mpc._dset = DerivedSet.load()
        return mpc

    # ---------- 观测器 ----------
    def _build_load(self, lm):
        """⑤（obs="load"）扰动块 z = [w, 各一阶滤波…, c]（拍板-16，扰动个数 = 测量个数）：
             w  负载状态（P3 − P4 kPa 当量，随机游走、不泄漏）：P3 − P4 直接 = w（它的长期偏差也归 w），其余输出 = w 经"快 + 慢两个一阶"
                （形状 sim/v3_load_shape_1106.json，只用跳变时刻 + CDU 传感器定）；
             c  冷凝器 / 冷却水偏差（T9 当量，随机游走、很慢）：加在模型的 T9 输入上，经模型自己的动态影响各输出——TS6 没有单独的偏差，靠它；
           加上 TS8、P7、过冷度、P4 各一个慢的输出偏差 d（d_outs），合计 6 个 = 6 个测量。
           obs="const"（④）：没有 z，每个输出一个常值扰动。"""
        if not self._shape:
            super()._build_load(None); self.ic = None; self.ifc = None; self.qz = []; return
        l, tags = self.l, self.out_tags; k8 = tags.index(TS8)
        rows = lambda o: ([k8, tags.index(TS8_LO), tags.index(TS8_MID)] if o == TS8 else                  # noqa: E731  复制行跟 TS8 一样
                          [tags.index(o)] + [tags.index(t) for t in (CAV, SC2) if o == SC and t in tags])         # 防抽空余量跟过冷度一样
        terms = [(o, float(g), float(tau)) for o, sh in self._shape.items() if o in tags for g, tau in sh.get("terms", [])]
        use_c = self._q_c > 0                                                                    # q_c = 0：不要 c（11/06 回放：c 和 TS6 偏差稳态分不开，温度误差被推给 w，w 平时漂几十 kW）
        nfc = len(self._qfc["tau"]) if self._qfc else 0                                          # 热量跟上的滤波 w → 惯性 → 惯性（只在预测里接到冷却水阀热量列，观测器里不接）
        nz = 1 + len(terms) + nfc + int(use_c)
        AL, CL = np.zeros((nz, nz)), np.zeros((l, nz)); AL[0, 0] = 1.0
        for o, sh in self._shape.items():
            if o in tags and sh.get("direct"):
                for k in rows(o): CL[k, 0] = float(sh["direct"]) / self.ys[k]
        for j, (o, g, tau) in enumerate(terms, start=1):
            a = np.exp(-self.Ts / tau); AL[j, j], AL[j, 0] = a, 1 - a
            for k in rows(o): CL[k, j] = g / self.ys[k]
        src = 0; self.ifc = None
        for j, tau in enumerate(self._qfc["tau"] if nfc else [], start=1 + len(terms)):
            a = np.exp(-self.Ts / float(tau)); AL[j, j], AL[j, src] = a, 1 - a; src = j; self.ifc = j
        self.ic = (nz - 1) if use_c else None
        if use_c: AL[self.ic, self.ic] = 1.0
        self.nz, self.AL, self.CL, self.AL_pred, self.q_load = nz, AL, CL, AL.copy(), self._q_w
        self.qz = [self._q_w] + [1e-10] * (len(terms) + nfc) + ([self._q_c] if use_c else [])

    def _build_aux(self, am):
        super()._build_aux(None)

    def _build_observer(self, q, r, qd):
        """增广 [x; d; z]。TS8 的两个复制行没有自己的测量，预测时共用 TS8 的 d（E 矩阵）；观测器只用真实测量的那几行。
        const：每个真实输出一个 d；load：只有 d_outs 有 d，其余（P3 − P4、TS6、复制行）的 d 设成立刻衰减（用不着），c 经 T9 输入进模型状态"""
        n, l, nz = self.n, self.l, self.nz
        tags = self.out_tags; k8 = tags.index(TS8)
        self.E = np.eye(l)
        for t in (TS8_LO, TS8_MID): self.E[tags.index(t)] = 0.0; self.E[tags.index(t), k8] = 1.0
        for kc in [tags.index(t) for t in (CAV, SC2) if t in tags]: self.E[kc] = 0.0; self.E[kc, tags.index(SC)] = 1.0       # 防抽空余量用过冷度的偏差
        self.mi = np.array([k for k, t in enumerate(tags) if t not in (TS8_LO, TS8_MID, CAV, SC2)])
        self.na = 0; N = n + l + nz
        Aa = np.eye(N); Aa[:n, :n] = self.A
        if nz: Aa[n + l:, n + l:] = self.AL
        live = set(self._d_outs) if self._shape else {t for t in tags if t not in (TS8_LO, TS8_MID, CAV, SC2)}
        qd = np.array(np.broadcast_to(qd, (l,)), float)
        for k, t in enumerate(tags):
            if t not in live: Aa[n + k, n + k] = 0.0; qd[k] = 1e-10                              # 用不着的 d：立刻衰减
            elif self._shape: qd[k] = self._q_out.get(t, 1e-4)
        if self.ic is not None: Aa[:n, n + l + self.ic] = self.B[:, self.in_tags.index(T9)]       # c 加在 T9 输入上
        Ap = None
        if self._dpb and self._shape:                                                            # 11/08 压差自己的快偏差 h（水力阻力变了：关支路阀 / 托盘脱离）：压差涨、P4 / P7 没跟着动 → 归 h 不归负载；
            k = tags.index(DP); qd[k] = float(self._dpb["q"]) / self.ys[k] ** 2                   #   观测器里 h 按 tau 秒慢慢衰减（和负载 w 稳态分不开，不衰减就解不出），预测里 h 保持
            Ap = Aa.copy(); Ap[n + k, n + k] = 1.0; Aa[n + k, n + k] = np.exp(-self.Ts / float(self._dpb["tau"]))
        Ca = np.hstack([self.C, self.E, self.CL]); Cm = Ca[self.mi]
        Qa = np.diag([q] * n + list(qd) + list(self.qz))
        Ra = np.diag([float(self._r.get(tags[k], r)) for k in self.mi])
        if self._qh:                                                                             # 第 7 个测量：冷却水带走热量（60 s 平均）− 启动时的值 = 每 kPa 热量 × wq（w 的两级惯性，和预测里"热量跟上"同一个）
            row = np.zeros((1, N)); row[0, n + l + self.ifc] = float(self._qfc["gain"])
            Cm = np.vstack([Cm, row]); Ra = np.diag(list(np.diag(Ra)) + [float(self._qh["r"])])
        Pm = solve_discrete_are(Aa.T, Cm.T, Qa, Ra)
        self.L = Pm @ Cm.T @ np.linalg.inv(Cm @ Pm @ Cm.T + Ra)
        S = Cm @ Pm @ Cm.T + Ra                                                            # 新息协方差（门控标度用）
        self.S_innov = S
        self.innov_sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
        self.Aa, self.Ca, self.Cm = Aa, Ca, Cm
        self.Ap = Aa if Ap is None else Ap
        self.Ba = np.vstack([self.B, np.zeros((l + nz, self.B.shape[1]))]); self.Dm = np.vstack([self.D[self.mi], np.zeros((int(bool(self._qh)), self.m))])
        self.Da = np.zeros((0, self.m))

    @property
    def load_est(self) -> float:
        """负载变化估计 w（P3 − P4 kPa 当量，从 reset 起算）；const 观测器 = nan"""
        return float(self.xa[self.n + self.l]) if self.nz else float("nan")

    @property
    def cond_est(self) -> float:
        """冷凝器 / 冷却水偏差 c（T9 ℃ 当量：正 = 冷却效果比模型差，像 T9 高了这么多）"""
        return float(self.xa[self.n + self.l + self.ic] * self.us[self.in_tags.index(T9)]) if self.ic is not None else float("nan")

    def _meas(self, y_meas: dict) -> np.ndarray:
        y = (np.array([y_meas[self.out_tags[k]] for k in self.mi]) - self.y0[self.mi]) / self.ys[self.mi]
        return np.append(y, self._q_raw - self._q_ref) if self._qh else y

    def _correct(self, y_meas: dict):
        self.xa = self.Aa @ self.xa + self.Ba @ self.u_prev
        innov = self._meas(y_meas) - self.Cm @ self.xa - self.Dm @ self.u_prev
        self.last_innov_raw = innov.copy()
        innov = self._gate_innov(innov)                                    # 11/15 新息门控（默认关）
        self.xa = self.xa + self.L @ innov
        self.last_innov = innov; self.last_innov_aux = np.zeros(0)
        if self._stepping and self.ifc is not None and (getattr(self, "P", None) or {}).get("q_lead"):   # 11/09 晚「降载热量滞后」：实测热量（60 s 平均）+ 观测器负载状态"现在 − 慢 τ 秒"的差 × 每 kPa 热量
            mx = float(self.P["q_lead"].get("mix", 0.0))                                                       # 11/10 晚：提前量的来源 = (1 − mix) × 负载经两级 30 s 跟上（原样）+ mix × 负载状态 w 本身（快，降载 2–3 s 就动）
            wq = (1.0 - mx) * float(self.xa[self.n + self.l + self.ifc]) + mx * float(self.xa[self.n + self.l]); tau = float(self.P["q_lead"].get("tau", 60.0))
            self._wq_lead = wq   #   （同一信号两个快慢之差，平时慢漂抵消；只改冷却水阀刻度用的热量，不加判断）
            self._wq_slow = wq if getattr(self, "_wq_slow", None) is None else self._wq_slow + (wq - self._wq_slow) * min(1.0, self.Ts / tau)
            e = self._etv_open(); c = self.curves[ETV1]
            c.q = max(self._q_raw + float(self._qfc["gain"]) * (wq - self._wq_slow), 0.5)
            self.set_eng_bounds(ETV1, self.u_eng_lo[self.kx], self.u_eng_hi[self.kx]); self._etv_keep(e)
        if self._stepping and self._qs and self.ifc is not None and not self._in_ssn: self._apply_gain(self._lin_gain())   # 按校正后的负载估计重算"未来热量"下的阀门效果（求解前；SSN 路径直接在 _step_ssn 里按有效行一次算完）
        return innov

    def _build_prediction(self):
        super()._build_prediction()
        l, N = self.l, self.Aa.shape[0]; self.F = np.zeros((self.Np * l, N)); Ap = getattr(self, "Ap", self.Aa); Ak = Ap.copy()
        for k in range(self.Np): self.F[k * l:(k + 1) * l] = self.Ca @ Ak; Ak = Ak @ Ap    # 整个增广状态往后走：d 保持、w 不泄、滤波跟上、c 经 T9 进模型；复制行用 TS8 的 d（E）
        self.F0, self.F1 = self.F.copy(), None
        if self._mt:                                                                             # 动作点拉开：第 j 个动作在第 τ_j 秒；y_k 对它的响应 = 阶跃响应 S[k + 1 − τ_j] = Gu[k − τ_j]
            assert len(self._mt) == self.Nc and self._mt[0] == 0
            Gd = np.zeros_like(self.Gd); m_ = self.m
            for j, tj in enumerate(self._mt):
                for k in range(tj, self.Np): Gd[k * l:(k + 1) * l, j * m_:(j + 1) * m_] = self.Gu[(k - tj) * l:(k - tj + 1) * l]
            self.Gd = Gd
        if self._relax or self._mt:
            H = self.H.toarray(); nu = self.Nc * self.m
            H[:nu, :nu] = self.Gd.T @ self.Qbar @ self.Gd + np.kron(np.eye(self.Nc), self.R) + self.Th.T @ self.Whbar @ self.Th + 1e-9 * np.eye(nu)
            self.H = sp.csc_matrix(H)
        if self._relax:                                                                          # 压差在预测前段放轻：Qbar（带内）和出带惩罚块都按步乘系数
            k_dp = self.out_tags.index(DP); r, t1, t2 = float(self._relax["r"]), float(self._relax["t1"]), float(self._relax["t2"])
            fac = np.array([r if k < t1 else (r + (1 - r) * min(1.0, (k - t1) / max(t2 - t1, 1.0))) for k in range(self.Np)])
            idx = np.arange(self.Np) * l + k_dp
            Qb = self.Qbar.copy(); Qb[idx, idx] *= fac; self.Qbar = Qb
            self._q_diag = np.diag(self.Qbar).copy(); self._q_nz = np.nonzero(self._q_diag > 0)[0]
            H = self.H.toarray(); nu = self.Nc * self.m
            H[:nu, :nu] = self.Gd.T @ self.Qbar @ self.Gd + np.kron(np.eye(self.Nc), self.R) + self.Th.T @ self.Whbar @ self.Th + 1e-9 * np.eye(nu)
            if self.has_zone:
                z0 = nu + self.Np * l; H[z0 + idx, z0 + idx] *= fac
            self.H = sp.csc_matrix(H)
        if self.ifc is not None:
            # 热量跟上（只在预测里）：未来热量列多出 κ·(wq(k) − wq(0))，wq = w 的两级惯性；κ = 每 kPa 热量 / (冷却水流量 · 热量列刻度)，随开度变 → F = F0 + κ·F1
            n = self.n; n_iq = n + self.l + self.ifc; kxm = self.in_tags.index(ETV1)
            Cp = np.zeros((N, N)); Cp[:n, n_iq] = self.B[:, kxm]
            Ap = getattr(self, "Ap", self.Aa); Dk = Cp.copy(); Ak = Ap.copy(); F1 = np.zeros_like(self.F)
            gk = self.Gu[:, kxm].reshape(self.Np, l) - self.D[:, kxm][None, :]
            for k in range(self.Np):
                F1[k * l:(k + 1) * l] = self.Ca @ Dk; F1[k * l:(k + 1) * l, n_iq] -= gk[k]
                Dk = Dk @ Ap + Ak @ Cp; Ak = Ak @ Ap
            self.F1 = F1

    def _kappa(self) -> float:
        if self.F1 is None: return 0.0
        f = float(self._flow(self.to_eng(self.u_prev)[self.kx])); return float(self._qfc["gain"]) / (f * self.us[self.kx])

    def predict(self, u_future: np.ndarray, exact: bool = True) -> np.ndarray:
        """从当前估计出发，给未来输入（归一化，K×m）→ y_{k+1}..y_{k+K}（工程单位，K×l），扰动按自身动态往后走；含“热量跟上”。
        exact=True（回放评分用）：多出来的热量按每一步自己的冷却水流量换算（热量 ÷ 流量）；False = 控制器里的线性化（按当前流量）"""
        xa = self.xa.copy(); out = []; K = len(u_future); kap = self._kappa()
        iq = (self.n + self.l + self.ifc) if kap else None; wq0 = xa[iq] if kap else 0.0
        q = self.curves[ETV1].q; kx = self.kx
        for j in range(K):
            u = u_future[j].copy()
            if kap:
                f = kap if not exact else float(self._qfc["gain"]) / (q / (u[kx] * self.us[kx] + self.u0[kx]) * self.us[kx])
                u[kx] += f * (xa[iq] - wq0)
            xa = self.Aa @ xa + self.Ba @ u; out.append(self.Ca @ xa + self.D @ u_future[min(j + 1, K - 1)])
        return np.array(out) * self.ys + self.y0

    def _predict_old(self, u_future: np.ndarray) -> np.ndarray:
        """同上，不含"热量跟上"（对照用）"""
        xa = self.xa.copy(); out = []; K = len(u_future)
        for j in range(K):
            xa = self.Aa @ xa + self.Ba @ u_future[j]; out.append(self.Ca @ xa + self.D @ u_future[min(j + 1, K - 1)])
        return np.array(out) * self.ys + self.y0


    # ---------- 冷却水阀两列 ----------
    def _flow(self, opening) -> np.ndarray:
        return np.maximum(np.interp(opening, self.tu, self.tf), HeatFlowCurve.F_MIN)

    def to_model(self, u_eng) -> np.ndarray:
        ue = np.array(u_eng, float, copy=True)
        if hasattr(self, "kf"): ue[..., self.kf] = self._flow(ue[..., self.kx])                 # 流量列永远由冷却水阀开度算
        return super().to_model(ue)

    def _full(self, u: dict | None) -> dict | None:
        return None if u is None else {**u, ETVF: float(self._flow(u[ETV1]))}

    def reset(self, u_now=None, y_now=None):
        super().reset(self._full(u_now), None if y_now is None else self.meas(y_now))
        if y_now is not None:                                                                    # 工作点常数 = 测量 − 模型稳态（并进 y0），扰动全从 0 起
            n, l = self.n, self.l; dv = self.xa[n:n + l].copy(); self.xa[n:] = 0.0
            self.y0 = self.y0 + self.E @ dv * self.ys
            yb = self._yb_eng
            self.y_lo = np.array([(yb.get(t, (-np.inf, np.inf))[0] - self.y0[k]) / self.ys[k] for k, t in enumerate(self.out_tags)])
            self.y_hi = np.array([(yb.get(t, (-np.inf, np.inf))[1] - self.y0[k]) / self.ys[k] for k, t in enumerate(self.out_tags)])
            # 上面按「当前工作点」重建了 y_lo/y_hi，set_tightening 压下去的 δ 会被抹掉；
            # 只有 TS6 能靠下面的 set_tset 重新补回（_tset_apply 自己减 δ），P7 / 过冷会静默失效。
            # 所以重建后要把「未收缩原值」刷新到当前工作点、再把 δ 重新压一遍（11/15 查出）。
            self._y_lo0, self._y_hi0 = self.y_lo.copy(), self.y_hi.copy()
            if getattr(self, "_tight", None): self.set_tightening(self._tight)
            if hasattr(self, "P"): self.set_tset(self.tset)
            if hasattr(self, "P") and self.P.get("tset_start") and TS8 in y_now:                 # 11/11 起步平滑：轨迹起点 = 当前 TS8 + offset，已走拍数清零
                self._ts8_0 = float(y_now[TS8]) + float(self.P["tset_start"].get("offset", 1.5)); self._ts8_k = 0
            self._q_ref = self._q_raw                                                            # 热量测量从启动时的值起算（先 set_heat 再 reset）
        self._ssn_dirty = True
        self._ssn_x_warm = None

    def sync_u(self, u_actual):
        super().sync_u(self._full(u_actual))

    def meas(self, y: dict) -> dict:
        """测量字典补上 TS8 的两个复制行"""
        return {**y, TS8_LO: y[TS8], TS8_MID: y[TS8], CAV: y.get(SC, 0.0), SC2: y.get(SC, 0.0)}                          # 防抽空余量的"测量"用不上（观测器不吃它、启动时由过冷度的偏差带过去）

    # ---------- 设定 ----------
    def set_tset(self, tset: float):
        """Tset 可变：TS6 内部上限 = Tset + 2.5 − 0.5。
        11/08 tset_rate（K/s，默认 None = 立即生效）：运行中往下改时，生效值每拍最多降 tset_rate（TS6 线、TS8 范围一起慢慢降，液温跟得上就不超线）；往上改立即生效"""
        self.tset_target = float(tset); r = self.P.get("tset_rate") if hasattr(self, "P") else None
        cur = getattr(self, "tset", None); ramp = r and cur is not None and getattr(self, "_started", False) and self.tset_target < cur
        self._tset_apply(cur if ramp else self.tset_target)                                       # 慢降时先不动，每拍由 _tset_ramp 往下走

    def _tset_apply(self, v: float):
        self.tset = float(v)
        if self.P.get("ts6_above") is None: return                  # 11/26：TS6 不做约束时这里不能算（None 不能参与加法）
        k = self.out_tags.index(TS6)
        d = self._tight.get(TS6, (0.0, 0.0))[1]                    # 约束收缩：TS6 上界每次换 Tset 都重算，δ 必须补回
        self.y_hi[k] = (self.tset + self.P["ts6_above"] - self.P["ts6_margin"] - d - self.y0[k]) / self.ys[k]
        self._ssn_dirty = True

    def _tight_after(self):
        """set_tightening 之后：TS6 的上界不是静态值，得按当前 Tset 重算一遍才带上 δ"""
        self._ssn_dirty = True
        if hasattr(self, "P") and hasattr(self, "tset"): self._tset_apply(self.tset)

    def _tset_ramp(self):
        """每拍：生效值往目标值走，往下最多 tset_rate × Ts"""
        r = self.P.get("tset_rate"); tg = getattr(self, "tset_target", self.tset)
        if r and self.tset > tg: self._tset_apply(max(tg, self.tset - float(r) * self.Ts))

    def sp(self) -> dict:
        """本拍设定值：C0 206；TS8 上沿行 = 带上沿往下 H（区间 [上沿 − 2H, 上沿]）、下沿行 = 带下沿往上 H、中心行 = Tset"""
        hb = self.P["ts8_band"]; ts = self.ts8_tset()
        return {DP: self.P["dp_sp"], TS8: ts + hb - BAND_H, TS8_LO: ts - hb + BAND_H, TS8_MID: ts}

    def ts8_tset(self) -> float:
        """TS8 范围三行用的生效设定：tset_start 关 = Tset；开 = min(Tset, 起点 + rate × 已走秒数)（11/11 起步平滑）"""
        if getattr(self, "_ts8_0", None) is None: return self.tset
        return min(self.tset, self._ts8_0 + float(self.P["tset_start"].get("rate", 0.02)) * self.Ts * self._ts8_k)

    def set_cap(self, p7_kpa: float, t9: float):
        """冷却水温升上限：a = 1.161 × (冷凝温度(P7) + cw_cap − T9)，下限 1.161 × 1 K（防止冷凝温度低于 T9 时上限变负）"""
        c = self.curves[ETV1]
        if not isinstance(c, HeatFlowSatCurve) or not np.isfinite(p7_kpa) or not np.isfinite(t9): return
        from health import refrig
        ts = float(refrig.tsat(float(p7_kpa), self._dset.fluid, self._dset.gauge))
        span = ts + float(self.P["cw_cap"]) - float(t9)          # 11/18 21:40：先算原值再夹
        # 自检（只在状态翻转时打一行）：span ≤1 K 时 a 被夹到 1.161 → 曲线进饱和、slope≈0
        # → ETV1 在 QP 里几乎失去权限，现场表现是"阀怎么都不动"，日志里完全看不出来。
        # 最容易踩的是工质/压力口径填错（例如把绝对压力当表压、或用默认 R22 查 R1233zd 的压力）。
        bad = span <= 1.05
        if bad and not getattr(self, "_cap_clip", False):
            print(f"[set_cap] ⚠️ 温升上限被夹到 1 K：P7={float(p7_kpa):.1f} kPa → tsat={ts:.2f} ℃，"
                  f"T9={float(t9):.1f} ℃，span={span:.2f} K（工质 {self._dset.fluid or '未设'}，"
                  f"{'表压' if self._dset.gauge else '绝压'}）→ a=1.161，ETV1 增益≈0，先查工质/压力口径")
        elif not bad and getattr(self, "_cap_clip", False):
            print(f"[set_cap] 已恢复：span={span:.2f} K（tsat={ts:.2f}，T9={float(t9):.1f}），a={1.161 * span:.2f}")
        self._cap_clip = bad
        e = self._etv_open()
        c.a = 1.161 * max(span, 1.0)
        self.set_eng_bounds(ETV1, self.u_eng_lo[self.kx], self.u_eng_hi[self.kx]); self._etv_keep(e)

    def set_heat(self, q_kw: float):
        self._q_raw = float(q_kw); e = self._etv_open()
        c = self.curves[ETV1]; c.q = max(float(q_kw), 0.5)
        self.set_eng_bounds(ETV1, self.u_eng_lo[self.kx], self.u_eng_hi[self.kx]); self._etv_keep(e)

    # 11/08：换刻度（热量 / 温升上限）时冷却水阀开度不能跟着变——先记开度，换完按新刻度算回 u_prev
    #（原来换完不重算，控制器以为阀在另一个开度，离线脚本里冷却水阀一拍想动到 15 %/s）
    def _etv_open(self):
        return float(self.to_eng(self.u_prev)[self.kx]) if getattr(self, "u_prev", None) is not None and hasattr(self, "kx") else None

    def _etv_keep(self, e):
        if e is None: return
        ue = self.to_eng(self.u_prev); ue[self.kx] = e; self.u_prev = self.to_model(ue)

    # ---------- 预测：流量列按当前开度折进热量列（每拍改数值，结构不变）----------
    def _lin_setup(self):
        Nc, m = self.Nc, self.m
        self.Gd0 = self.Gd.copy()
        self._H_const = np.kron(np.eye(Nc), self.R) + self.Th.T @ self.Whbar @ self.Th + 1e-9 * np.eye(Nc * m)
        if self.ddu > 0 and getattr(self, "_Dm", None) is not None:
            self._H_const = self._H_const + 2.0 * self.ddu * (self._Dm.T @ self._Dm)
        g = self._lin_gain(); self._apply_gain(g, setup=True)

    def _lin_gain(self) -> float:
        """d(流量列, 归一化) / d(热量列, 归一化)，在当前开度、当前热量处"""
        ue = self.to_eng(self.u_prev); f = float(self._flow(ue[self.kx])); q = self.curves[ETV1].q
        return float(-(f ** 2) / q * self.us[self.kx] / self.us[self.kf])

    def _apply_gain(self, g: float, setup: bool = False):
        Nc, m = self.Nc, self.m
        Gd = self.Gd0.copy()
        sc = self._heat_scale() if (self._qs and not setup) else None
        if sc is not None: Gd[:, self.kx::m][:, :Nc] = self._Tx @ sc                     # 热量列：第 i 秒的效果 × 那一秒预测热量 / 现在热量
        for j in range(Nc): Gd[:, j * m + self.kx] += g * self.Gd0[:, j * m + self.kf]
        self.Gd = Gd
        if len(self._q_nz):
            Gq = Gd[self._q_nz]
            Hu = (Gq.T * self._q_diag[self._q_nz]) @ Gq + self._H_const
        else:
            Hu = self._H_const.copy()
        if not setup:                                                             # 只改会变的那些数：H 的 ΔU 块、约束里的 Gd 块
            self.H.data[self._h_sel] = Hu[self._h_r, self._h_c]
            self.Acon.data[self._a_sel] = Gd[self._a_r, self._a_c]
            if self.prob is not None: self.prob.update(Px=self.H.data, Ax=self.Acon.data)
            return
        self._ssn_dirty = True
        H = self.H.toarray(); H[:Nc * m, :Nc * m] = Hu
        A = self.Acon.toarray(); nr = Nc * m; Npl = self.Np * self.l; nu = Nc * m
        r0 = 2 * nr                                                               # Gd 出现的行块：Y−eps≤、Y+eps≥（以及区间两块）
        blocks = [r0, r0 + Npl] + ([r0 + 3 * Npl, r0 + 4 * Npl] if self.has_zone else [])
        for b in blocks: A[b:b + Npl, :nu] = Gd
        if setup:                                                                 # 固定稀疏结构：流量列折进来的位置也先占上，之后只改数值
            idx = np.arange(len(H))
            hm = np.triu(np.abs(H) > 0); hm[:nu, :nu] |= idx[:nu, None] <= idx[None, :nu]     # ΔU 块上三角全占
            gm = np.abs(self.Gd0) > 0
            for j in range(Nc): gm[:, j * m + self.kx] |= np.abs(self.Gd0[:, j * m + self.kf]) > 0
            am = np.abs(A) > 0
            for b in blocks: am[b:b + Npl, :nu] |= gm
            self._Hpat, self._Apat = self._pattern(hm), self._pattern(am)
        self.H = self._csc(np.triu(H), self._Hpat); self.Acon = self._csc(A, self._Apat)
        hr, hc = self._Hpat[0], self._Hpat[1]; self._h_sel = np.nonzero((hr < nu) & (hc < nu))[0]; self._h_r, self._h_c = hr[self._h_sel], hc[self._h_sel]
        ar, ac = self._Apat[0], self._Apat[1]; inb = np.zeros(len(ar), bool); gr = np.zeros(len(ar), int)
        for b in blocks:
            s_ = (ar >= b) & (ar < b + Npl) & (ac < nu); inb |= s_; gr[s_] = ar[s_] - b
        self._a_sel = np.nonzero(inb)[0]; self._a_r, self._a_c = gr[self._a_sel], ac[self._a_sel]

    def _du_at(self, u_eng) -> np.ndarray:
        """冷却水阀限速按真实曲线换算（11/08）：基础 MPC 用当前开度处的切线 × 限速，冷却水阀刻度在小开度 / 温升上限处很平，
        切线换算后刻度上一小步实际开度能跨 30 %（闭环程序 2.3 安全壳限速事件 67 次、想动最多 34.5 %/s）。
        改为两个方向各算"真走一个限速步，刻度变多少"（割线），取小的；已顶在边界上的方向不算"""
        du = super()._du_at(u_eng); k = self.in_tags.index(ETV1); r = float(self.rate_eng[k]) * self.Ts
        if not np.isfinite(r) or r <= 0: return du
        c = self.curves[ETV1]; u = float(u_eng[k]); lo, hi = float(self.u_eng_lo[k]), float(self.u_eng_hi[k])
        x0 = float(c.fwd(u)); sec = [abs(float(c.fwd(v)) - x0) for v in (u - r, u + r) if lo - 1e-6 <= v <= hi + 1e-6]
        if sec: du[k] = min(sec) / self.us[k]
        return du

    def _heat_scale(self):
        """返回 Np × Nc 的"增量"矩阵 V：第 j 个动作（第 τ_j 秒起）在第 i 秒的热量列有效幅度 = s_i = max(q + gain·(wq_i − wq_0), q_min) / q，
        写成阶跃增量（s_τ, s_τ+1 − s_τ, …），乘上阶跃响应 Toeplitz 矩阵 _Tx 就是这个动作对未来输出的影响"""
        if self.ifc is None: return None
        Np, Nc = self.Np, self.Nc
        if getattr(self, "_Tx", None) is None:
            l, kx = self.l, self.kx; gx = self.Gu[:, kx].reshape(Np, l); Tx = np.zeros((Np * l, Np))
            for i in range(Np): Tx[i * l:, i] = gx[:Np - i].reshape(-1)
            self._Tx = Tx
            AL = self.AL_pred; e = np.zeros(self.nz); e[self.ifc] = 1.0; rows = []
            for i in range(Np): rows.append(e.copy()); e = e @ AL
            self._wq_rows = np.array(rows)                                                        # wq_i = 这一行 · z0
            self._tau = np.array(self._mt if self._mt else range(Nc))
        z0 = self.xa[self.n + self.l:self.n + self.l + self.nz]; wq = self._wq_rows @ z0
        q0 = float(self.curves[ETV1].q); qmin = 0.5
        s = np.maximum(q0 + float(self._qfc["gain"]) * (wq - wq[0]), qmin) / q0
        V = np.zeros((Np, Nc)); ds = np.diff(np.r_[0.0, s])
        for j, tj in enumerate(self._tau): V[tj, j] = s[tj]; V[tj + 1:, j] = ds[tj + 1:]
        return V

    @staticmethod
    def _pattern(mask: np.ndarray):
        """列优先的非零位置（CSC 的固定顺序）"""
        cols, rows = np.nonzero(mask.T)
        indptr = np.r_[0, np.cumsum(np.bincount(cols, minlength=mask.shape[1]))]
        return rows, cols, indptr, mask.shape

    @staticmethod
    def _csc(M: np.ndarray, pat) -> sp.csc_matrix:
        rows, cols, indptr, shape = pat
        return sp.csc_matrix((M[rows, cols].astype(float), rows.astype(np.int64), indptr.astype(np.int64)), shape=shape)

    # ---------- 精确 30 变量半光滑牛顿求解器（SSN，与原 OSQP 数学 100% 等价） ----------
    def _ssn_eligible(self) -> bool:
        return (self._solver == "ssn" and self.ddu == 0.0 and getattr(self, "slack_lin", None) is None
                and not self.quant and not self.ref_traj and self._relax is None)

    def _ssn_refresh(self):
        """预切片活跃执行器（3 只手 × Nc = 30 变量）与活跃输出行（仅保留有目标权重或有界/区间的输出）。"""
        mv_idx = [k for k in range(self.m) if self.rate_eng[k] > 0]
        if not mv_idx: mv_idx = [self.in_tags.index(t) for t in (PUMP, EEV2, ETV1) if t in self.in_tags]
        nmv = len(mv_idx); nu = self.Nc * nmv
        col_sel = np.array([j * self.m + k for j in range(self.Nc) for k in mv_idx], dtype=int)
        kf_cols = np.array([j * self.m + self.kf for j in range(self.Nc)], dtype=int)

        q_diag_1 = np.diag(self.Q)
        sw = np.broadcast_to(np.asarray(self.slack_w, float), (self.l,))
        act_outs = [k for k in range(self.l)
                    if (q_diag_1[k] > 0)
                    or ((np.isfinite(self.y_lo[k]) or np.isfinite(self.y_hi[k])) and sw[k] > 0)
                    or (self.has_zone and self.Qz[k, k] > 0 and np.isfinite(self.zone_hw[k]))]
        n_ao = len(act_outs)
        row_sel = np.array([t * self.l + k for t in range(self.Np) for k in act_outs], dtype=int)

        self._ssn_mv_idx = mv_idx; self._ssn_nmv = nmv; self._ssn_nu = nu
        self._ssn_col_sel = col_sel; self._ssn_etv_col = mv_idx.index(self.kx) if self.kx in mv_idx else -1
        self._ssn_act_outs = act_outs; self._ssn_n_ao = n_ao; self._ssn_row_sel = row_sel
        self._ssn_q_diag_a = self._q_diag[row_sel]
        self._ssn_q_nz_a = np.nonzero(self._ssn_q_diag_a > 0)[0]

        self._ssn_Gd0_full30 = self.Gd0[:, col_sel].copy()
        self._ssn_Gd0_kf_full = self.Gd0[:, kf_cols].copy()
        self._ssn_Gd0_a = self.Gd0[np.ix_(row_sel, col_sel)].copy()
        self._ssn_Gd0_kf_a = self.Gd0[np.ix_(row_sel, kf_cols)].copy()

        # 只对 Gu[:, kx] 非零的输出建 Toeplitz 矩阵（V4 仅 TS6 / TS8 两路非零，省 4 倍乘法）
        gx_all = self.Gu[:, self.kx].reshape(self.Np, self.l)
        hx_outs = [k for k in range(self.l) if np.any(np.abs(gx_all[:, k]) > 1e-15)]
        self._ssn_hx_outs = hx_outs
        self._ssn_hx_rows = np.array([t * self.l + k for t in range(self.Np) for k in hx_outs], dtype=int)
        n_hx = len(hx_outs)
        Tx_hx = np.zeros((self.Np * n_hx, self.Np))
        if n_hx:
            gx_h = gx_all[:, hx_outs]
            for i in range(self.Np): Tx_hx[i * n_hx:, i] = gx_h[:self.Np - i].reshape(-1)
        self._ssn_Tx_hx = Tx_hx
        if self.ifc is not None and getattr(self, "_wq_rows", None) is None:
            AL = self.AL_pred; e = np.zeros(self.nz); e[self.ifc] = 1.0; rows = []
            for _ in range(self.Np): rows.append(e.copy()); e = e @ AL
            self._wq_rows = np.array(rows)
            self._tau = np.array(self._mt if self._mt else range(self.Nc))

        T30 = np.kron(np.tril(np.ones((self.Nc, self.Nc))), np.eye(nmv))
        R30 = np.kron(np.eye(self.Nc), self.R[np.ix_(mv_idx, mv_idx)])
        Wh30 = np.kron(np.eye(self.Nc), self.Wh[np.ix_(mv_idx, mv_idx)])
        self._ssn_T30 = T30; self._ssn_Wh30 = Wh30
        self._ssn_H_base = R30 + T30.T @ Wh30 @ T30 + 1e-9 * np.eye(nu)
        self._ssn_A30 = sp.csc_matrix(np.vstack([np.eye(nu), T30]))
        cols_p, rows_p = np.nonzero(np.triu(np.ones((nu, nu))).T)
        self._ssn_p_r = rows_p.astype(np.int64); self._ssn_p_c = cols_p.astype(np.int64)
        self._ssn_p_indptr = np.r_[0, np.cumsum(np.bincount(cols_p, minlength=nu))].astype(np.int64)
        self._ssn_osqp30 = None
        if getattr(self, "_ssn_x_warm", None) is None or len(self._ssn_x_warm) != nu:
            self._ssn_x_warm = np.zeros(nu)
        self._ssn_dirty = False

    def _solve_sub_osqp30(self, H: np.ndarray, g: np.ndarray, lo: np.ndarray, hi: np.ndarray):
        """解 30 变量、60 条简单输入约束的二次子问题（单次 ~0.04 ms）。"""
        sc = max(float(np.max(np.diag(H))), 1.0)
        Px = (H[self._ssn_p_r, self._ssn_p_c] / sc).astype(float)
        gs = (g / sc).astype(float)
        if self._ssn_osqp30 is None:
            P = sp.csc_matrix((Px, self._ssn_p_r, self._ssn_p_indptr), shape=(self._ssn_nu, self._ssn_nu))
            self._ssn_osqp30 = osqp.OSQP()
            self._ssn_osqp30.setup(P, gs, self._ssn_A30, lo, hi, verbose=False, warm_starting=True,
                                   polishing=False, eps_abs=1e-8, eps_rel=1e-8, max_iter=4000)
        else:
            self._ssn_osqp30.update(Px=Px, q=gs, l=lo, u=hi)
        return self._ssn_osqp30.solve()

    def _step_ssn(self, y_meas: dict, sp_: dict) -> dict | None:
        """精确消去全部松弛变量 ε / ε_z 后，用半光滑牛顿法解等价的 30 变量凸优化；返回 None 时回退原 OSQP。"""
        if self._ssn_dirty: self._ssn_refresh()
        t_sv0 = time.perf_counter()

        # ① 观测器更新（仅一次，不触发多余的全量 OSQP 矩阵重构；留备份以便极端回退时状态不重复更新）
        xa_bak = self.xa.copy(); wq_slow_bak = getattr(self, "_wq_slow", None); q_bak = float(self.curves[ETV1].q)
        u_prev_bak = self.u_prev.copy()
        self._stepping = True; self._in_ssn = True
        try: self._correct(y_meas)
        finally: self._stepping = False; self._in_ssn = False

        # ② 组装 30 列预测矩阵 G（按当前开度折算流量列 + 按预测热量缩放热量列）
        G_full = self._ssn_Gd0_full30.copy()
        etv_c = self._ssn_etv_col
        if etv_c >= 0:
            if self._qs and self.ifc is not None and len(self._ssn_hx_outs):
                z0 = self.xa[self.n + self.l:self.n + self.l + self.nz]
                wq = self._wq_rows @ z0
                q0 = float(self.curves[ETV1].q)
                s = np.maximum(q0 + float(self._qfc["gain"]) * (wq - wq[0]), 0.5) / q0
                V = np.zeros((self.Np, self.Nc)); ds = np.diff(np.r_[0.0, s])
                for j, tj in enumerate(self._tau): V[tj, j] = s[tj]; V[tj + 1:, j] = ds[tj + 1:]
                G_full[self._ssn_hx_rows, etv_c::self._ssn_nmv] = self._ssn_Tx_hx @ V
            g_lin = self._lin_gain()
            G_full[:, etv_c::self._ssn_nmv] += g_lin * self._ssn_Gd0_kf_full

        # ③ 自由响应（不分配 F = F0 + kappa*F1 临时大矩阵）
        kap = self._kappa()
        free_full = (self.F0 @ self.xa) + (kap * (self.F1 @ self.xa) if self.F1 is not None else 0.0) + self.Gu @ self.u_prev
        G = G_full[self._ssn_row_sel]
        free_a = free_full[self._ssn_row_sel]

        # ④ 目标参考与二次基项 H0, g0（只对非零 Q 的行算）
        act_outs = self._ssn_act_outs; n_ao = self._ssn_n_ao; mv_idx = self._ssn_mv_idx
        r_raw_a = np.array([((sp_[self.out_tags[k]] - self.y0[k]) / self.ys[k])
                            if (self.out_tags[k] in sp_ and sp_[self.out_tags[k]] is not None) else np.nan
                            for k in act_outs])
        yhat0_a = self.Ca[act_outs] @ self.xa + self.D[act_outs] @ self.u_prev
        r_a = np.where(np.isnan(r_raw_a), yhat0_a, r_raw_a)
        Rbar_a = np.tile(r_a, self.Np)

        q_nz = self._ssn_q_nz_a
        if len(q_nz):
            Gq = G[q_nz]; wq_v = self._ssn_q_diag_a[q_nz]
            err0 = free_a[q_nz] - Rbar_a[q_nz]
            H0 = (Gq.T * wq_v) @ Gq + self._ssn_H_base
            g0 = Gq.T @ (wq_v * err0)
            f_const = 0.5 * float(np.dot(wq_v * err0, err0))
        else:
            H0 = self._ssn_H_base.copy(); g0 = np.zeros(self._ssn_nu); f_const = 0.0
        if np.any(self._ssn_Wh30):
            du_h = np.tile(self.u_prev[mv_idx] - self.u_hold[mv_idx], self.Nc)
            g0 = g0 + self._ssn_T30.T @ (self._ssn_Wh30 @ du_h)
            f_const += 0.5 * float(du_h @ (self._ssn_Wh30 @ du_h))
        if np.any(self.u_cost[mv_idx]):
            g0 = g0 + self._ssn_T30.T @ np.tile(self.u_cost[mv_idx], self.Nc)

        # ⑤ 收集全部有效单边软不等式 s_i^T x > b_i（罚分 0.5 * w_i * (s_i^T x - b_i)^2）
        S_list, b_list, w_list = [], [], []
        sw = np.broadcast_to(np.asarray(self.slack_w, float), (self.l,))
        for ak, k in enumerate(act_outs):
            sl = slice(ak, self.Np * n_ao, n_ao); Gk = G[sl]; fk = free_a[sl]
            if np.isfinite(self.y_hi[k]) and sw[k] > 0:
                S_list.append(Gk); b_list.append(self.y_hi[k] - fk); w_list.append(np.full(self.Np, sw[k]))
            if np.isfinite(self.y_lo[k]) and sw[k] > 0:
                S_list.append(-Gk); b_list.append(fk - self.y_lo[k]); w_list.append(np.full(self.Np, sw[k]))
            if self.has_zone and self.Qz[k, k] > 0 and np.isfinite(self.zone_hw[k]) and not np.isnan(r_raw_a[ak]):
                hw = self.zone_hw[k]; rk = r_a[ak]
                S_list.append(Gk); b_list.append((rk + hw) - fk); w_list.append(np.full(self.Np, self.Qz[k, k]))
                S_list.append(-Gk); b_list.append(fk - (rk - hw)); w_list.append(np.full(self.Np, self.Qz[k, k]))
        has_soft = len(S_list) > 0
        if has_soft:
            S = np.vstack(S_list); b = np.concatenate(b_list); w = np.concatenate(w_list)

        # ⑥ 30 维输入上下界与速率约束
        if self.curves: self.du = self._du_at(self.to_eng(self.u_prev))
        du_mv = self.du[mv_idx]
        du_lo = -np.tile(du_mv, self.Nc); du_hi = np.tile(du_mv, self.Nc)
        ulo_eff = np.minimum(self.u_lo, self.u_prev); uhi_eff = np.maximum(self.u_hi, self.u_prev)
        u_lo = np.tile((ulo_eff - self.u_prev)[mv_idx], self.Nc)
        u_hi = np.tile((uhi_eff - self.u_prev)[mv_idx], self.Nc)
        INF = 1e20
        lo30 = np.clip(np.concatenate([du_lo, u_lo]), -INF, INF)
        hi30 = np.maximum(np.clip(np.concatenate([du_hi, u_hi]), -INF, INF), lo30)

        def eval_fg(x_v):
            Hx = H0 @ x_v
            f_v = 0.5 * float(np.dot(x_v, Hx)) + float(np.dot(g0, x_v))
            gr = Hx + g0
            if has_soft:
                res_s = S @ x_v - b; act_s = res_s > 0.0
                if np.any(act_s):
                    ra = res_s[act_s]; wa = w[act_s]; Sa = S[act_s]; wra = wa * ra
                    f_v += 0.5 * float(np.dot(wra, ra))
                    gr = gr + Sa.T @ wra
            else:
                act_s = np.zeros(0, bool)
            return f_v, gr, act_s

        # ⑦ 热启动 + 半光滑牛顿迭代（通常 1–4 步即精确收敛）
        x = np.clip(self._ssn_x_warm, du_lo, du_hi)
        ux = self._ssn_T30 @ x
        if np.any(ux < u_lo - 1e-8) or np.any(ux > u_hi + 1e-8):
            x = np.zeros(self._ssn_nu)
        f, grad, act = eval_fg(x)
        n_it = 0; last_sub = None; converged = False
        for it in range(25):
            n_it = it + 1
            if has_soft and np.any(act):
                Sa = S[act]; wa = w[act]; ba = b[act]
                H_act = H0 + (Sa.T * wa) @ Sa
                g_act = g0 - Sa.T @ (wa * ba)
            else:
                H_act = H0; g_act = g0
            r_sub = self._solve_sub_osqp30(H_act, g_act, lo30, hi30)
            last_sub = r_sub
            st_sub = str(getattr(getattr(r_sub, "info", None), "status", ""))
            if r_sub.x is None or not np.all(np.isfinite(r_sub.x)) or "infeasible" in st_sub or "unbounded" in st_sub:
                self.xa = xa_bak; self.u_prev = u_prev_bak; self.curves[ETV1].q = q_bak
                if wq_slow_bak is not None: self._wq_slow = wq_slow_bak
                return None                                      # 子问题异常 → 恢复状态后回退原 OSQP
            x_new = r_sub.x
            d = x_new - x
            dd = float(np.dot(grad, d))
            if dd >= -1e-11 and np.max(np.abs(d)) < 1e-8:
                x = x_new; f, grad, act = eval_fg(x); converged = True; break
            f_new, grad_new, act_new = eval_fg(x_new)
            if np.array_equal(act_new, act):
                x, f, grad, act = x_new, f_new, grad_new, act_new; converged = True; break
            if f_new <= f + 1e-4 * dd:
                x, f, grad, act = x_new, f_new, grad_new, act_new
                continue
            alpha = 0.5
            while alpha > 1e-8:
                xt = x + alpha * d; ft, gradt, actt = eval_fg(xt)
                if ft <= f + 1e-4 * alpha * dd:
                    x, f, grad, act = xt, ft, gradt, actt
                    break
                alpha *= 0.5
            else:
                break

        t_stime = time.perf_counter() - t_sv0
        self._ssn_x_warm = x.copy()
        status = "solved" if converged else "solved inaccurate"

        # ⑧ 写回状态、预测与完整诊断信息（与原 _qp_diag 字段 100% 对齐）
        du_full = np.zeros(self.m)
        for i_k, orig_k in enumerate(mv_idx): du_full[orig_k] = x[i_k]
        u = np.clip(self.u_prev + du_full, ulo_eff, uhi_eff)
        self._u_prevprev = self.u_prev.copy()
        self.u_prev = u
        self.last_ref = {}

        y_pred_n = (free_full + G_full @ x).reshape(self.Np, self.l)
        pred_y = y_pred_n * self.ys + self.y0
        eps_max = {}
        for k, t in enumerate(self.out_tags):
            e_hi = np.maximum(0.0, y_pred_n[:, k] - self.y_hi[k]) if np.isfinite(self.y_hi[k]) else 0.0
            e_lo = np.maximum(0.0, self.y_lo[k] - y_pred_n[:, k]) if np.isfinite(self.y_lo[k]) else 0.0
            eps_max[t] = float(np.max(np.maximum(e_hi, e_lo)))

        obj_val = float(f + f_const)
        prev_obj = getattr(self, "_obj_ok", np.nan)
        obj_ratio = float(obj_val / prev_obj) if (np.isfinite(obj_val) and np.isfinite(prev_obj) and prev_obj != 0) else np.nan
        if status == "solved" and np.isfinite(obj_val): self._obj_ok = obj_val
        prim_res = float(getattr(getattr(last_sub, "info", None), "prim_res", 0.0) or 0.0)
        dual_res = float(getattr(getattr(last_sub, "info", None), "dual_res", 0.0) or 0.0)
        kkt_err = float(getattr(getattr(last_sub, "info", None), "rel_kkt_error", 0.0) or 0.0)
        raw = self.to_eng(self.u_prev)
        u_at = {t: (1 if raw[k] <= self.u_eng_lo[k] + 1e-6 else (2 if raw[k] >= self.u_eng_hi[k] - 1e-6 else 0))
                for k, t in enumerate(self.in_tags)}

        self.last = dict(status=status, pred_y=pred_y, qp_iter=float(n_it), qp_prim=prim_res, qp_dual=dual_res,
                         qp_kkt=kkt_err, qp_obj=obj_val, qp_obj_ratio=obj_ratio, qp_stime=float(t_stime),
                         eps_max=eps_max, u_at=u_at)
        u_eng = np.clip(raw, self.u_eng_lo, self.u_eng_hi)
        return {t: float(u_eng[k]) for k, t in enumerate(self.in_tags)}

    def step(self, y_meas: dict, sp_: dict) -> dict:
        if P7 in y_meas and T9 in y_meas: self.set_cap(y_meas[P7], y_meas[T9])                    # 冷却水温升上限跟着冷凝温度、T9 走
        if hasattr(self, "P"):
            self._tset_ramp(); self._started = True; sp_ = {**sp_, **self.sp()}                  # 11/08 Tset 慢降：本拍生效值（TS8 设定行跟着换）
            if getattr(self, "_ts8_0", None) is not None: self._ts8_k += 1                          # 11/11 起步平滑：轨迹往前走一拍
        u = None
        if self._ssn_eligible():
            u = self._step_ssn(y_meas, sp_)
        if u is None:
            if not (self._qs and self.ifc is not None):                                           # q_sched 开时 _correct 里会立刻重算，跳过这里重复的一次
                self._apply_gain(self._lin_gain())
            if self.prob is not None and self.solve_time_limit > 0 and not self._tl_on:   # 第一拍建好求解器后再设时限（基础 MPC 在第一拍里才建）
                self.prob.update_settings(time_limit=self.solve_time_limit, **self._osqp); self._tl_on = True
            if self.F1 is not None: self.F = self.F0 + self._kappa() * self.F1                       # 热量跟上：按当前冷却水流量换算
            self._stepping = True
            try: u = super().step(y_meas, sp_)
            finally: self._stepping = False
        self.u_prev = self.to_model(self.to_eng(self.u_prev))                     # 流量列跟着新开度
        out = {t: v for t, v in u.items() if t != ETVF}
        if self._dead: out = self._deadband(out)                                  # 11/15 动作死区（默认关）
        return out

    def _deadband(self, u: dict) -> dict:
        """动作死区：|Δu| 小于阈值时保持上一拍**下发**的值（压阀的微动）。
        代价要说清：MPC 内部已按未死区的动作推进了 u_prev，死区只改"下发值"；下一拍 sync_u 会把它纠回来，
        但保护约束因此可能被推迟一拍。所以只在阀的微动确实是问题时才开，且阈值要远小于安全余量。"""
        u = dict(u)
        for t, d in self._dead.items():
            if t not in u or t not in self._u_last: continue
            if abs(float(u[t]) - float(self._u_last[t])) < float(d): u[t] = float(self._u_last[t])
        for t in self._dead:
            if t in u: self._u_last[t] = float(u[t])
        return u
