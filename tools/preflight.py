"""
tools/preflight.py —— 上台前自检（只读，不写任何点位）
=========================================
小白解释：开跑闭环 / 负载序列前一键看一遍台子状态，逐项打 ✅ / ❌ / ⚠️。9/29 卡过的几件事都在里面：
  网关 / SCADA / 上位机 .97 连不连得上、一键关机标志有没有复位、泵在不在转、电源柜在不在线、每路有没有真在出电流（没按 START 就是 0）、
  T9 最近 10 min 稳不稳（波动 < 0.3 K 才适合做 A/B 计分，见测试规程）、T8 / ΔP / ETV1 现在在哪、有没有别的闭环在跑。
  10/14 加（TP1 上台规程落地，docs/03_上台测试规程.md）：
    支路阀门 / 泵频：泵设定 ≥ 55 Hz、三路 Tray 流量 ≥ 9.5、EEV3/4/5 = 100 %（10/13 软起被支路阀关着、泵 45 Hz 拦了两次）；
    今天冷却水属哪一类（甲 稳在区间 / 乙 晃 / 丙 偏低 / 丁 偏高）→ 建议测什么（docs/03 第 3 节）。
  电源柜电流只用来确认"台子真在加热"，是台架操作检查，不进控制器、不做建模（黄金法则 1）。
  11/17 加（起机门槛，reports/day_1117/判分复盘_1117.md §7.4）：
    起闭环前必须 P4 < MPC 上限、P7 < MPC 上限 且 F1 > 10 且 pump2_state = 1（门槛读 config，当前 175 / 168）。冷态直接复热到满载时热惯性会把
    P7 从 112 顶到 175（17:08 那次闭环只活 9 s 就被安全壳收走）——这是流程门槛，不是控制器参数。
    默认只提醒；起闭环前跑 --loop 时判不通过。
用法：python -X utf8 tools/preflight.py            （约 10–40 s，T9 历史取决于网关快慢）
      python -X utf8 tools/preflight.py --loop     （起闭环前：起机门槛不过判不通过）
      python -X utf8 tools/preflight.py --no-heat  （本来就不加热的测试：加热电流只提示不判失败）
      python -X utf8 tools/preflight.py --ab       （负载 A/B 计分段开始前：T9 近 10 min 波动 ≥ 0.3 K 判不通过；默认只提醒）
      python -X utf8 tools/preflight.py --pre-heat （软起前：支路阀门 / 泵频不过判不通过；默认只提醒）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import collect  # noqa: E402
from dispatch.loop import BASE, read_values  # noqa: E402

ETV1 = "tag_1785493045407"; PUMP = "cdu_s7_pump2_write_0"
TRAYS = (1, 2, 3); CH = range(1, 9)
T9_WIN_MIN, T9_PP_OK = 10, 0.3
READ_TRIES = 3
V_SET_MAX = 140.0                       # 11/09：V3 满载 36 kW = 134.4 V（原 110 是 V1 时代"测试序列最高 107 V"）；高于这个的设定一定是别人留下的
EXIT_NOT_PASS = 2                       # 检查项没过（程序本身没出错）；1 = 程序出错 / 网关连不上


CW_API = "http://192.168.2.100:8080"                # 冷却塔中控平台后台（与网关同款只读 API）
CW_BYPASS = "modbus_1779181006964_605"              # 冷却旁通阀反馈开度 %
PUMP_MIN, TRAY_F_MIN = 55.0, 9.5                    # 软起前：泵 ≥ 55 Hz、每路 Tray 流量 ≥ 9.5（PLC 低流量线 9 + 余量）
def _p4_p7_gates() -> tuple[float, float]:
    """起闭环门槛 = **MPC 内部上限**（config analysis.mpc_y_bounds），不是安全壳。
    理由：门槛的目的是“起机后 MPC 不会立刻大动作”。11/17 的 176/168 本来就贴着 MPC 的 175/168；
    11/26 一度按安全壳派生（188/210），但与 MPC 内部上限差 13/42 kPa——起机后头几分钟 MPC 会猛动作，已改回。
    11/26 16:30：P7 在 config 里写 [null, null]（MPC 不约束 P7）时，门槛退到「安全壳 220 − 10 = 210」——
    此时 MPC 对 P7 没有软限，“起机后立刻大动作”的风险消失，只需要不贴着保护线起机。"""
    a = (yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}).get("analysis") or {}
    yb = a.get("mpc_y_bounds") or {}
    def hi(tag, d):
        v = (yb.get(tag) or [None, None])[1]
        return float(v) if v is not None else float(d)
    p7 = hi("cdu_s7_p_7", 168.0)
    if (yb.get("cdu_s7_p_7") or [None, None])[1] is None:                     # MPC 不约束 P7 → 退到安全壳 − 10
        m = ((yaml.safe_load((ROOT / "safety" / "safety.yaml").read_text(encoding="utf-8")) or {}).get("safety") or {}).get("monitored") or {}
        p7 = float((m.get("cdu_s7_p_7") or {}).get("max") or 220.0) - 10.0
    return hi("cdu_s7_p_4", 175.0), p7


P4_GATE, P7_GATE = _p4_p7_gates()                   # ← config: mpc_y_bounds（当前 175 / 168），与 MPC 内部软限一致
F1_GATE = 10.0                                      # 供液总流量 > 10 才算真有循环（经验值）
DP_GATE = 190.0                                      # 11/25：压差也要垫够。dp 低于它起闭环，MPC 唯一手段是升泵抬 dp，而泵压会把 P4 一起顶穿
                                                     #   （18:26 实测：dp 131 起机，泵 45→70 只用 8 s，P4 152→183，4 s 就违约 19 kPa，QP 全程无解）
BRANCH_EEV = ("cdu_s7_eev_3", "cdu_s7_eev_4", "cdu_s7_eev_5")
TRAY_FLOW = {1: "cdu_s7_flow_15", 2: "cdu_s7_flow_16", 3: "cdu_s7_flow_17"}
T9_BAND = (25.0, 27.0); T9_HIGH = 27.5; BYPASS_IDLE = 2.0
MENU = {   # docs/03_上台测试规程.md 第 3 节
    "甲 稳、在区间": "S3（低负载稳态验收格）、X1（换设定验收格）、A/B（如 A7 加负载开阀量改准 的 ABAB）",
    "乙 晃": "E1（冷却水起落验收格）+ A5（冷却水晃动下 T8 抑制：限速 0.3 / 1 %/s 交替）+ L1（长时间连续）；A/B 只能 ABAB 交替多轮",
    "丙 偏低": "高负载格 S1（满载稳态）、D4（单路满载）、L5（最高负载）看 P7 峰值；不测 S3（低负载阀门到下限压不住）",
    "丁 偏高": "先把冷却水设定调低一档等稳，或只做开环测试；T8 = 28 计分不做；不加热时不开泵（T9 > T8 泵会气蚀）",
}


def classify(t9: float, ptp: float | None, bypass: float | None) -> str:
    """冷却水分类（docs/03 第 3 节）：先看偏高 / 偏低，再看稳不稳（旁通阀在调且 10 min 波动 ≥ 0.3 = 晃）"""
    if t9 > T9_HIGH: return "丁 偏高"
    shaky = (ptp is not None and ptp >= T9_PP_OK) and (bypass is None or bypass >= BYPASS_IDLE)
    if shaky: return "乙 晃"
    if t9 < T9_BAND[0]: return "丙 偏低"
    return "甲 稳、在区间" if t9 <= T9_BAND[1] else "丁 偏高"


# 11/09 你定：跑测试前按当天天气主动推荐温度（Tset 温度设定 + 冷却水设定），写进测试单"上台前"第 3 步。
# 依据（全是已定指标 / 实测，不是新需求）：
#   上限：36 kW 冷却水阀全开 TS6（板换后液温）比 T9（冷却水进水温度）高 1.1–1.4 K（11/06），控制器内部守 Tset + 2.0 → T9 ≤ Tset + 0.6；
#   下沿：低负载 TS8（泵前液温）≈ T9，带下沿 Tset − 1.5；
#   P7（储液罐压力）：Tset > 28 离线 P7 到 169（11/08）→ Tset 最高 28；产品初值 27（11/06），冬天没理由往下调（调低 T9 更冷，低负载过冷度更差：11/05 T9 20 ℃ 0 kW 过冷度 2.2–2.4 K，11/09 T9 14–16 ℃ 低负载过冷度崩到 1.66 K）；
#   T9 下限 22 ℃ 是暂定参考（CW2（0 kW 时冷却水下限）还没定数，20 ℃ 已实测不行）；
#   冷却水设定 → T9：10/13 设 28 → T9 27.6（低 0.4），10/11 记过低 2–3 K；默认按 0.5，给了 --cw-set（现在的设定）就用实测差。
TSET_DEF, TSET_MAX, TSET_MIN = 27.0, 28.0, 22.0
T9_HI_OVER_TSET, T9_LO_UNDER_TSET, T9_AIM_UNDER_TSET = 0.6, 1.5, 0.5
T9_FLOOR_REF, CW_LOSS_DEF = 22.0, 0.5


def recommend_temps(tower_out: float, t9_now: float | None, cw_set_now: float | None) -> tuple[float, int, float, list[str]]:
    """返回（推荐 Tset、推荐冷却水设定（整数）、预计 T9、说明）。塔出水 = 冷却塔今天自然能给的最低水温。
    规则一句话：Tset 用产品初值 27；只有塔出水太热、T9 压不到 Tset + 0.6 以下时才往上抬（最多 28）；冷却水设定让 T9 落在 Tset − 0.5。"""
    loss = (cw_set_now - t9_now) if (cw_set_now is not None and t9_now is not None and cw_set_now > tower_out + 1) else CW_LOSS_DEF
    tset = float(np.clip(max(TSET_DEF, np.ceil((tower_out - T9_HI_OVER_TSET + 0.5) * 2) / 2), TSET_MIN, TSET_MAX))
    cw = int(np.round(tset - T9_AIM_UNDER_TSET + loss))
    t9_exp = max(cw - loss, tower_out)                               # 设定低于塔出水 = 旁通阀不调，T9 就是塔出水
    gap = cw - tower_out
    why = [f"窗口：T9 要在 {tset - T9_LO_UNDER_TSET:g}–{tset + T9_HI_OVER_TSET:g} ℃（上沿 = 满载 TS6（板换后液温）守得住，下沿 = 低负载 TS8（泵前液温）不出带）",
           f"冷却水设定 → T9 按低 {loss:.1f} K 算" + ("（用你给的现设定和现 T9 实测）" if loss != CW_LOSS_DEF else "（默认值；加 --cw-set 现设定可按今天实测）")]
    if t9_exp > tset + T9_HI_OVER_TSET:
        why.append(f"❗ 塔出水 {tower_out:.1f} ℃ 太热，Tset 抬到 28 也守不住 TS6：只做开环 / 不怕 T9 的测试（丁 偏高）")
    if t9_exp < T9_FLOOR_REF:
        why.append(f"❗ 预计 T9 {t9_exp:.1f} ℃ 低于暂定下限 {T9_FLOOR_REF:g}：低负载 / 0 kW 段过冷度会掉（11/05、11/09 实测）")
    if gap > 1:
        why.append(f"塔出水 {tower_out:.1f} ℃ 比设定低 {gap:.0f} K，旁通阀要混水，T9 可能晃（11/09 差 6 K 时 2 min 掉 3.7 K）——"
                   "按黄金法则 7 不为求稳改设定，当天就在这个波动下测，计分段中途不改")
    else:
        why.append("设定不高于塔出水：旁通阀不调，T9 ≈ 塔出水、只随天气慢变")
    return tset, cw, t9_exp, why


def read_weather() -> dict:
    """冷却塔平台：室外温度 / 湿度 / 湿球（Stull 2011 近似：冷却塔最低只能冷到湿球 + 2–3 K）、塔出水、供水、旁通阀开度"""
    cs = {p["key"]: p["value"] for p in requests.get(f"{CW_API}/api/lab/cold-source", timeout=5).json()["data"]["properties"]}
    ta, rh = cs.get("l_tdb", float("nan")), cs.get("l_rh", float("nan"))
    twb = ta * np.arctan(0.151977 * (rh + 8.313659) ** 0.5) + np.arctan(ta + rh) - np.arctan(rh - 1.676331) + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035
    try: byp = read_values_at(CW_API, [CW_BYPASS]).get(CW_BYPASS, float("nan"))
    except Exception: byp = float("nan")  # noqa: BLE001
    return {"ta": ta, "rh": rh, "twb": twb, "out": cs.get("lqcs_t", float("nan")), "sup": cs.get("lqgs_t", float("nan")), "byp": byp}


def temps_text(w: dict, t9_now: float | None, cw_set_now: float | None) -> str:
    tset, cw, t9e, why = recommend_temps(w["out"], t9_now, cw_set_now)
    return (f"室外 {w['ta']:.1f} ℃ / 湿度 {w['rh']:.0f} %、塔出水 {w['out']:.1f} ℃ → 【推荐 Tset（温度设定）{tset:g} ℃、冷却水设定 {cw} ℃】（预计 T9 约 {t9e:.1f} ℃）。"
            + "；".join(why) + f"。改 Tset：dispatch/setpoints_v3.json 写 \"tset\": {tset:g}；冷却水设定由你改、今天只改这一次")


def print_temps(t9_now: float | None, cw_set_now: float | None) -> int:
    try: w = read_weather()
    except Exception as e:  # noqa: BLE001
        print(f"冷却塔平台 {CW_API} 读不到：{str(e)[:80]}（请人工看冷却水画面的塔出水温度）"); return 1
    print(time.strftime("今天推荐温度 %Y-%m-%d %H:%M:%S")); print(temps_text(w, t9_now, cw_set_now)); return 0


def read_values_at(base: str, tags: list[str]) -> dict:
    d = requests.get(f"{base}/api/tags/values", params={"tag_ids": ",".join(tags)}, timeout=5).json()
    return {x["id"]: float(x["value"]) for x in (d if isinstance(d, list) else d.get("data", d)) if x.get("value") is not None}


def mark(ok) -> str: return "✅" if ok is True else "❌" if ok is False else "ℹ️" if ok == "info" else "⚠️"


def fmt(x, d: int = 1) -> str:
    """读不到就写"读不到"，别把 nan 当数值印出来（11/17 起机门槛用）"""
    try: return f"{float(x):.{d}f}" if np.isfinite(float(x)) else "读不到"
    except (TypeError, ValueError): return "读不到"


def reach(url: str) -> bool:
    try: requests.get(url, timeout=4); return True
    except Exception: return False  # noqa: BLE001


def t9_hist() -> tuple[float, float, int] | None:
    now = int(time.time() * 1000)
    try:
        d = collect.fetch_history(BASE, ["cdu_s7_t_9"], now - T9_WIN_MIN * 60_000, now, 30, interval_ms=10_000)
        v = np.array([float(p["val"]) for x in d for p in (x.get("points") or []) if p.get("val") is not None])
        return (float(v.mean()), float(np.ptp(v)), len(v)) if len(v) >= 10 else None
    except Exception: return None  # noqa: BLE001


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-heat", action="store_true")
    ap.add_argument("--ab", action="store_true", help="负载 A/B 计分段：T9 不稳判不通过（默认只提醒，开环阀门台阶等不怕 T9 的测试照做）")
    ap.add_argument("--pre-heat", action="store_true", help="软起前：支路阀门 / 泵频不过判不通过（默认只提醒）")
    ap.add_argument("--loop", action="store_true", help="起闭环前：起机门槛（P4/P7 按 config 的 MPC 上限、F1>10、泵在转）不过判不通过（默认只提醒）")
    ap.add_argument("--cw-set", type=float, help="现在的冷却水设定 ℃（完整自检时给了就用「设定 − 现 T9」实测差推荐今天的设定）")
    ap.add_argument("--temps-only", action="store_true", help="只读冷却塔天气、给推荐温度（不连网关，开台前在家也能看）")
    a = ap.parse_args()
    if a.temps_only: sys.exit(print_temps(None, a.cw_set))
    rows = []; add = lambda name, ok, info: rows.append((mark(ok), name, info))
    gw = reach(f"{BASE}/api/tags"); add("数据网关 .252", gw, BASE)
    scada = reach("http://172.16.21.249")                              # 控制 / 记录 / 安全都不经过 SCADA，它只是给人看、给人开泵的画面 → 连不上只提醒
    add("SCADA .249", True if scada else None, "" if scada else "这台电脑连不上（不影响闭环、记录和安全保护；操作员的屏幕能打开就行）")
    add("上位机 .97", reach("http://172.16.21.97:3003"), "断电会触发一键关机")
    if not gw:
        print("\n".join(f"{m} {n}  {i}" for m, n, i in rows)); print("\n网关连不上，后面的检查做不了：先确认台子网络 / 网关上电。"); sys.exit(1)
    cur = [f"power_s7_g{g}_c{c}_feedback_current" for g in TRAYS for c in CH]
    tags = ["onekey_shutdown", "shutdown_state", "cdu_s7_pump2_state", PUMP, ETV1, "cdu_s7_t_8", "cdu_s7_t_9", "derived_dp_tray",
            "cdu_s7_p_3",                                                                  # 11/25：dp 起机门槛要 P3−P4
            "derived_subcool_pump", "cdu_s7_p_7", "cdu_s7_p_4", "cdu_s7_flow_4", "cdu_s7_flow_1", "power_link_ok", *BRANCH_EEV, *TRAY_FLOW.values()] + cur
    v, errs = {}, []
    for i in range(0, len(tags), 20):
        for k in range(READ_TRIES):                                      # 10/9：界面刚启动时网关忙，一次 3 s 超时就把泵 / T8 全判成"读不到"——隔 1 s 重读
            try: v.update(read_values(tags[i:i + 20])); break
            except Exception as e:  # noqa: BLE001
                if k == READ_TRIES - 1: errs.append(str(e)[:80])
                else: time.sleep(1)
    if errs: add("读实时值", False, f"重试 {READ_TRIES} 次仍失败（网络 / 网关忙）：{errs[0]}")
    g = lambda t: v.get(t, float("nan"))
    miss = lambda t: t not in v                                          # 虚拟点（一键关机、电源柜在线）网关重启后没人写过就读不到值 = 待命，只提醒
    add("一键关机标志 = 0", None if miss("onekey_shutdown") else g("onekey_shutdown") == 0,
        "读不到（网关重启后还没写过，一般 = 待命；看 SCADA 一键关机按钮状态）" if miss("onekey_shutdown") else f"onekey_shutdown={g('onekey_shutdown'):g}（.97 断电后要人工复位）")
    add("泵在转", g("cdu_s7_pump2_state") == 1, f"pump2_state={g('cdu_s7_pump2_state'):g}，设定 {g(PUMP):.1f} Hz")
    gate, unknown = [], []                                               # 11/17 起机门槛：17:08 从冷态直上 36 kW，P7 被热惯性顶到 175，闭环 9 s 就回退
    if g("cdu_s7_pump2_state") != 1:
        gate.append(("flow", "泵没在转（pump2_state ≠ 1）→ 起闭环就是无循环空烧"))
    elif not (g("cdu_s7_flow_1") >= F1_GATE):
        gate.append(("flow", f"F1 {fmt(g('cdu_s7_flow_1'))} < {F1_GATE:g}（泵在转但没真循环，多半是气堵）"))
    for tag, nm, lim in (("cdu_s7_p_4", "P4", P4_GATE), ("cdu_s7_p_7", "P7", P7_GATE)):
        val = g(tag)
        if not np.isfinite(val): unknown.append(f"{nm} 读不到")
        elif val >= lim: gate.append(("press", f"{nm} {fmt(val)} ≥ {lim:g}（安全壳 {178 if nm == 'P4' else 174} 就在头上）"))
    _dp = g("cdu_s7_p_3") - g("cdu_s7_p_4")                                  # 11/25：dp 门槛（dp 太低时起闭环会把 P4 顶穿）
    if not np.isfinite(_dp): unknown.append("dp 读不到")
    elif _dp < DP_GATE: gate.append(("dp", f"dp {fmt(_dp)} < {DP_GATE:g}（起闭环后 MPC 只能升泵抬压差，P4 会被一起顶穿：18:26 实测 4 s 内 152→183）"))
    tips = []
    if any(k == "flow" for k, _ in gate): tips.append("先在现场启泵 45 Hz（远程写 state 会间歇失败），确认三路托盘流量 ≥ 8")
    if any(k == "press" for k, _ in gate): tips.append("先手动预冷（泵 60 Hz、ETV1 ≥ 60 %）把 P4 / P7 压下来")
    if any(k == "dp" for k, _ in gate): tips.append(f"先手动升泵把 dp 垫到 ≥{DP_GATE:g}（按 +7 kPa/Hz 估，别一次加太多——0 kW 时泵过 58 会失速）")
    if gate:                                                            # 有硬性不合格：--loop 时判不通过，否则只提醒
        add("起机门槛 P4/P7/F1（起闭环前）", False if a.loop else None,
            "；".join(m for _, m in gate) + " → " + "；".join(tips) + "，再起闭环")
    elif unknown:                                                       # 读不到不算过，别拿 nan 当"低于线"
        add("起机门槛 P4/P7/F1（起闭环前）", None, "；".join(unknown) + "（读不到不算过，起闭环前再跑一次）")
    else:
        add("起机门槛 P4/P7/F1（起闭环前）", True,
            f"P4 {fmt(g('cdu_s7_p_4'))} < {P4_GATE:g}、P7 {fmt(g('cdu_s7_p_7'))} < {P7_GATE:g}、F1 {fmt(g('cdu_s7_flow_1'))} > {F1_GATE:g}，可以起闭环")
    add("电源柜通信在线", None if miss("power_link_ok") else g("power_link_ok") == 1,
        "读不到（一键启动流程才会写它；以下面每路电流为准）" if miss("power_link_ok") else f"power_link_ok={g('power_link_ok'):g}")
    heat_now = (yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["rig"].get("heat_trays")) or TRAYS
    if g("cdu_s7_pump2_state") == 1:                                     # 10/13：Tray1/2 支路手阀关着（流量 0）、泵 45 Hz 时 Tray3 只有 8.3 → 软起被拦两次
        lowf = {tr: g(TRAY_FLOW[tr]) for tr in heat_now if not (g(TRAY_FLOW[tr]) >= TRAY_F_MIN)}
        eev = {t_: g(t_) for t_ in BRANCH_EEV if not (g(t_) >= 99)}
        why = []
        if g(PUMP) < PUMP_MIN: why.append(f"泵设定 {g(PUMP):.1f} Hz < {PUMP_MIN:g}（先调到 55 Hz）")
        if lowf: why.append("流量不够：" + "、".join(f"Tray{tr} {f:.1f}" + ("（= 0 多半是支路手阀关着，叫现场开阀）" if f < 0.5 else "") for tr, f in lowf.items()))
        if eev: why.append("支路电子阀没全开：" + "、".join(f"{k[-5:].upper()} {v:.0f} %" for k, v in eev.items()))
        add("支路阀门 / 泵频（软起前）", (False if a.pre_heat else None) if why else True,
            "；".join(why) if why else f"泵 {g(PUMP):.1f} Hz，三路 " + " / ".join(f"{g(TRAY_FLOW[tr]):.1f}" for tr in heat_now) + f"（≥ {TRAY_F_MIN:g}），EEV3/4/5 全开")
    else:
        add("支路阀门 / 泵频（软起前）", None, "泵没在转，开泵后再跑一次自检（--pre-heat）")
    lost = [t for t in cur if miss(t)]                                   # 10/9：电源柜断联时 1126 个 power 点全是空值，以前被当成"0 A"
    if lost: add("电源柜有读数", False, f"{len(lost)}/{len(cur)} 路电流读不到 = 网关和电源柜断联（电源柜没上电 / 通信线 / 被别的软件占着），这时写加热会超时")
    heat = (yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["rig"].get("heat_trays")) or TRAYS   # 10/10：停用的 Tray（加热程序不写它）不查
    vset = {f"power_s7_g{t}_c{c}_manual_voltage": t for t in TRAYS for c in CH}         # 10/9：同事留下 Tray3 140 V，电源柜通信一恢复就冷态直上 140 V，板温冲到 72.2
    try: v.update(read_values(list(vset)[:20])); v.update(read_values(list(vset)[20:]))
    except Exception: pass  # noqa: BLE001
    hi = sorted({vset[t] for t in vset if g(t) > V_SET_MAX and vset[t] in heat})
    add(f"电压设定都 ≤ {V_SET_MAX:g} V", False if hi else (None if any(miss(t) for t in vset) else True),
        f"Tray{'/'.join(map(str, hi))} 还留着高档设定（最高 {max(g(t) for t in vset if g(t) > V_SET_MAX and vset[t] in heat):g} V），一出电流就是冷态直上 → 先在电源柜停掉或改低" if hi else "")
    heat = (yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["rig"].get("heat_trays")) or TRAYS   # 10/10：停用的 Tray 不查出电流
    for tr in heat:
        n = sum(1 for c in CH if g(f"power_s7_g{tr}_c{c}_feedback_current") > 0.5)
        ok = None if a.no_heat else (n == len(CH))
        add(f"Tray{tr} 在出电流", ok, f"{n}/{len(CH)} 路 > 0.5 A" + ("" if n == len(CH) or a.no_heat else "（写完电压电流要每路按 START）"))
    h = t9_hist()
    if h: add(f"T9 近 {T9_WIN_MIN} min 稳", True if h[1] < T9_PP_OK else (False if a.ab else None), f"平均 {h[0]:.2f} ℃，波动 {h[1]:.2f} K（A/B 计分要 < {T9_PP_OK}，"
                 + (f"还差 {T9_PP_OK - h[1]:.2f} K 到门槛）" if h[1] < T9_PP_OK else f"超出门槛 {h[1] - T9_PP_OK:.2f} K）"))
    else: add(f"T9 近 {T9_WIN_MIN} min 稳", None, f"网关历史没取到，现在 {g('cdu_s7_t_9'):.2f} ℃，请看 SCADA 趋势")
    byp = None
    t9_now = h[0] if h else g("cdu_s7_t_9")
    try:                                                                 # 10/9：冷却水 = 冷却塔 + 旁通阀混水；阀关死 = 温控不在调、T9 稳；阀在动 = 可能振荡（干燥天）
        w = read_weather(); byp = w["byp"]
        add("冷却塔", "info", f"室外 {w['ta']:.1f} ℃ / 湿度 {w['rh']:.0f} %（湿球 {w['twb']:.1f} ℃），塔出水 {w['out']:.1f} ℃，"
            f"供水 {w['sup']:.1f} ℃，旁通阀 {byp:.0f} % → "
            + ("旁通阀关着：温控没在调，T9 应该稳（≈ 塔出水，随天气慢变）" if byp < 2 else "旁通阀在调：T9 可能振荡（干燥天），先排鲁棒性测试，A/B 改 ABAB 交替多轮"))
        add("今天推荐温度（11/09 加）", "info", temps_text(w, t9_now if np.isfinite(t9_now) else None, a.cw_set))
    except Exception:  # noqa: BLE001
        add("冷却塔", None, f"冷却塔平台 {CW_API} 读不到（不影响闭环；上台前请人工看冷却水画面，推荐温度按塔出水手算：tools/preflight.py 注释）")
    if np.isfinite(t9_now):
        cat = classify(t9_now, h[1] if h else None, byp if (byp is not None and np.isfinite(byp)) else None)
        add("今天冷却水类别 → 建议测什么", "info", f"{cat}（T9 {t9_now:.1f} ℃" + (f"、10 min 波动 {h[1]:.2f} K" if h else "") + (f"、旁通阀 {byp:.0f} %" if byp is not None and np.isfinite(byp) else "")
            + f"）→ {MENU[cat]}。每天最多改一次冷却水设定，计分段中途不改（docs/03）")
    add("现在状态", "info", f"T8 {g('cdu_s7_t_8'):.2f}  ΔP {g('derived_dp_tray'):.1f}  过冷度 {g('derived_subcool_pump'):.1f}  ETV1 {g(ETV1):.1f} %  "
        f"P7 {g('cdu_s7_p_7'):.1f}  F4 {g('cdu_s7_flow_4'):.1f}")
    try: st = json.loads((ROOT / "dispatch/state.json").read_text(encoding="utf-8")); busy = bool(st.get("running"))
    except Exception: st, busy = {}, False  # noqa: BLE001
    add("没有别的闭环在跑", None if busy else True, f"state.json running={st.get('running')}，最后 {st.get('t')}（进程被杀时可能残留 true，核对任务管理器）" if busy else "")
    print(time.strftime("上台前自检 %Y-%m-%d %H:%M:%S"))
    print("\n".join(f"{m} {n}  {i}" for m, n, i in rows))
    bad = [n for m, n, _ in rows if m == "❌"]
    print("\n结论：" + ("全部通过，可以开始。" if not bad else "不通过：" + "、".join(bad)))
    sys.exit(EXIT_NOT_PASS if bad else 0)


if __name__ == "__main__":
    main()
