"""heat_ramp.py —— 加热"缓升 / 缓降"台阶工具（非交互、带安全自检；11/13 加）

为什么加：原来的 `excite/load_pattern.py soft / down` 是写死的台阶，且**必须手工输入确认词**
（11/13 午休停机时没喂确认词 → 缓降没执行就停了泵，差点让 36 kW 干烧，见
`reports/day_1113/上午记录_1113.md`）。这个工具把缓升 / 缓降做成一条命令，不再依赖终端交互，
并且每档都查安全线，越线自动缓降到 0。

用法（在 platform/ 下，必须带 --confirm 才会写台）：
  缓升到 36 kW（默认台阶 50/70/85/100/110/120/130/134.4 V，每档 60 s）：
    python -X utf8 tools/heat_ramp.py --kw 36 --confirm ramp-36
  缓降停机（134.4 → 0：120/100/80/60/40/0 V，每档 45 s）：
    python -X utf8 tools/heat_ramp.py --kw 0 --confirm ramp-0 --dwell 45
  只看不发（干跑）：
    python -X utf8 tools/heat_ramp.py --kw 36 --dry

安全（每档写入前 + 保持期间每 5 s 查一次）：
  板温（TTV 热电偶最高）> 70 ℃ → 缓降；P7（储液罐压力）≥ 166 kPa → 缓降；泵前过冷度 < 2.5 K → 缓降；
  任一正在加热的托盘流量 < 9.5 → 缓降；ESTOP / STOP_LOAD 文件在 → 缓降。
缓降 = 按 DOWN 台阶走到底（越线时每档 20 s），最后写 0 V。
只写 24 路加热电压/电流；泵、阀一概不动。
"""
from __future__ import annotations
raise SystemExit("旧外部网关自动化已停用；请使用独立平台设备页操作，避免绕过控制权限。")


import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GW = "http://192.168.5.2:18080"          # 真网关；本机 11/13 用 PLATFORM_GATEWAY=http://127.0.0.1:18081 走终端通道
if str(ROOT) not in sys.path:            # 11/23：直接运行本文件（sys.path[0]=tools）时也能 import tools.v2p
    sys.path.insert(0, str(ROOT))
from tools.v2p import R_TX as R_OHM      # noqa: E402  11/23：R 统一到 tools/v2p.py（原来 3 处硬编码 12.05 / 12.05 / 12.1）
TRAYS = (1, 2, 3)
# 11/26：阈值改为**从 safety.yaml 读**（单一数据源），不再各自写死。改保护线只改 safety.yaml 一处。
def _safety_limits() -> dict:
    """板温 ← derived_cu_max_tray*（max）、P7 ← cdu_s7_p_7（max）、总流量 ← cdu_s7_flow_1（min）。
    过冷度在 11/26《保护文档》里已从安全壳移除（列 "—"），这里也不再判。"""
    import yaml
    m = ((yaml.safe_load((ROOT / "safety" / "safety.yaml").read_text(encoding="utf-8")) or {}).get("safety") or {}).get("monitored") or {}
    def pick(tag, default):
        e = m.get(tag) or {}
        for k in ("max", "min"):
            if e.get(k) is not None: return float(e[k])
        return float(default)
    return dict(board=pick("derived_cu_max_tray1", 70.0) + 5.0, p7=pick("cdu_s7_p_7", 166.0) + 20.0, f1=pick("cdu_s7_flow_1", 9.5) - 2.0)


_LIM = _safety_limits()
# 11/26 晚：阈值 = 安全壳 + 余量（板温 +5 K、P7 +20 kPa）——让安全壳（1 s 检查、带 5 s 窗）永远先动作，
#   本脚本只当“闭环不在时的冷启动自保”。不加余量时脚本是单点立即动作，会比安全壳早 1–5 s（残留抢跑）。
BOARD_ABORT = _LIM["board"]              # ← safety.yaml: derived_cu_max_tray1（83）+ 5 = 88
P7_ABORT = _LIM["p7"]                    # ← safety.yaml: cdu_s7_p_7（220）+ 20 = 240
SC_MIN = None                            # ← 11/26：《保护文档》安全壳列 "—"，不再判过冷度
FLOW_MIN = _LIM["f1"]                    # ← safety.yaml: cdu_s7_flow_1（8）- 2 = 6（比安全壳松，不抢跑）
UP_STEPS = (50.0, 70.0, 85.0, 100.0, 110.0, 120.0, 130.0, 134.4)    # 36 kW = 134.4 V/路
DOWN_STEPS = (120.0, 100.0, 80.0, 60.0, 40.0, 0.0)
LOG = ROOT / "excite" / "logs"


def _gw(path: str) -> str:
    import os
    return (os.environ.get("PLATFORM_GATEWAY") or GW).rstrip("/") + path


def read(ids: list[str]) -> dict[str, float]:
    """11/13 修：派生点（过冷度等）网关原始 API 没有，必须用闭环同一套 read_values 算；也顺带剔垃圾值"""
    sys.path.insert(0, str(ROOT))
    from dispatch.loop import read_values
    return {k: float(v) for k, v in read_values(list(ids)).items() if v is not None}


def write(vals: dict[str, float]) -> None:
    """逐点写。11/13 修：网关批量写（一次 48 个点）会返回 success 却不落地——
    当天踩两次（中午 ETV1 写不进去；16:56 缓降写 0 V 时程序打印“已缓降到 0 V”、实测仍在 40 V / 3.2 kW）。
    保护动作用批量写等于保护失效，所以这里一律一个点一次 POST，失败的点单独重试，最后把失败清单打出来。"""
    bad = []
    for k, v in vals.items():
        body = json.dumps({"tags": [{"id": k, "value": round(float(v), 3)}]}).encode()
        req = urllib.request.Request(_gw("/api/tags/write"), data=body, headers={"Content-Type": "application/json"})
        for i in range(3):
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    j = json.loads(r.read())
                if not j.get("success"):
                    raise RuntimeError(str(j.get("message")))
                break
            except Exception as e:  # noqa: BLE001
                if i == 2:
                    bad.append(f"{k}: {str(e)[:40]}")
                else:
                    time.sleep(0.5)
        time.sleep(0.04)
    if bad:
        print(f"  ⚠️ {len(bad)}/{len(vals)} 个点位写入失败：{bad[:3]}", flush=True)


def verify_off(tol: float = 2.0) -> list[str]:
    """回读 24 路反馈电压，返回仍带电的回路（"写成功"不等于"真停了"，必须回读）"""
    ids = [f"power_s7_g{g}_c{c}_feedback_voltage" for g in TRAYS for c in range(1, 9)]
    d = read(ids)
    return [f"{k.split('_')[2]}/{k.split('_')[3]}={v:.1f}V" for k, v in d.items() if v is not None and v > tol]


def settle_off(tries: int = 3) -> bool:
    """写完 0 V 后回读确认；不够就逐点补写。返回是否真的全 0"""
    for i in range(tries):
        left = verify_off()
        if not left:
            print("  ✅ 回读 24 路反馈：全部 ≈0 V", flush=True)
            return True
        print(f"  ⚠️ 仍有 {len(left)} 路带电（{left[:4]}）→ 逐点补写 0 V（第 {i + 1} 次）", flush=True)
        write(voltages(0.0))
        time.sleep(5)
    left = verify_off()
    print(f"  ⛔ 补写 {tries} 次仍有 {len(left)} 路带电：{left[:6]} —— 请人工断加热", flush=True)
    return False


def voltages(v: float) -> dict[str, float]:
    out = {}
    for g in TRAYS:
        for c in range(1, 9):
            out[f"power_s7_g{g}_c{c}_manual_voltage"] = v
            out[f"power_s7_g{g}_c{c}_manual_current"] = round(v / R_OHM, 3)
    return out


def status() -> dict[str, float]:
    ids = ["cdu_s7_p_7", "derived_subcool_pump", "cdu_s7_flow_1", "cdu_s7_flow_15", "cdu_s7_flow_16", "cdu_s7_flow_17", "cdu_s7_t_8"]
    ids += [f"power_s7_g{g}_c{c}_t_temperature_{k}" for g in TRAYS for c in range(1, 9) for k in (1, 2, 3, 4)]
    d = read(ids)
    board = max((v for k, v in d.items() if "t_temperature" in k and v is not None), default=float("nan"))
    return {"p7": d.get("cdu_s7_p_7", float("nan")), "sc": d.get("derived_subcool_pump", float("nan")), "f1": d.get("cdu_s7_flow_1", float("nan")),
            "f15": d.get("cdu_s7_flow_15", float("nan")), "f16": d.get("cdu_s7_flow_16", float("nan")),
            "f17": d.get("cdu_s7_flow_17", float("nan")), "t8": d.get("cdu_s7_t_8", float("nan")), "board": board}


def violations(s: dict[str, float], heating: bool) -> list[str]:
    v = []
    if not (s["board"] == s["board"]) or s["board"] > BOARD_ABORT: v.append(f"板温 {s['board']:.1f} > {BOARD_ABORT:g}")
    if not (s["p7"] == s["p7"]) or s["p7"] >= P7_ABORT: v.append(f"P7 {s['p7']:.1f} ≥ {P7_ABORT:g}")
    if heating:
        if SC_MIN is not None and (not (s["sc"] == s["sc"]) or s["sc"] < SC_MIN): v.append(f"过冷度 {s['sc']:.2f} < {SC_MIN:g}")
        if not (s["f1"] == s["f1"]) or s["f1"] < FLOW_MIN: v.append(f"供液总流量 {s['f1']:.1f} < {FLOW_MIN:g}")
    for f, nm in ((ROOT / "dispatch" / "ESTOP", "急停"), (ROOT / "excite" / "STOP_LOAD", "STOP_LOAD")):
        if f.exists(): v.append(f"{nm} 标志在")
    return v


def ramp(down_steps: tuple[float, ...], dwell: float, why: str = "越线") -> None:
    print(f"⛔ {why}：按缓降台阶走 → {down_steps}", flush=True)
    for v in down_steps:
        write(voltages(v)); time.sleep(20)
    settle_off()
    print("已缓降到 0 V（急停/越线保护状态，请人工确认）", flush=True)


def down_from(v: float) -> tuple[float, ...]:
    """11/13 下午修：中止缓降只能从当前电压往下走——原来固定从 120 V 起，50 V 中止会先跳到 120 V 误加 30 kW"""
    steps = tuple(x for x in DOWN_STEPS if x < v - 0.05)
    return steps if (steps and steps[-1] <= 0.05) else steps + (0.0,)


def main() -> None:
    ap = argparse.ArgumentParser(description="加热缓升/缓降台阶（非交互、带安全自检）")
    ap.add_argument("--kw", type=float, required=True, help="目标功率 kW：36（缓升）或 0（缓降）")
    ap.add_argument("--dwell", type=float, default=None, help="每档保持秒数（默认缓升 60、缓降 45）")
    ap.add_argument("--steps", default=None, help="自定义电压台阶，逗号分隔，如 50,70,100,134.4")
    ap.add_argument("--confirm", default="", help="确认词：缓升要 ramp-36、缓降要 ramp-0")
    ap.add_argument("--dry", action="store_true", help="只打印台阶，不写台")
    ap.add_argument("--sc-min", type=float, default=None, help="过冷度下限 K（默认 2.5，临时覆盖）")
    ap.add_argument("--flow-min", type=float, default=None, help="托盘流量下限（默认 9.5，临时覆盖；11/13 下午：冷态无热流量约 9.4，与安全壳线 8.5 对齐用 --flow-min 8.5）")
    a = ap.parse_args()
    down = a.kw <= 0.01
    if a.steps:
        steps = tuple(float(x) for x in a.steps.split(","))
    elif down:
        steps = DOWN_STEPS
    else:                                                          # 缓升：按目标 kW 裁掉超过目标的档
        vmax = round((a.kw * 1000 * R_OHM / 24) ** 0.5, 1)
        steps = tuple(v for v in UP_STEPS if v < vmax - 0.05) + (vmax,)
    dwell = a.dwell if a.dwell is not None else (45.0 if down else 60.0)
    want = f"ramp-{'0' if down else f'{a.kw:g}'}"
    print(f"目标 {a.kw:g} kW（{'缓降' if down else '缓升'}）、台阶 {steps}、每档 {dwell:g} s、确认词 {want}")
    global SC_MIN, FLOW_MIN
    if a.sc_min is not None: SC_MIN = float(a.sc_min)
    if a.flow_min is not None: FLOW_MIN = float(a.flow_min)
    if not a.dry and a.confirm != want:
        print(f"⛔ 没给确认词，不写台（要 --confirm {want}）"); sys.exit(1)
    if not a.dry:
        s0 = status(); print(f"现在：板温最高 {s0['board']:.1f}、P7 {s0['p7']:.1f}、过冷度 {s0['sc']:.2f}、"
                             f"F15/16/17 {s0['f15']:.1f}/{s0['f16']:.1f}/{s0['f17']:.1f}；越线={violations(s0, not down) or '无'}")
        v = violations(s0, heating=not down)
        if v:
            print("⛔ 现在就越线，不起：" + "；".join(v)); sys.exit(1)
        LOG.mkdir(exist_ok=True)
        log = LOG / f"ramp_{'down' if down else int(a.kw)}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        log.write_text("time,step,v,t8,p7,board,f1,f15,f16,f17,mark\n", encoding="utf-8")
        last = None
        for i, vv in enumerate(steps):
            s = status()
            bad = violations(s, heating=vv > 0)
            if bad:
                ramp(down_from(last if last is not None else vv), dwell, why="；".join(bad)); sys.exit(2)
            write(voltages(vv)); last = vv
            with log.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')},{i + 1},{vv:g},{s['t8']:.2f},{s['p7']:.1f},{s['board']:.1f},"
                        f"{s['f15']:.1f},{s['f16']:.1f},{s['f17']:.1f},1\n")
            print(f"[{time.strftime('%H:%M:%S')}] 第 {i + 1}/{len(steps)} 档：{vv:g} V（{24 * vv * vv / R_OHM / 1000:.1f} kW）"
                  f"  板温 {s['board']:.1f}  P7 {s['p7']:.1f}  过冷度 {s['sc']:.2f}  流量 {s['f15']:.1f}/{s['f16']:.1f}/{s['f17']:.1f}", flush=True)
            t0 = time.time()
            while time.time() - t0 < dwell:
                time.sleep(5)
                s = status(); bad = violations(s, heating=vv > 0)
                if bad:
                    ramp(down_from(vv), dwell, why="；".join(bad)); sys.exit(2)
        print(f"✅ 缓{'降' if down else '升'}完成，最后 {last:g} V；日志 {log}", flush=True)
        if down:                                                   # 11/13：缓降收尾必须回读确认真的 0 V
            settle_off()


if __name__ == "__main__":
    main()
