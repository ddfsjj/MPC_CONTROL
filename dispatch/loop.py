"""
dispatch/loop.py —— 闭环下发（整个平台里**唯一**会写点位的文件）
=========================================
小白解释：
  影子模式是"读 → 算 → 记录"；这里多了最后一步"写"。每一拍：
    读真机 → 控制器算（执行器边界 = safety.yaml ∩ mpc_bounds 建模范围，进 MPC 当约束）→ 安全壳（限幅/限速/联锁/监视）→ 写网关 → 记日志
    牵绳（--leash ±N，离启动值不超过 N）只给新台子第一次通电闭环用，默认 0 = 不用：执行器该去哪由 mpc_bounds 决定，不是离启动值多远

  三档，一档一档往上走：
    --mode dry    全套算完、日志全记，**一个字都不写**（= 影子 + 安全壳，验证循环本身）
    --mode echo   把 3 个执行器的**当前值原样写回去一次**，2 s 后读回来核对 —— 验证写接口通、PLC 接受、不被覆盖
    --mode arm    真闭环。启动要手工输入确认词；限时；带牵绳

  设定值 / 控制目标：dispatch/setpoints.json，运行中随时改、保存即生效（每拍检查文件）：
      {"econtrol_fs_1": 2.8, "tag_1785738730448": 0.30, "econtrol_em_1": null}
    数字 = 这个量要控到这里；null = 不控（浮动）。把 null 改成数字就是"添加控制目标"。
    能控的量 = 模型的输出（config.yaml: sim.outputs）。要控一个模型里没有的量：先加进 sim.outputs → 重新采集/建模，模型知道它才控得了。

  停：三种方式都立即停止写入，执行器**保持在最后一个值**（不回退、不归零）：
    ① Ctrl+C   ② 在 dispatch/ 里放一个名为 STOP 的文件   ③ 时间到
  急停 / 回退由安全壳决定（safety.yaml monitored: PS-2/PS-5 冲高 → estop 停泵；PS-1/LS-1 过低 → fallback），触发后锁存、退出。

  看门狗：连续 3 拍读不到数据 → 停写（保持）；连续 10 拍 → 退出。干度值出 [0,1] 或干度心跳 5 s 不变 → 本拍不写；连续 30 s → 退出。
  235 自动化在跑 / 三个控制模式点位不为 0 → 拒绝启动（两个人同时写一个阀会打架）。

用法：
  python dispatch/loop.py --mode dry  --ctrl mpc --minutes 5
  python dispatch/loop.py --mode echo
  python dispatch/loop.py --mode arm  --ctrl mpc --minutes 20            # 新台子第一次可加 --leash 5 看两分钟

  V2（11/05 加，--ctrl mpcv2）：controllers/mpc_v2.py 的控制器（C0 托盘压差 190、C1 回液压力跟 T9）。和原来的 mpc 分开走，原路径不动：
    模型 controllers/mpc_v2.V2_MODEL（11/05 晚起 sim/ctrl_v2_1105.json）；设定值文件 dispatch/setpoints_v2.json（默认 托盘压差 190）；回液压力设定每拍按 T9 用 V2 公式算（c1_sp）；
    每拍读 F4 / T10 / T9 算冷却水带走的热量（60 s 平均）换算冷却水阀力度；参数 = mpc_v2.V2_DEFAULTS；控制器限速只用安全壳的（冷却水阀要能几秒关下去）。
    离线先接 V2 假台网关：python -X utf8 sim/sim_gateway_v2.py，再 set PLATFORM_GATEWAY=http://127.0.0.1:18998

  V3（11/07 加，--ctrl mpcv3）：controllers/mpc_v3.py（保护 TS6 ≤ Tset + 2.5 / P7 ≤ 166 / 过冷度 ≥ 3 > C0 压差 P3 − P4 = 206 ± 2 > TS8 = Tset ± 1.5）。和 V2 一样单独走，原路径不动：
    参数全部 = mpc_v3.V3_DEFAULTS（离线验证过的那一套，这里不另调）；P3 − P4 是 config derived 里的 dp34；Tset 在 dispatch/setpoints_v3.json 的 "tset"（默认 27，改了下一拍生效）；
    每拍读 F4 / T10 / T9 算冷却水带走的热量（60 s 平均）喂 set_heat；T9 每拍一起交给控制器（冷却水温升上限要用）；执行器范围 = safety.yaml（同离线）；控制器限速只用安全壳的。
    离线先接 V3 假台网关：python -X utf8 sim/sim_gateway_v3.py，再 set PLATFORM_GATEWAY=http://127.0.0.1:18998
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv as _csv_mod
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "1")   # 11/10 P9 根因：数学库多线程抢核，真台每拍求解 1.1–1.55 s（重放今天数据：多线程 1.24 s / 单线程 0.16 s）；离线脚本一直是单线程所以快。必须在 import numpy 之前
import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import gateway_url                                  # noqa: E402  11/16：网关地址解析（有线优先、无线回退）
from analysis.drift import load_monitor            # noqa: E402
from controllers import PID                         # noqa: E402
from controllers.mpc import MPC                     # noqa: E402
from controllers import mpc_v2 as V2                 # noqa: E402  V2 控制器（--ctrl mpcv2）
from controllers import mpc_v3 as V3                 # noqa: E402  V3 控制器（--ctrl mpcv3，11/07）
from safety.envelope import SafetyEnvelope   # noqa: E402
from sim.plant import Plant                         # noqa: E402
from dispatch import feasible                        # noqa: E402  可达范围提示
from dispatch import resume                          # noqa: E402  D2 ①：停闭环存盘、重起接上

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
BASE = gateway_url.resolve(CFG)   # 11/16：有线优先 → 无线回退（config gateway.base_url + fallback_urls）；环境变量 PLATFORM_GATEWAY / RIG_GW 仍最高优先（离线假台、界面测试走那条）
RIG = CFG.get("rig") or {}
AUTO = RIG.get("auto_url") or ""                                   # 235 自动化地址（config rig.auto_url；空 = 没有这台）
PLANT_JSON = ROOT / "sim/plant_n4sid.json"
V2_JSON = V2.V2_MODEL                                          # --ctrl mpcv2 用的控制器模型（11/05 晚起 = sim/ctrl_v2_1105.json，冷却水阀 = 热量 / 冷却水流量）
V2_MVS = ("cdu_s7_pump2_write_0", "cdu_s7_eev_2", "tag_1785493045407")   # V2 动泵、旁通阀、冷却水阀
V2_HEAT_TAGS = ("cdu_s7_flow_4", "cdu_s7_t_10", "cdu_s7_t_9")             # 冷却水带走热量 = F4 ×（T10 − T9）× 1.161
CTRL_JSON = PLANT_JSON                                         # MPC 自己用的模型（A7 开时换成 config analysis.a7.ctrl_model；体检、可达性、日志仍按 PLANT_JSON）
SP_FILE = ROOT / "dispatch/setpoints.json"
STOP_FILE = ROOT / "dispatch/STOP"
LOG_DIR = Path(os.environ.get("PLATFORM_LOGDIR") or ROOT / "dispatch/logs")   # 11/10 晚：PLATFORM_LOGDIR 只给离线假台用（日志不和真台混）；真台不设 = dispatch/logs
STATE_FILE = (LOG_DIR / "state.json") if os.environ.get("PLATFORM_LOGDIR") else ROOT / "dispatch/state.json"
SCHED_FILE = ROOT / "dispatch/schedule.json"       # 设定值序列：{"steps":[{"hold_s":300,"sp":{tag:val}}...], "i":-1, "started":0}          # 每拍写一份当前状态，给控制界面（dispatch/server.py）轮询
PAIRING = CFG["analysis"].get("control_pairing") or CFG["analysis"]["expected_pairing"]
MVS = list(CFG["analysis"].get("mpc_mvs") or [])
MPC_RATE = dict(CFG["analysis"].get("mpc_rate") or {})
_INF = float("inf")
def _lim(x, dflt):                                             # 11/16：config 里允许写 null = 该侧不设限
    return dflt if x is None or x == "" else float(x)
MPC_YB = {t: (_lim(v[0], -_INF), _lim(v[1], _INF)) for t, v in (CFG["analysis"].get("mpc_y_bounds") or {}).items() if v}   # 10/16 DP1 F2：被控量软上下限 {tag: [lo, hi]}（超出按大罚分，控制器自己优先守）；没写 = 没有。11/16 支持 null
MPC_SLACK = {t: float(v) for t, v in (CFG["analysis"].get("mpc_slack") or {}).items()}   # 11/16 V4：逐通道越线代价（分层让路）{tag: w}；没写 = slack_weight 1e4
MPC_Q = {t: float(v) for t, v in (CFG["analysis"].get("mpc_q") or {}).items()}   # 11/17 V4：逐输出目标权重（增量覆盖 V3_DEFAULTS.Q）；11/17 起只有 DP 非零，其余只做范围
MPC_R = {t: float(v) for t, v in (CFG["analysis"].get("mpc_r") or {}).items()}   # 动作惩罚按执行器单独设 {tag: R}；没写的用 tune_mpc 的 r（默认 0.1）
MPC_DEAD = {t: float(v) for t, v in (CFG["analysis"].get("mpc_move_dead") or {}).items()}   # 11/26：动作死区 {tag: 点}；空 = 关（默认）。11/26 起随 2A 一起关，见 mpc_v3.py:move_dead 的说明
# 11/26：TS6 上限走 config（analysis.mpc_ts6_above = Tset + 该值）。null = 不做 TS6 约束（V4 口径 A/B）；键缺失 = 用 V3_DEFAULTS（2.5）
_TS6A_UNSET = object()
MPC_TS6A = CFG["analysis"].get("mpc_ts6_above", _TS6A_UNSET)
LO_WIDEN: dict = {}                                            # 10/11 R3：控制下限 = config mpc_bounds 一处；模型执行器范围（30）比它高时跟着放宽（10/10 漏放一处，MPC 停在 30）。安全壳下限是外边界，只在 safety.yaml 改
MPC_BOUNDS = {t: tuple(v) for t, v in (CFG["analysis"].get("mpc_bounds") or {}).items()}   # 建模范围：模型没见过的地方不去
HEATER = CFG["analysis"].get("heater") or {}
MPC_HOLD = dict(CFG["analysis"].get("mpc_hold") or {})
MPC_HOLD_REF = dict(CFG["analysis"].get("mpc_hold_ref") or {})
from controllers.zone import resolve_zone
CV_ZONE, CV_ZONE_WHY = resolve_zone(CFG, PLANT_JSON)          # 区间控制半带宽（工程单位）：config cv_zone 写 auto 时从 分辨率/2σ噪声/半档效应 算（controllers/zone.py）；空 = 点控制
CV_ZONE_QIN = {t: float(v) for t, v in (CFG["analysis"].get("cv_zone_q_in") or {}).items()}   # 区间带内权重（比例），没列的 = 0.1
REF_TRAJ = bool(CFG["analysis"].get("ref_traj", False))                                          # 参考轨迹（controllers/mpc.py ref_traj）：设定值变化走一阶指数，τ 从 限速×增益 自动算
REF_SPEED = float(CFG["analysis"].get("ref_traj_speed", 1.0))                                  # 参考轨迹加快倍数（可达速率 ×它，τ ÷它）：9/29 E1 定 2
MPC_QUANT = {t: float(v) for t, v in (CFG["analysis"].get("mpc_quant") or {}).items() if v}          # 离散档执行器 {tag: 档距}：进 MPC 当优化约束（第一步动作落在档上），不做事后取整/回差
CV_RANGE = {t: (float(v[0]), float(v[1])) for t, v in (CFG["analysis"].get("cv_range") or {}).items() if v}   # 浮动 CV 的允许范围：范围内权重 0，跑出去才拉回（多余自由度钉住 ①）
CV_RANGE_W = float(CFG["analysis"].get("cv_range_weight", 0.25))            # 范围出界权重 = CV 自身权重 × 它（目标 > 范围 > 静息值）
MPC_HOLD_DEFAULT = float(CFG["analysis"].get("mpc_hold_default") or 0.0)   # 非主手（不是 control_pairing 里任何 CV 的主手）默认回基准权重；家 = 建模工作点 u0（多余自由度钉住 ②）
OBS_LOAD = dict((CFG["analysis"].get("observer") or {}).get("load") or {})   # A4 负载早期信号（config analysis.observer.load）；--a4 on/off 可临时覆盖 enabled
LOG_EXTRA = list(CFG["analysis"].get("log_extra") or [])                  # 闭环日志顺带记的点位（x_<tag>，只记不控；9/28 起记全部压力，别再出现数据缺口）
M2 = dict(CFG["analysis"].get("m2") or {})                                # M2（10/11 用户定）：ETV1 拉直曲线按实测流量 + 板换热平衡重做的模型 + ETV1 动作惩罚 18；--m2 on/off 可临时覆盖 enabled
A7 = dict(CFG["analysis"].get("a7") or {})                                # A7（10/8 批）：K、模型里阀门滞后改成按真台数据测的值；只换两个文件，--a7 on/off 可临时覆盖 enabled
T9_TAG = "cdu_s7_t_9"; TS8_TAG = "cdu_s7_t_8"; HF_TC = 30.9
def _slope(h):   # 最小二乘斜率（K/s）；点不够 / 没数时分母加小量、空集按 0 → 自然得 0，不用判断
    h = np.asarray(h, float).reshape(-1, 2); x = h[:, 0] - np.sum(h[:, 0]) / max(len(h), 1); yv = h[:, 1] - np.sum(h[:, 1]) / max(len(h), 1); return float((x * yv).sum() / ((x * x).sum() + 1e-6))
HFLOOR = dict(CFG["analysis"].get("etv1_heat_floor") or {})                    # 11/09 晚「带热下限」（默认关；--heat-floor on/off 覆盖）
HEST = dict(CFG["analysis"].get("v3_heat_est") or {})                          # 11/10 晚：热量能量守恒估计（c_cond_kj_k = 0、win_s = 60 = 原样：冷却水带走热量 60 s 平均；--heat-est on/off 覆盖）
F4CON = dict(CFG["analysis"].get("etv1_f4_min") or {})                     # C1 ③（10/14 用户同意，默认关）：ETV1 下限 = 流量表⁻¹(F4 下限 ÷ 流量比例)，流量比例 = 实测 F4 ÷ 流量表，低通；--f4-con on/off 可临时覆盖 enabled
F4_TAG = "cdu_s7_flow_4"
TS_SCALE = float(os.environ.get("PLATFORM_TIMESCALE") or 1)                # 时间倍速：只给接"会动的假台"（sim/sim_gateway.py --speed）离线测试用，真台永远 1
HOT = dict(CFG["analysis"].get("hot_switch") or {})                         # D2 ②（10/14）：运行中切换开关，新控制器先在后台用真实数据预热 warmup_s 再接手
RESUME_V3 = dict(CFG["analysis"].get("resume_v3") or {})                    # 11/09 晚 P3：V3 重起历史预热（默认关，--resume on 开）
RESUME = dict(CFG["analysis"].get("resume") or {})                         # D2 ①（10/15）：重起闭环时观测器接着上次存盘 + 历史库补看停着那段（dispatch/resume.py）；--resume on/off 可临时覆盖 enabled
SWITCH_FILE = ROOT / "dispatch/switch.json"                                 # 运行中切换：写这个文件（dispatch/switch.py），闭环每拍看一眼
BASE_SW: dict = {}                                                          # 启动时 config 原样的快照（apply_switches 每次从这出发）；main 开头填

AUX_TAGS: list[str] = []                                                   # A4 用 P15−P16 等"额外负载测量"时要读的点位（main 里按 --a4 / --a4-signal 定）
OBS_QD = {t: float(v) for t, v in ((CFG["analysis"].get("observer") or {}).get("qd") or {}).items()}   # 观测器 qd 按被控量（analysis/qd_tune.py 真机回放定） 写了就用 config 的，没写用启动时位置       # 备用手「回基准」惩罚 {tag: 权重}：平时待在启动时的位置，主手不够时才动     # MPC 自己的每秒限速（比安全壳更紧，控制器"想"的时候就不猛）
MODE_TAGS = dict(RIG.get("mode_tags") or {})                       # PLC 内置闭环的模式点位（config rig.mode_tags）
DRY_TAG, DRY_HB = (RIG.get("dryness") or {}).get("value") or "", (RIG.get("dryness") or {}).get("heartbeat") or ""   # 干度值、干度心跳（config rig.dryness）
MAIN_PUMP = RIG.get("main_pump") or ""
GOOD = set(CFG["collect"]["good_quality"])
ARM_WORD = "我确认闭环"


# ---------- 网关读写 ----------
from analysis.derived import DerivedSet
DERIVED = DerivedSet.from_config(CFG)                                # 派生点位（config derived 段）：读值时自动算出来，像普通点位一样用
_ALL_TAGS: list[str] = []                                           # 网关全部点位 id（通配聚合展开用），第一次读时缓存
_HTTP = requests.Session()                                          # 复用 HTTP 长连接，省去每拍重建 TCP 握手


def read_values(tags: list[str]) -> dict[str, float]:
    """读一拍。列表里可以直接写派生点 id：这里换成它依赖的原始点去读，再把派生值算出来放回去；顺带按 collect.physical_range 剔掉垃圾值"""
    global _ALL_TAGS
    if DERIVED.items and not _ALL_TAGS:
        try:
            _tj = json.loads((ROOT / "data/tags.json").read_text(encoding="utf-8")); _ALL_TAGS = [t["id"] for t in (_tj["data"] if isinstance(_tj, dict) else _tj)]   # collect.py 存列表 / appapi 存 {data:[...]}
        except Exception: _ALL_TAGS = [t["id"] for t in _HTTP.get(f"{BASE}/api/tags", timeout=5).json()["data"]]  # noqa: BLE001
    raw = DERIVED.expand_tags(list(tags), _ALL_TAGS)
    j = _HTTP.get(f"{BASE}/api/tags/values", params=dict(tag_ids=",".join(raw)), timeout=3).json()
    out = {}
    for d in j.get("data", []):
        if d.get("quality", 192) in GOOD and d.get("value") is not None:
            out[d["id"]] = float(d["value"])
    return DERIVED.apply_row(out)


WRITE_CHUNK = 12        # 每块最多几个点位
WRITE_TRIES = 3         # 每块最多试几次
WRITE_TIMEOUT = 6.0     # 单次请求超时（s）


def write_values(u: dict[str, float]) -> None:
    """唯一的写入点。POST /api/tags/write {"tags":[{"id","value"}]} —— 网关前端就是这么写的

    11/24 18:0x：一次写 48 键实测 4.04 s，而这里原来是 timeout=3 → **安全壳回退每次必超时**
    （15:33 / 16:50 / 18:02 三次 + 助手兜底一次，全是 ReadTimeout，回退等于空的）。
    改成：分块（≤12 键/次）+ 每块最多 3 次重试 + 单次 6 s。
    某一块彻底失败时**继续写后面的块**，最后汇总抛错——绝不因为一块失败而丢掉其余执行器。
    """
    items = [{"id": t, "value": round(float(v), 3)} for t, v in u.items()]
    failed: list[str] = []
    for i in range(0, len(items), WRITE_CHUNK):
        chunk = items[i:i + WRITE_CHUNK]
        err = None
        for k in range(WRITE_TRIES):
            try:
                r = _HTTP.post(f"{BASE}/api/tags/write", json={"tags": chunk}, timeout=WRITE_TIMEOUT)
                j = r.json()
                if r.ok and j.get("success"):
                    err = None
                    break
                err = RuntimeError(f"HTTP {r.status_code}: {j.get('message', r.text[:120])}")
            except Exception as e:  # noqa: BLE001
                err = e
            time.sleep(0.2 * (k + 1))
        if err is not None:
            failed.extend(x["id"] for x in chunk)
            print(f"  ⚠️ 写入块失败（{len(chunk)} 键，{WRITE_TRIES} 次）：{err}")
    if failed:
        raise RuntimeError(f"{len(failed)} 个点位写入失败：{failed[:6]}{'…' if len(failed) > 6 else ''}")


def write_state(**kw) -> None:
    try:
        STATE_FILE.write_text(json.dumps(kw, ensure_ascii=False, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else str(o)), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


# ---------- 设定值文件 ----------
def load_setpoints(plant: Plant) -> dict[str, float | None]:
    if not SP_FILE.exists():
        return {}
    raw = json.loads(SP_FILE.read_text(encoding="utf-8"))
    sp = {}
    for k, v in raw.items():
        if k not in plant.out_tags:
            print(f"  ⚠️ setpoints.json 里的 {k} 不是模型的输出（模型只知道 {[plant.names.get(t, t) for t in plant.out_tags]}），忽略。"
                  f"要控它：config.yaml sim.outputs 加上 → 重新采集/建模。")
            continue
        sp[k] = None if v is None else float(v)
    return sp


def load_schedule() -> dict:
    try:
        return json.loads(SCHED_FILE.read_text(encoding="utf-8")) if SCHED_FILE.exists() else {}
    except Exception:  # noqa: BLE001
        return {}


def advance_schedule(sp: dict, plant: Plant) -> tuple[dict, str | None]:
    """序列到点就切到下一步：把该步的目标写进 setpoints.json（loop 主循环会像人工改一样热加载）。返回 (sp, 提示)"""
    sc = load_schedule(); steps = sc.get("steps") or []
    if not steps or sc.get("done"): return sp, None
    i = int(sc.get("i", -1)); now = time.time()
    if i >= 0 and now - float(sc.get("started", now)) < float(steps[i].get("hold_s", 0)):
        return sp, None                                   # 当前步还没保持够
    if i + 1 >= len(steps):
        sc["done"] = True; SCHED_FILE.write_text(json.dumps(sc, ensure_ascii=False, indent=1), encoding="utf-8")
        return sp, "序列全部完成，保持最后一步的目标"
    i += 1; st = steps[i]
    new = dict(sp)
    for k, v in (st.get("sp") or {}).items():
        if k in plant.out_tags: new[k] = None if v is None else float(v)
    sc["i"] = i; sc["started"] = now
    SCHED_FILE.write_text(json.dumps(sc, ensure_ascii=False, indent=1), encoding="utf-8")
    save_setpoints(new)
    return new, f"序列第 {i + 1}/{len(steps)} 步 → {', '.join(f'{plant.names[t]}={v}' for t, v in new.items())}，保持 {st.get('hold_s', 0):.0f} s"


def save_setpoints(sp: dict) -> None:
    SP_FILE.write_text(json.dumps(sp, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- 控制器 ----------
R_MULT = 1.0     # 动作稳重系数：MPC 的 R 乘这个数（2 = 动作更温和，相当于 PID 增益 5 折）；PID 的 kp/ki 除以它


def load_model_cfg(plant: Plant, qd: dict) -> tuple[dict, dict | None]:
    """A4：config analysis.observer.load → MPC 的 (load_model, aux_meas)。负载随机游走方差 q 按 q_ratio 从 ΔP 的输出扰动 qd 折算
    （q_ratio = 负载在 ΔP 上造成的变化 ÷ ΔP 自身的扰动，按方差比；与 analysis/a4_sim.py 的 f_q 同一口径）。
    signal：dp = ΔP 当提前量（9/28 上台）；p15p16 = 气相集管上下压差当提前量（观测器里 ΔP 不再推负载）；both = 两个一起。
    P15−P16 只进观测器（aux_meas），不是被控量；ETV1 / 泵对它的影响按实测扣掉（analysis/load_signal_screen.py、aux_load_sim.py）"""
    sig_mode = OBS_LOAD.get("signal", "dp"); pc = dict(OBS_LOAD.get("p15p16") or {})
    m = json.loads((ROOT / (OBS_LOAD["model"] if sig_mode == "dp" else pc["model"])).read_text(encoding="utf-8"))
    dp = min(m["gain"], key=lambda t: (float(m["delay_s"][t]), float(m["tau_s"][t])))    # ΔP = 最先反应的 CV（滞后最短），负载单位按它的"等效 kPa"
    k = plant.out_tags.index(dp)
    gain = {**m["gain"], dp: float(m["gain"][dp]) * (sig_mode != "p15p16")}             # p15p16 模式：ΔP 不再推负载（跳了归 d，和 A4 关时一样）
    q_ratio = float(OBS_LOAD.get("q_ratio", 3) if sig_mode == "dp" else pc.get("q_ratio", 1))
    q = q_ratio * qd[dp] * plant.ys[k] ** 2 / float(m["gain"][dp]) ** 2
    lm = {"gain": gain, "delay_s": m["delay_s"], "tau_s": m["tau_s"], "q": q, "leak_s": float(OBS_LOAD.get("leak_s", 600))}
    ax = m.get("aux") if sig_mode != "dp" else None
    am = {"tags": [ax["tag"]], "gain": {ax["tag"]: float(ax["gain"])}, "r": {ax["tag"]: float(pc.get("noise_sd", ax["noise_sd"])) ** 2},   # config 可覆盖：9/29 真台 P15−P16 晃得比 9/24 标定大
          "qb": {ax["tag"]: float(pc.get("qb", 1e-5))}, "u_gain": {ax["tag"]: dict(ax.get("u_gain") or {})}, } if ax else None
    return lm, am


def apply_switches(sw: dict, etv1: str | None) -> str:
    """按开关重设控制器用的全局设置（启动时按命令行，运行中按 dispatch/switch.json）；值为 None / "config" = 按 config。
    每次都从启动时的 config 原样出发再套开关，所以"关掉"就是回到 config。返回一句说明。"""
    global CTRL_JSON
    for dst, src in ((A7, BASE_SW["a7"]), (M2, BASE_SW["m2"]), (OBS_LOAD, BASE_SW["obs"]), (MPC_RATE, BASE_SW["rate"]), (MPC_R, BASE_SW["r"]), (F4CON, BASE_SW["f4"])):
        dst.clear(); dst.update(copy.deepcopy(src))
    CTRL_JSON = BASE_SW["ctrl"]
    on = lambda k: None if sw.get(k) in (None, "config") else sw[k] == "on"           # noqa: E731
    if on("a4") is not None: OBS_LOAD["enabled"] = on("a4")
    if sw.get("a4_signal") not in (None, "config"): OBS_LOAD["signal"] = sw["a4_signal"]
    if on("a7") is not None: A7["enabled"] = on("a7")
    if A7.get("enabled"): CTRL_JSON = ROOT / A7["ctrl_model"]; OBS_LOAD["model"] = A7["load_model"]   # 只换两个文件，其余全照旧
    if on("m2") is not None: M2["enabled"] = on("m2")
    if M2.get("enabled"):                                                                      # 只换控制器模型文件 + ETV1 动作惩罚（新曲线下 1 % 开度在模型里"更便宜"，R 要放大）
        CTRL_JSON = ROOT / M2["ctrl_model"]
        if A7.get("enabled") and A7.get("m2_ctrl_model"):                                      # 10/13：A7 在 M2 上重推的那套（模型滞后 20 s + K + R），和 M2 配套
            CTRL_JSON = ROOT / A7["m2_ctrl_model"]; OBS_LOAD["model"] = A7["m2_load_model"]
    if etv1 is not None:
        if sw.get("etv1_rate") is not None: MPC_RATE[etv1] = float(sw["etv1_rate"])
        if M2.get("enabled") and M2.get("r_etv1") is not None: MPC_R[etv1] = float(M2["r_etv1"])
        if M2.get("enabled") and A7.get("enabled") and A7.get("m2_r_etv1") is not None: MPC_R[etv1] = float(A7["m2_r_etv1"])
        if sw.get("r_etv1") is not None: MPC_R[etv1] = float(sw["r_etv1"])
    if on("f4_con") is not None: F4CON["enabled"] = on("f4_con")
    yn = lambda b: "开" if b else "关"                                                        # noqa: E731
    return (f"A7 {yn(A7.get('enabled'))} · M2 {yn(M2.get('enabled'))} · A4 {yn(OBS_LOAD.get('enabled'))} · ETV1 限速 {MPC_RATE.get(etv1, '—')} %/s · "
            f"ETV1 惩罚 {MPC_R.get(etv1, '—')} · C1③ {yn(F4CON.get('enabled'))}")


def resume_files() -> list:
    """D2 ①：存盘指纹看哪些模型文件（控制器模型 + A4 开着时的负载模型）"""
    return [ROOT / CTRL_JSON if not Path(CTRL_JSON).is_absolute() else CTRL_JSON] + ([ROOT / OBS_LOAD["model"]] if OBS_LOAD.get("enabled") and OBS_LOAD.get("model") else ["A4 关"])


def make_controller(kind: str, plant: Plant, sp: dict, u_now: dict, y_now: dict, leash: dict | None = None):
    """返回 (ctrl(y, sp, u_act) -> u_want, 描述)。设定值为 None 的 CV 权重 0（真浮动）。"""
    if kind == "mpcv2":
        return make_controller_v2(plant, sp, u_now, y_now)
    if kind == "mpcv3":
        return make_controller_v3(plant, sp, u_now, y_now)
    tuned = ROOT / f"reports/tune_{kind}.json"
    params = json.loads(tuned.read_text(encoding="utf-8"))["params"] if tuned.exists() else {}
    active = [t for t in plant.out_tags if sp.get(t) is not None]
    if kind == "mpc":
        w = CFG["sim"]["reward"]["cv_weights"]
        Q = {t: (w.get(t, 1.0) * params.get(f"q_{t}", 1.0) if t in active else 0.0) for t in plant.out_tags}
        qd = {t: OBS_QD.get(t, float(params.get("kf_qd", 3e-3))) for t in plant.out_tags}
        # --- 多余自由度钉住 ①：没给目标的 CV 若在 cv_range 里 → 当"范围 CV"：目标 = 范围中点，带 = 半宽，带内权重 0，出带按原 Q 拉回（E-FS 不再跑飞）
        rng = {t: CV_RANGE[t] for t in plant.out_tags if sp.get(t) is None and t in CV_RANGE}
        for t in rng: Q[t] = w.get(t, 1.0) * params.get(f"q_{t}", 1.0) * CV_RANGE_W
        zone = {t: z for t, z in CV_ZONE.items() if t in active}; zone.update({t: (hi - lo) / 2 for t, (lo, hi) in rng.items()})
        zone_q_in = {t: CV_ZONE_QIN.get(t, 0.1) for t in CV_ZONE}; zone_q_in.update({t: 0.0 for t in rng})
        sp_fill = {t: (lo + hi) / 2 for t, (lo, hi) in rng.items()}
        # --- 多余自由度钉住 ②：非主手统一挂回基准小权重，家 = 建模工作点（config mpc_hold / mpc_hold_ref 可逐个覆盖）
        u0_model = dict(zip(plant.in_tags, [float(v) for v in plant.u0_eng]))   # 开度单位（有拉直曲线的执行器 plant.u0 是新刻度）
        primary = set(PAIRING.values())
        hold = dict(MPC_HOLD)
        for t in (MVS or plant.in_tags):
            if t not in hold and t not in primary and MPC_HOLD_DEFAULT > 0: hold[t] = MPC_HOLD_DEFAULT
        hold_ref = {t: float(MPC_HOLD_REF.get(t, u0_model[t])) for t in hold if t in u0_model}
        bounds = dict(MPC_BOUNDS)                                             # 牵绳 ∩ 建模范围 → 当约束交给 MPC（它知道绳在哪，不会算出来再被裁）
        for t, (lo, hi) in (leash or {}).items():
            b = bounds.get(t, (-np.inf, np.inf)); bounds[t] = (max(float(b[0]), float(lo)), min(float(b[1]), float(hi)))
        lm, am = load_model_cfg(plant, qd) if OBS_LOAD.get("enabled") else (None, None)
        mpc = MPC.from_plant_json(CTRL_JSON, Np=int(params.get("Np", 30)), Nc=int(params.get("Nc", 8)), Q=Q,
                                  R={t: MPC_R.get(t, params.get("r", 0.1)) * R_MULT for t in plant.in_tags}, kf_qd=qd, mvs=MVS or None,
                                  rate_override=MPC_RATE or None, bounds_override=bounds or None,
                                  hold=hold or None, hold_ref=hold_ref,
                                  zone=zone or None, zone_q_in=zone_q_in, quant=MPC_QUANT or None,
                                  ref_traj=REF_TRAJ, pairing=PAIRING, load_model=lm, aux_meas=am, lo_widen=LO_WIDEN or None,
                                  y_bounds=MPC_YB or None, load_hold_pred=bool(OBS_LOAD.get("hold_in_pred", False)))
        mpc.v_max = mpc.v_max * REF_SPEED              # 参考轨迹加快（E1）
        mpc.reset(u_now, y_now)                        # y_now 里要带 AUX_TAGS（P15−P16 的当前读数 = 它的零点）

        def ctrl(y, sp_, u_act):
            mpc.sync_u(u_act)                          # 每拍从"实际位置"起算（人工/安全壳改过也不会累积偏差）
            return mpc.step(y, {**sp_, **{t: v for t, v in sp_fill.items() if sp_.get(t) is None}})
        ctrl.mpc = mpc                                 # 给主循环取 d / qd / ρ 记日志
        home = "，".join(f"{plant.names[t]}家={hold_ref[t]:g}(w{hold[t]:g})" for t in hold if t in hold_ref)
        if rng: home += ("，" if home else "") + "范围 " + " ".join(f"{plant.names[t]}∈[{lo:g},{hi:g}]" for t, (lo, hi) in rng.items())
        obs_desc = "观测器 qd " + "/".join(f"{qd[t]:g}" for t in plant.out_tags)
        zone_desc = "，区间 " + " ".join(f"{plant.names[t]}±{CV_ZONE[t]:.3g}" + (f"(带内 {CV_ZONE_QIN[t]:.0%})" if t in CV_ZONE_QIN else "") for t in active if t in CV_ZONE) if any(t in CV_ZONE for t in active) else ""
        quant_desc = "，整数档 " + " ".join(f"{plant.names[t]}:{q:g}" for t, q in mpc.quant.items()) if mpc.quant else ""
        quant_desc += f"，参考轨迹(τ自动 ×{REF_SPEED:g})" if mpc.ref_traj else "，无参考轨迹"
        quant_desc += f"，A7[{Path(CTRL_JSON).name}、{Path(OBS_LOAD.get('model', '')).name}]" if A7.get("enabled") else ""
        quant_desc += f"，M2[{Path(CTRL_JSON).name}、R_ETV1 {MPC_R.get(next((t for t, nm in plant.names.items() if nm == 'ETV1'), ''), '')}]" if M2.get("enabled") else ""
        quant_desc += (f"，A4 负载早期信号[{ {'dp': 'ΔP', 'p15p16': 'P15−P16', 'both': 'ΔP+P15−P16'}[OBS_LOAD.get('signal', 'dp')] }]" if lm else "，无 A4")
        return ctrl, f"MPC(Np={mpc.Np},Nc={mpc.Nc}，稳重×{R_MULT:g}，{obs_desc}{zone_desc}{quant_desc}{'，' + home if home else ''}，动 {[plant.names[t] for t in (MVS or plant.in_tags)]}，控 {[plant.names[t] for t in active]})"
    pids = {}
    for cv, mv in PAIRING.items():
        if cv not in active: continue
        K = plant.dc_gain()[plant.out_tags.index(cv), plant.in_tags.index(mv)]
        kp = params.get(f"kp_{cv}", 0.5 / (abs(K) + 1e-9)) / R_MULT; ki = params.get(f"ki_{cv}", kp / 30) / R_MULT
        pid = PID(kp, ki, params.get(f"kd_{cv}", 0), Ts=plant.Ts, u_min=plant.act[mv].lo, u_max=plant.act[mv].hi, direct=K > 0, tau_d=2 * plant.Ts)
        pid.reset(u0=u_now[mv], y0=y_now[cv]); pids[cv] = (mv, pid)

    def ctrl(y, sp_, u_act):
        u = dict(u_act)
        for cv, (mv, pid) in pids.items():
            pid.track(u_act[mv]); u[mv] = pid.step(sp_[cv], y[cv])
        return u
    return ctrl, f"PID×{len(pids)}（{'；'.join(f'{plant.names[cv]}←{plant.names[mv]}' for cv, (mv, _) in pids.items())}）"


class _NullDrift:
    """V2 暂不接漂移监视（它按 V1 模型建的）"""
    def reset(self, *a): pass
    def step(self, *a): pass
    def summary(self): return []
    def report_md(self): return []


def load_v2_plant() -> Plant:
    """V2 控制器模型当"平台模型"用（只取点位名、执行器范围；sim/ctrl_v2_1104.json 没有传感器段，补空）"""
    d = json.loads(V2_JSON.read_text(encoding="utf-8"))
    from sim.plant import Actuator as _Act
    acts = {t: _Act(lo=float(a["lo"]), hi=float(a["hi"])) for t, a in d["actuators"].items()}
    return Plant(d["A"], d["B"], d["C"], d["D"], d["Ts"], d["in_tags"], d["out_tags"], d["u0"], d["us"], d["y0"], d["ys"], acts, {}, d.get("names"), 0, None)


def make_controller_v2(plant: Plant, sp: dict, u_now: dict, y_now: dict):
    """V2：MPCv2 + 11/05 假台参数；冷却水阀力度每拍由主循环 set_heat；执行器范围 = config mpc_bounds（安全壳另外再管）"""
    bounds = {t: b for t, b in MPC_BOUNDS.items() if t in plant.in_tags}
    mpc = V2.MPCv2.build(mvs=list(V2_MVS), bounds_override=bounds or None, lo_widen=LO_WIDEN or None, **V2.V2_DEFAULTS)
    mpc.set_heat(V2.K_ETV * float(y_now.get("_heat", 20.0)))
    mpc.reset(u_now, {t: v for t, v in y_now.items() if t in plant.out_tags})

    def ctrl(y, sp_, u_act):
        mpc.sync_u(u_act)
        return mpc.step(y, {t: v for t, v in sp_.items() if v is not None})
    ctrl.mpc = mpc
    return ctrl, (f"MPC-V2(Np={mpc.Np}，托盘压差权重 {V2.V2_DEFAULTS['Q'][V2.DP]:g} / 回液压力 {V2.V2_DEFAULTS['Q'][V2.PS5]:g}，±2 区间，"
                  f"冷却水阀力度 ×{V2.K_ETV:g}、热量 {V2.HEAT_WIN} s 平均，旁通阀重罚 {V2.V2_DEFAULTS['hold'][V2.EEV2]:g}，动 {[plant.names.get(t, t) for t in V2_MVS]})")


V3_IN = (V3.PUMP, V3.EEV2, V3.ETV1, V3.T9, V3.EEV3)                       # 网关上读得到的输入（控制器模型里的"冷却水流量列"由冷却水阀开度算，不读）
V3_OUT = (V3.DP, V3.TS6, V3.TS8, V3.P7, V3.SC, V3.P4)
V3_NAMES = {V3.PUMP: "Pump2（主泵）", V3.EEV2: "EEV2（旁通阀）", V3.ETV1: "ETV1（冷却水阀）", V3.T9: "T9（冷却水进水温度）", V3.EEV3: "EEV3",
            V3.DP: "压差 P3−P4", V3.TS6: "TS6（板换后液温）", V3.TS8: "TS8（泵前液温）", V3.P7: "P7（储液罐压力）", V3.SC: "过冷度", V3.P4: "P4（回液压力）"}


class _V3Plant:
    """V3 当"平台模型"用时只需要点位名、名字和拍长（主循环、预检、日志只用这些）"""
    Ts = 1.0

    def __init__(self):
        self.in_tags, self.out_tags, self.names = list(V3_IN), list(V3_OUT), dict(V3_NAMES)


def v3_tset() -> float:
    """Tset 从 setpoints_v3.json 的 "tset" 读（没有 = V3_DEFAULTS 的 27）"""
    try: return float(json.loads(SP_FILE.read_text(encoding="utf-8")).get("tset", V3.V3_DEFAULTS["tset"]))
    except Exception: return float(V3.V3_DEFAULTS["tset"])  # noqa: BLE001


def v3_dp_sp() -> float:
    """11/13：压差设定从 setpoints_v3.json 的 "dp_sp" 读（没有 = V3_DEFAULTS 的 206）；给 X1（换设定）在运行中改压差目标用，默认不变"""
    try: return float(json.loads(SP_FILE.read_text(encoding="utf-8")).get("dp_sp", V3.V3_DEFAULTS["dp_sp"]))
    except Exception: return float(V3.V3_DEFAULTS["dp_sp"])  # noqa: BLE001


def tset_warn(ts: float, t9: float | None) -> list[str]:
    """11/08 你定：Tset 设得不合理就提醒（只打印，不改控制）。依据：11/08 离线 Tset 29（19.2 kW、T9 25）P7 到 169；
    11/06 补拉：36 kW 冷却水阀全开时 TS6 比 T9 高 1.1–1.4 K，控制器内部守 Tset + 2.5 − 0.5"""
    w = []
    if ts > 28.0: w.append(f"Tset {ts:g} > 28：P7（储液罐压力）可能超 166（离线 Tset 29 时到 169），控制器会为守 P7 让温度出带")
    if t9 is not None and t9 + 1.4 > ts + 2.0: w.append(f"Tset {ts:g}：TS6（板换后液温）内部上限 {ts + 2.0:g} ℃，冷却水 T9 {t9:.1f} ℃ 时满载阀全开 TS6 约 {t9 + 1.1:.1f}–{t9 + 1.4:.1f}，可能守不住")
    if ts < 22.0 or ts > 32.0: w.append(f"Tset {ts:g} 超出本台用过的范围（22–32 ℃），模型没验证过")
    return w


def make_controller_v3(plant, sp: dict, u_now: dict, y_now: dict):
    """V3：MPCv3 + V3_DEFAULTS（和离线闭环 analysis/v3_closedloop_1106.py 同一套参数、同一种喂法）"""
    env_over = json.loads(os.environ.get("PLATFORM_V3_OVER") or "{}")                # 11/09：离线 A/B 用的参数覆盖（JSON，同 V3_DEFAULTS 的键）；真台不设 = 默认
    _mdl = env_over.get("model") or V3.V3_MODEL                                     # 11/18：模型改成 V3_MODEL 默认后 env 里不再写 "model"，横幅必须直接打实际加载的文件（否则只能 ps -Eww 去翻环境变量）
    print(f"  模型：{Path(_mdl).name}（{_mdl}，{'env 覆盖' if env_over.get('model') else 'V3_MODEL 默认'}）", flush=True)
    if env_over: print(f"  ⚠️ V3 参数覆盖（PLATFORM_V3_OVER）：{list(env_over)}")
    over = dict(env_over)
    if MPC_BOUNDS: over.setdefault("bounds_override", MPC_BOUNDS)                  # 11/27：V3 的工程上下限走 config.analysis.mpc_bounds（原来这条路径完全没接，
                                                                                  #   只靠 mpc_v3 内部的硬编码下限；config 的 ETV1 上限 85 一直是空操作）。
                                                                                  #   显式给 over["bounds_override"] 时以 env 为准，方便 A/B。
    if MPC_YB: over.setdefault("y_bounds", MPC_YB)                                  # 11/16 V4：约束上下限走 config（analysis.mpc_y_bounds），env 优先
    if MPC_SLACK: over.setdefault("slack_w_out", MPC_SLACK)                         # 11/16 V4：越线代价分层走 config（analysis.mpc_slack）
    if MPC_DEAD: over.setdefault("move_dead", MPC_DEAD)                             # 11/26：动作死区走 config（analysis.mpc_move_dead）；{} = 用 V3_DEFAULTS（已关）
    if MPC_TS6A is not _TS6A_UNSET: over.setdefault("ts6_above", None if MPC_TS6A is None else float(MPC_TS6A))   # 11/26：TS6 上限走 config；null → MPCv3 不建 TS6 约束
    if MPC_Q:                                                                      # 11/17 V4：目标权重走 config（增量覆盖默认 Q，env 里写了就以 env 为准）
        over["Q"] = {**V3.V3_DEFAULTS["Q"], **MPC_Q, **(over.get("Q") or {})}
    if "y_bounds" in over or "slack_w_out" in over:
        print(f"  V4 约束：上下限 {over.get('y_bounds')}，越线代价 {over.get('slack_w_out')}")
    if MPC_Q:
        _q = over.get("Q") or V3.V3_DEFAULTS["Q"]
        _on = [f"{t}={v:g}" for t, v in _q.items() if float(v) > 0]
        print(f"  V4 目标：{', '.join(_on) if _on else '无（全部只做范围约束）'}")
    mpc = V3.MPCv3.build(**over)
    mpc.set_heat(float(y_now.get("_heat", 20.0)))
    mpc.reset(u_now, {t: v for t, v in y_now.items() if t in V3_OUT}); mpc.set_tset(v3_tset())
    for m in tset_warn(mpc.tset, u_now.get(V3.T9)): print("  ⚠️ " + m)

    def ctrl(y, sp_, u_act):
        ts = v3_tset()
        if abs(ts - getattr(mpc, "tset_target", mpc.tset)) > 1e-9:
            mpc.set_tset(ts); print(f"  Tset 改为 {ts:g} ℃", flush=True)
            for m in tset_warn(ts, u_act.get(V3.T9)): print("  ⚠️ " + m, flush=True)
        dsp = v3_dp_sp()                                                             # 11/13 X1：压差设定运行中可改（默认 206，不改 = 原样）
        if abs(dsp - float(mpc.P["dp_sp"])) > 1e-9:
            mpc.P["dp_sp"] = dsp
            if isinstance(sp_, dict): sp_[V3.DP] = dsp                               # 日志 / 界面里的压差设定跟着变
            print(f"  压差设定改为 {dsp:g} kPa", flush=True)
        mpc.sync_u(u_act)                                                            # 先告诉控制器上一拍实际下发的是什么（安全壳改过的、PLC 回读的），观测器按它校正——必须在 step 之前（同 V2；11/07 第一次写反了，假网关闭环 TS6 冲到 32）
        ym = mpc.meas({**{t: y[t] for t in V3_OUT}, V3.T9: u_act[V3.T9]})            # T9 一起给：冷却水温升上限每拍按 P7 / T9 更新
        return mpc.step(ym, mpc.sp())
    ctrl.mpc = mpc
    P = {**V3.V3_DEFAULTS, **{k: v for k, v in over.items() if not isinstance(v, (dict, list, tuple))}}   # 11/16：横幅打印实际生效的标量（ts6_margin / dp_floor 等可能在 env 里改过）
    _yl = over.get("y_lim")
    yb = {**(_yl if isinstance(_yl, dict) else P["y_lim"]), **(over.get("y_bounds") or {})}   # 11/18 修：env 的 y_lim 是整体替换（build 里 P.update(over)），横幅原来只读默认值 → P7 打 164 而实际 168
    _p7 = yb.get(V3.P7, (None, 164.0))[1]; _sc = yb.get(V3.SC, (3.0, None))[0]
    if _sc is None or (isinstance(_sc, (int, float)) and _sc <= -1e8): _sc = np.inf    # 11/17 + 11/25：config 写 [null,null] / arm.sh 的 y_lim 写 [-1e9,1e9] 都是"不设限"，横幅别把 -1e9 当真下界
    if _p7 is None: _p7 = np.inf
    _p7s = "P7 不设限" if not np.isfinite(_p7) else f"P7 ≤ {_p7:g}"                  # 11/26：P7 写 [null,null] 时横幅别再打 inf
    _p4 = (yb.get(V3.P4) or (None, None))[1]
    _p4s = "" if _p4 is None else f"、P4 ≤ {_p4:g}"
    if not np.isfinite(_sc):                                                         # 11/17 晚：不能只说"不设限"——cav_margin 那条带泵速补偿的 SC 底线还在
        _cavlo = (yb.get(V3.CAV) or (3.0, None))[0]                                   # 11/25：阈值可以从 y_bounds 整体覆盖，横幅要打实际值
        _scs = ("、过冷度直接项不设限（防抽空 cav_margin ≥ %g 仍在，泵速补偿 ×%g）" % (_cavlo, P["cav_k"])) if P.get("cav_k") else "、过冷度不设限（只进判分与安全壳）"
    else:
        _scs = f"、过冷度 ≥ {_sc:g}"
    _sw = over.get("slack_w_out") or {}
    _sws = "" if not _sw else "，越线代价 " + "/".join(f"{V3_NAMES.get(t, t)}={v:g}" for t, v in _sw.items())
    _ts6s = ("TS6 不做约束（config mpc_ts6_above=null）" if P.get("ts6_above") is None
             else f"TS6 ≤ Tset + {float(P['ts6_above']):g}（内部再留 {float(P['ts6_margin']):g}）")
    _q = over.get("Q") or P["Q"]                                                    # 11/17：Q 是 dict，不进上面的标量合并，得单独取
    _t8b = yb.get(V3.TS8)
    if float(_q.get(V3.TS8, 0.0)) or float(_q.get(V3.TS8_MID, 0.0)):
        _t8s = f"TS8 = Tset ± {P['ts8_band']:g}"
    elif _t8b and np.isfinite(_t8b[1]):
        _t8s = f"TS8 {_t8b[0]:g}–{_t8b[1]:g} ℃ 只判越界"
    else:
        _t8s = "TS8 不设约束（只记录）"
    return ctrl, (f"MPC-V3(模型 {Path(_mdl).name}，求解器 {mpc._solver}，Np={P['Np']}，压差 {P['dp_sp']:g} ± {P['dp_band']:g}、下限 {P['dp_floor']:g}，{_t8s}，"
                  f"{_ts6s}，{_p7s}{_p4s}{_scs}、防抽空 ×{P['cav_k']:g}{_sws}，热量 60 s 平均，动 {[V3_NAMES[t] for t in V2_MVS]})")


# ---------- 启动前检查 ----------
def preflight(plant: Plant, env: SafetyEnvelope, mvs: list[str], mode: str) -> dict[str, float]:
    print("启动前检查：")
    fails = []
    tags = plant.out_tags + AUX_TAGS + plant.in_tags + list(env.monitored) + list(MODE_TAGS) + [t for t in [DRY_HB] if t]
    tags += [t for il in env.interlocks for t in (il["when"][0], il["cond"][0]) if t and t not in tags]   # 11/25：联锁条件点也要读
    try:
        d = read_values(tags)
        print(f"  ✓ 网关可读，{len(d)}/{len(tags)} 个点位有好数据")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"  ✗ 网关读不到：{e}")
    miss = [t for t in plant.out_tags + AUX_TAGS + mvs + list(env.monitored) if t not in d]
    if miss: fails.append(f"缺关键点位 {miss}")
    if AUTO:
        try:
            runs = requests.get(f"{AUTO}/api/local/runs", timeout=5).json()["data"]
            st = runs[0]["status"] if runs else "none"
            if st in ("running", "paused"): fails.append(f"自动化（{AUTO}）正在跑（{st}）——两个写入者会打架")
            else: print(f"  ✓ 自动化空闲（最近任务 {st}）")
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠️ 自动化状态读不到（{e}），请自己确认它没在跑")
    bad_mode = {n: d.get(t) for t, n in MODE_TAGS.items() if d.get(t, 0) != 0}
    if bad_mode: fails.append(f"控制模式点位不为 0：{bad_mode}")
    else: print("  ✓ 三个控制模式点位都是 0（PLC 内置闭环没开）")
    j = requests.get(f"{BASE}/api/tags", timeout=5).json(); meta = {t["id"]: t for t in (j["data"] if isinstance(j, dict) else j)}
    ro = [t for t in mvs if meta.get(t, {}).get("readOnly", True)]
    nw = [t for t in mvs if t not in env.writable]
    if ro: fails.append(f"网关标记为只读：{ro}")
    if nw: fails.append(f"不在 safety.yaml 可写白名单：{nw}")
    if not ro and not nw: print(f"  ✓ 要写的 {[plant.names[t] for t in mvs]} 网关可写、在安全白名单内")
    if not env.monitored: fails.append("safety.yaml 没有监视点，没有压力/液位保护")
    else: print(f"  ✓ 安全壳：监视 {len(env.monitored)} 点，联锁 {len(env.interlocks)} 条，急停停泵 {env.estop_pumps}")
    if MAIN_PUMP and d.get(MAIN_PUMP, 0) < 5: print(f"  ⚠️ {plant.names.get(MAIN_PUMP, MAIN_PUMP)} 只有 {d.get(MAIN_PUMP)}——泵没开？没流量就没东西可控")
    _dpv = d.get(V3.DP)                                                          # 11/25：压差起机门槛（dp 太低时起闭环，MPC 只能升泵抬 dp，泵压会把 P4 一起顶穿）
    if _dpv is None:
        _p3, _p4 = d.get("cdu_s7_p_3"), d.get("cdu_s7_p_4")
        _dpv = None if (_p3 is None or _p4 is None) else float(_p3) - float(_p4)
    if _dpv is None:
        print("  ⚠️ 压差读不到，跳过起机门槛（dp ≥ 190）")
    elif _dpv < 190.0:
        fails.append(f"压差 {_dpv:.1f} < 190：起闭环后 MPC 只有升泵这一个手段抬压差，而泵压会把 P4 一起顶穿"
                     f"（11/25 18:26 实测：dp 131 起机，8 s 内泵 45→70、P4 152→183，QP 全程无解）。"
                     f"先手动升泵把 dp 垫到 ≥190（0 kW 时泵别过 58，会失速）再起。")
    else:
        print(f"  ✓ 压差 {_dpv:.1f} ≥ 190（起机门槛）")
    if HEATER.get("tag"):
        try:
            ht = read_values([HEATER["tag"]]).get(HEATER["tag"])
            if ht is not None and ht < float(HEATER.get("min_c", 45)): fails.append(f"加热器进水 {ht:.1f} ℃ < {HEATER.get('min_c', 45)} ℃：加热器没开 / 还没热")
            else: print(f"  ✓ 加热器进水 {ht:.1f} ℃")
        except Exception: pass  # noqa: BLE001
    if DRY_TAG:
        dv = d.get(DRY_TAG)
        if dv is None or not (0 <= dv <= 1): fails.append(f"干度值 {dv} 无效（要在 0~1）")
        else: print(f"  ✓ 干度 {dv:.3f} 在 0~1；心跳 {d.get(DRY_HB)}")
    print("  当前：" + "  ".join(f"{plant.names[t]} {d[t]:.2f}" for t in plant.in_tags if t in d))
    print("  被控量：" + "  ".join(f"{plant.names[t]} {d[t]:.3f}" for t in plant.out_tags if t in d))
    if fails:
        for f in fails: print("  ✗", f)
        raise SystemExit("启动前检查没过，不启动。")
    if mode == "arm":
        print(f"\n⚠️ 即将真实写入 {[plant.names[t] for t in mvs]}。请确认现场有人、加热器已重启、你盯着 SCADA。")
        if input(f"输入「{ARM_WORD}」继续（其他任何输入 = 取消）：").strip() != ARM_WORD:
            raise SystemExit("已取消。")
    return d


# ---------- 回写测试 ----------
def echo_test(plant: Plant, mvs: list[str]) -> None:
    d = read_values(mvs)
    u = {t: d[t] for t in mvs}
    print("回写测试：把当前值原样写回 → " + "  ".join(f"{plant.names[t]}={v:.2f}" for t, v in u.items()))
    if input("输入 y 执行（其他 = 取消）：").strip().lower() != "y":
        raise SystemExit("已取消。")
    write_values(u); print("  已写，2 s 后读回…"); time.sleep(2)
    d2 = read_values(mvs)
    ok = all(abs(d2.get(t, np.nan) - v) < 0.05 for t, v in u.items())
    for t, v in u.items(): print(f"  {plant.names[t]}: 写 {v:.2f} → 读回 {d2.get(t, float('nan')):.2f}")
    print("  ✓ 写通路正常（写进去、读回来一致、没被覆盖）" if ok else "  ✗ 读回不一致：PLC 没接受或被 SCADA/235 覆盖，先查这个再闭环")
    write_state(running=False, mode="echo", gateway=BASE, ctrl="回写测试", t=time.strftime("%H:%M:%S"), names=plant.names, mvs=mvs,
                why="回写测试 ✓ 通过，可以上 ③ 闭环" if ok else "回写测试 ✗ 读回不一致")


# ---------- 主循环 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry", "echo", "arm"], default="dry")
    ap.add_argument("--ctrl", choices=["mpc", "pid", "mpcv2", "mpcv3"], default="mpc", help="mpcv2 = V2 控制器（托盘压差 190 + 回液压力跟 T9，11/05）；mpcv3 = V3（保护 > 压差 P3−P4 206 > TS8 温度，11/07）")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--leash", type=float, default=0, help="新台子第一次闭环的保险绳：执行器离启动值最多 ±这么多（Hz 或百分点）。0 = 不用（默认）；平时靠 mpc_bounds 建模范围")
    ap.add_argument("--r-mult", type=float, default=1.0, help="动作稳重系数：MPC 的 R 乘它 / PID 增益除它；第一次闭环建议 2")
    ap.add_argument("--sp", nargs="*", default=[], help="写入 setpoints.json 再启动，如 econtrol_fs_1=2.8 tag_1785738730448=0.3")
    ap.add_argument("--ref", choices=["config", "on", "off"], default="config", help="参考轨迹：config 按 config analysis.ref_traj；on/off 强制开关（上机 A/B 对比用）")
    ap.add_argument("--ref-speed", type=float, default=None, help="参考轨迹加快倍数：不填按 config analysis.ref_traj_speed；1 = 9/28 上台版")
    ap.add_argument("--a4", choices=["config", "on", "off"], default="config", help="A4 负载早期信号：config 按 config analysis.observer.load.enabled；on/off 强制开关（上机 A/B 对比用）")
    ap.add_argument("--m2", choices=["config", "on", "off"], default="config", help="M2（10/11）：新 ETV1 曲线模型 + ETV1 动作惩罚 18（config analysis.m2）；on/off 强制开关（上台 ABAB 用）")
    ap.add_argument("--f4-con", choices=["config", "on", "off"], default="config", help="C1 ③（10/14）：ETV1 下限改成 F4 ≥ f4_min 每拍换算（config analysis.etv1_f4_min）；on/off 强制开关")
    ap.add_argument("--resume", choices=["config", "on", "off"], default="config", help="D2 ①（10/15）：重起时观测器接着上次存盘、用网关历史补看停着那段（config analysis.resume）；on/off 强制开关")
    ap.add_argument("--a7", choices=["config", "on", "off"], default="config", help="A7（10/8）：K 0.30 + 模型里阀门滞后 20 s（config analysis.a7）；on/off 强制开关（上机 A/B 对比用）")
    ap.add_argument("--etv1-rate", type=float, default=None, help="ETV1 每秒限速 %%/s 临时覆盖（A5 上台 A/B：0.3 = 现在、1 = 候选）；不填按 config analysis.mpc_rate")
    ap.add_argument("--r-etv1", type=float, default=None, help="ETV1 动作惩罚临时覆盖（A8 可选组：3 = 现在、6）；不填按 config analysis.mpc_r")
    ap.add_argument("--etv1-min", type=float, default=None, help="临时覆盖 ETV1 下限 %%（平时改 config analysis.mpc_bounds 一处即可，页面照常启动；10/11 R3）")
    ap.add_argument("--heat-floor", choices=["config", "on", "off"], default="config", help="11/09 晚：冷却水阀下限加\"冷却水至少带得走当前热量\"（config analysis.etv1_heat_floor）")
    ap.add_argument("--heat-est", choices=["config", "on", "off"], default="config", help="11/10 晚：热量 = 冷却水带走热量 + 储液罐 / 冷凝侧存热（C × 饱和温度(P7) 升温速度），同一个值喂控制器阀刻度和带热下限；on = 221 kJ/K、30 s 窗，off = 原样（60 s 平均）")
    ap.add_argument("--heat-est-win", type=int, default=None, help="11/10 晚：热量估计窗口秒数临时覆盖（on 默认 30；10 = 降载时带热下限约 10 s 降下来）")
    ap.add_argument("--hf-store", type=float, default=None, help="11/10：带热下限储热项系数 kJ/K（0 = 关；候选 170）；不填按 config etv1_heat_floor.c_store_kj_k")
    ap.add_argument("--f4con-min", type=float, default=None, help="11/09 晚：临时覆盖 C1 ③ 的 f4_min（m³/h，控制器按它换算冷却水阀下限）；不填按 config analysis.etv1_f4_min")
    ap.add_argument("--f4-min", type=float, default=None, help="C1 上台临时覆盖安全壳 F4 下限 m³/h（默认按 safety.yaml 的 1.8）")
    ap.add_argument("--a4-signal", choices=["config", "dp", "p15p16", "both"], default="config", help="A4 用哪个信号当提前量：dp = ΔP（9/28 上台）/ p15p16 = 气相集管上下压差 / both；config 按 analysis.observer.load.signal")
    a = ap.parse_args()

    global R_MULT, REF_TRAJ, REF_SPEED, AUX_TAGS, CTRL_JSON; R_MULT = float(a.r_mult); stamp = time.strftime("%Y%m%d_%H%M%S")
    if a.ref != "config": REF_TRAJ = a.ref == "on"
    if a.ref_speed is not None: REF_SPEED = float(a.ref_speed)
    BASE_SW.update(a7=copy.deepcopy(A7), m2=copy.deepcopy(M2), obs=copy.deepcopy(OBS_LOAD), rate=dict(MPC_RATE), r=dict(MPC_R), f4=dict(F4CON), ctrl=CTRL_JSON)
    cli_sw = dict(a7=a.a7, m2=a.m2, a4=a.a4, a4_signal=a.a4_signal, etv1_rate=a.etv1_rate, r_etv1=a.r_etv1, f4_con=a.f4_con)   # 启动时的开关；运行中 switch.json 在它上面覆盖
    etv1 = next((t for t, nm in Plant.load(PLANT_JSON).names.items() if nm == "ETV1"), None)
    sw_desc = apply_switches(cli_sw, etv1); cur_sw = dict(cli_sw)
    AUX_TAGS = ([json.loads((ROOT / OBS_LOAD["p15p16"]["model"]).read_text(encoding="utf-8"))["aux"]["tag"]]
                if a.ctrl == "mpc" and OBS_LOAD.get("enabled") and OBS_LOAD.get("signal", "dp") != "dp" else [])
    v3 = a.ctrl == "mpcv3"
    v2 = a.ctrl == "mpcv2" or v3                                                           # V3 走 V2 那条路（不接 V1 的存盘 / 漂移监视 / 可达性），只在控制器、设定值、热量喂法上分开
    plant = _V3Plant() if v3 else (load_v2_plant() if v2 else Plant.load(PLANT_JSON))
    if v2:
        global SP_FILE
        SP_FILE = ROOT / ("dispatch/setpoints_v3.json" if v3 else "dispatch/setpoints_v2.json"); RESUME["enabled"] = False; MPC_RATE.clear()   # 设定值单独一个文件；不接 V1 存盘；限速只用安全壳
        if not SP_FILE.exists(): SP_FILE.write_text(json.dumps({"tset": V3.V3_DEFAULTS["tset"]} if v3 else {V2.DP: 190.0}, ensure_ascii=False), encoding="utf-8")
    if v3:                                                                          # 11/09 用户同意：V3 也用 C1 ③（冷却水阀下限按 F4 ≥ f4_min 每拍换算）——11/09 冷却水 16 ℃、19.2 kW 时阀关到 20 % F4 只有 0.89 < 安全壳 0.9，回退停闭环
        if a.f4_con == "config": F4CON["enabled"] = bool(F4CON.get("enabled", True))
        print(f"  V3：A7 / M2 / A4 这些 V1 时代的开关都不用；C1 ③（冷却水阀下限按 F4 ≥ {F4CON.get('f4_min', 1.0)} 每拍换算）{'开' if F4CON.get('enabled') else '关'}")
    else: print(f"  开关：{sw_desc}")
    if a.etv1_rate is not None or a.r_etv1 is not None: print(f"  ETV1 临时覆盖：限速 {MPC_RATE.get(etv1)} %/s、动作惩罚 {MPC_R.get(etv1)}")
    env = SafetyEnvelope(Path(os.environ.get("PLATFORM_SAFETY") or ROOT / "safety/safety.yaml")); env.dry_run = (a.mode != "arm")   # 11/09 晚：PLATFORM_SAFETY 只给离线假台用（如 ETV1 下限 10 % 的回归）；真台不设 = safety/safety.yaml
    if os.environ.get("PLATFORM_SAFETY"): print(f"  ⚠️ 离线安全配置：{os.environ['PLATFORM_SAFETY']}")
    if a.f4con_min is not None: F4CON["f4_min"] = float(a.f4con_min)
    if a.heat_floor != "config": HFLOOR["enabled"] = a.heat_floor == "on"
    if a.hf_store is not None: HFLOOR["c_store_kj_k"] = float(a.hf_store)
    if a.heat_est != "config": HEST.update(c_cond_kj_k=221.0, win_s=30) if a.heat_est == "on" else HEST.update(c_cond_kj_k=0.0, win_s=V2.HEAT_WIN)
    if a.heat_est_win is not None: HEST["win_s"] = int(a.heat_est_win)
    if v3: print(f"  热量估计：冷却水带走热量 {int(HEST.get('win_s', V2.HEAT_WIN))} s 平均 + {float(HEST.get('c_cond_kj_k', 0.0)):g} kJ/K × 饱和温度(P7) 升温速度（0 = 原样）")
    if HFLOOR.get("enabled"): print(f"  带热下限储热项：C = {HFLOOR.get('c_store_kj_k', 0.0)} kJ/K × TS8 升温速度（{HFLOOR.get('store_win_s', 60)} s 斜率）")
    global HF_TC
    from health import refrig as _rf; from analysis.derived import DerivedSet as _DS; _ds = _DS.load()
    HF_TC = float(_rf.tsat(float(HFLOOR.get("p7_max", 160.0)), _ds.fluid, _ds.gauge))
    if HFLOOR.get("enabled"): print(f"  带热下限：冷却水 F4 ≥ 热量 /（1.161 ×（{HF_TC:.1f} − T9））（冷凝温度上限按 P7 {HFLOOR.get('p7_max', 160.0)} kPa）")
    if a.etv1_min is not None: MPC_BOUNDS[etv1] = (float(a.etv1_min), MPC_BOUNDS.get(etv1, (0, 100))[1])   # 临时覆盖（上台 A/B 用）
    for t, (lo, _) in MPC_BOUNDS.items():                                                      # R3（10/11）：控制下限只认 mpc_bounds 一处，模型执行器范围跟着放宽；安全壳（safety.yaml）是外边界、不跟着动
        if t not in plant.in_tags: continue
        LO_WIDEN[t] = float(lo); s_lo = (env.writable.get(t) or {}).get("min")
        if s_lo is not None and float(lo) < float(s_lo):
            print(f"  ⚠ {plant.names.get(t, t)} 控制下限 {lo:g} 低于安全壳下限 {s_lo:g}（safety.yaml），实际到 {s_lo:g} 为止；要再往下放，请在「安全设置」里改")
    if a.f4_min is not None: env.monitored["cdu_s7_flow_4"]["min"] = float(a.f4_min)
    if a.etv1_min is not None or a.f4_min is not None: print(f"  临时覆盖：ETV1 下限 {MPC_BOUNDS.get(etv1)}、安全壳 F4 下限 {env.monitored['cdu_s7_flow_4'].get('min')}")
    mvs = list(V2_MVS) if v2 else (MVS if a.ctrl == "mpc" and MVS else [PAIRING[cv] for cv in PAIRING if cv in plant.out_tags])
    mvs = [t for t in mvs if t in plant.in_tags]
    if STOP_FILE.exists(): STOP_FILE.unlink()
    if SWITCH_FILE.exists(): SWITCH_FILE.unlink()                                              # 上次留下的切换文件不算
    LOG_DIR.mkdir(exist_ok=True)

    d0 = preflight(plant, env, mvs, a.mode)
    if a.mode == "echo":
        echo_test(plant, mvs); return

    # 设定值：--sp 写进文件；文件没有的 CV 默认 = 当前值（先"保持现状"，你再改文件）
    sp = {} if v3 else load_setpoints(plant)
    for kv in a.sp:
        k, v = kv.split("="); sp[k] = None if v.lower() in ("null", "none", "float") else float(v)
    for t in plant.out_tags:
        if t not in sp: sp[t] = round(d0[t], 4) if CFG["sim"]["reward"]["cv_weights"].get(t, 0) > 0 else None
    if v3: sp = {t: (v3_dp_sp() if t == V3.DP else None) for t in plant.out_tags}   # V3 设定值由控制器自己给（mpc.sp()：压差 206、TS8 带跟 Tset）；这里只为日志 / 界面显示压差目标（11/13 起可被 dp_sp 改）
    elif v2: sp = {t: (sp.get(t) if t == V2.DP else None) for t in plant.out_tags}              # V2 只控托盘压差（文件里定，默认 190）+ 回液压力（每拍按 T9 算，V2 公式）；其余只当约束 / 测量
    if not v3: save_setpoints(sp)                                                          # V3 的设定值文件只放 tset，不覆盖
    sp_mtime = SP_FILE.stat().st_mtime
    y0 = {t: d0[t] for t in plant.out_tags + AUX_TAGS}; u0 = {t: d0[t] for t in plant.in_tags}
    heat_buf = collections.deque(maxlen=V2.HEAT_WIN)
    ts8_hist = collections.deque(maxlen=400)   # 11/10 带热下限储热项：(时刻, TS8) 最近约 60 s
    tc_buf = collections.deque(maxlen=max(int(HEST.get("win_s", V2.HEAT_WIN)), 2))   # 11/10 晚：冷凝温度 = 饱和温度(P7)，热量估计用
    def heat_now():                                                              # 冷却水带走热量（近 win 秒平均）+ C × 冷凝温度近 win 秒升温 / 秒数（C = 0 时 = 原来的 60 s 平均）
        hb = list(heat_buf)[-int(HEST.get("win_s", V2.HEAT_WIN)):]
        st = float(HEST.get("c_cond_kj_k", 0.0)) * (tc_buf[-1] - tc_buf[0]) / max(len(tc_buf) - 1, 1) if len(tc_buf) > 1 else 0.0
        return max(float(np.mean(hb)) + st, 0.5)
    if v2:
        hv = read_values(list(V2_HEAT_TAGS)); h = V2.heat_kw(*(hv[t] for t in V2_HEAT_TAGS)); heat_buf.append(h); y0["_heat"] = h
        if v3: print(f"  V3：冷却水带走热量 {h:.1f} kW；Tset {v3_tset():g} ℃（改 {SP_FILE.name} 的 tset 即时生效）")
        else: sp[V2.PS5] = V2.c1_sp(d0[V2.T9]); print(f"  V2：冷却水带走热量 {h:.1f} kW；回液压力设定 {sp[V2.PS5]:.1f}（T9 {d0[V2.T9]:.2f} ℃，每拍重算）")
    # A4 用 P15−P16：启动前"去皮"——读 zero_s 秒取平均当零点（9/29：沸腾时它自己 ±0.2 kPa 晃，只取一拍零点会偏 → ±1.5 kPa 假负载）。
    # 这是启动步骤（像秤开机归零），不进控制律；读的时候什么都不写。dp 模式 AUX_TAGS 为空，不读。
    tare = []
    for _ in range(int(OBS_LOAD.get("p15p16", {}).get("zero_s", 0)) * bool(AUX_TAGS)):
        tare.append(read_values(AUX_TAGS)); time.sleep(1)
    y0.update({t: float(np.mean([r[t] for r in tare if t in r])) for t in AUX_TAGS if any(t in r for r in tare)})
    if tare: print(f"  P15−P16 去皮：{len(tare)} s 平均 = " + " ".join(f"{y0[t]:.3f}" for t in AUX_TAGS))
    if not v2:
        try: print(f"  可达性：{feasible.check(plant, sp, CFG, u0)['msg']}")
        except Exception as e: print(f"  可达性没算出来：{e}")  # noqa: BLE001
    leash = {t: (max(u0[t] - a.leash, MPC_BOUNDS.get(t, (-1e9,))[0]), min(u0[t] + a.leash, MPC_BOUNDS.get(t, (0, 1e9))[1])) for t in mvs} if a.leash > 0 else {}
    ctrl, desc = make_controller(a.ctrl, plant, sp, u0, y0, leash)
    if a.resume != "config": RESUME["enabled"] = a.resume == "on"
    if v3 and (RESUME_V3.get("enabled") if a.resume == "config" else a.resume == "on") and getattr(ctrl, "mpc", None) is not None:   # 11/09 晚 P3：V3 重起用网关历史预热观测器（不用存盘；逐拍喂热量 60 s 平均、温升上限）
        _hb = collections.deque(maxlen=V2.HEAT_WIN)
        def _v3_pre(r, _m=ctrl.mpc):
            if all(np.isfinite(r.get(t, np.nan)) for t in V2_HEAT_TAGS): _hb.append(V2.heat_kw(*(r[t] for t in V2_HEAT_TAGS)))
            if _hb: _m.set_heat(float(np.mean(_hb)))
            if np.isfinite(r.get("cdu_s7_p_7", np.nan)) and np.isfinite(r.get(T9_TAG, np.nan)): _m.set_cap(r["cdu_s7_p_7"], r[T9_TAG])
        print("  观测器起步（V3）：" + resume.warm_start(ctrl.mpc, resume_files(), BASE, plant.out_tags, plant.in_tags, plant.Ts, DERIVED, _ALL_TAGS,
                                                       -1.0, float(RESUME_V3.get("warmup_s", 600)), TS_SCALE, extra_tags=V2_HEAT_TAGS + ("cdu_s7_p_7",), pre_row=_v3_pre))
        heat_buf.extend(_hb)
    elif RESUME.get("enabled") and getattr(ctrl, "mpc", None) is not None:                     # D2 ①：启动步骤，不进控制律；只读网关历史
        print("  观测器起步：" + resume.warm_start(ctrl.mpc, resume_files(), BASE, plant.out_tags + AUX_TAGS, plant.in_tags, plant.Ts, DERIVED, _ALL_TAGS,
                                                 float(RESUME.get("max_gap_s", 1800)), float(RESUME.get("warmup_s", 180)), TS_SCALE))
    if CV_ZONE_WHY and not v2: print("  区间带宽：" + "；".join(f"{plant.names.get(t, t)} ±{CV_ZONE[t]:.3g}（{w}）" for t, w in CV_ZONE_WHY.items() if t in CV_ZONE))
    drift = _NullDrift() if v2 else load_monitor(plant); drift.reset(u0, y0)
    env.last_u = dict(u0)

    tags = plant.out_tags + AUX_TAGS + plant.in_tags + list(env.monitored) + list(MODE_TAGS) + [t for t in [DRY_HB] if t] + ([HEATER["tag"]] if HEATER.get("tag") else [])
    tags += [t for t in LOG_EXTRA if t not in tags]
    if v2: tags += [t for t in V2_HEAT_TAGS if t not in tags]
    # 11/25：联锁的 when/require 点位以前不在读取列表里 → envelope 里 `wt in allv` 永假，8 条联锁全部是死的
    # （包括 11/25 刚把阈值改成 5 m³/h 的三条托盘流量急停）。派生点由 read_values 展开成原始点再算回来。
    for _il in env.interlocks:
        for _t in (_il["when"][0], _il["cond"][0]):
            if _t and _t not in tags: tags.append(_t)
    n = int(a.minutes * 60 / plant.Ts); heat_bad = 0; heat_hist = []
    print(f"\n{'🔴 闭环' if a.mode == 'arm' else '⚪ 干跑（不写）'} · {desc} · {a.minutes} min" + (f" · 牵绳 ±{a.leash:g}（新台子保险绳）" if a.leash > 0 else ""))
    print(f"  设定值：{', '.join(f'{plant.names[t]}={v if v is None else round(v, 3)}' for t, v in sp.items())}   （改 {SP_FILE.name} 即时生效）")
    print(f"  停止：Ctrl+C / 新建文件 {STOP_FILE}\n")

    f4u, f4f = np.asarray(F4CON.get("table_u", [0, 100]), float), np.asarray(F4CON.get("table_f", [1, 1]), float)
    f4_ratio, f4_lo = 1.0, np.nan                                                # 流量比例（今天冷却水比建表那天强 / 弱多少）、本拍换算出的 ETV1 下限
    VAL = dict(F4CON.get("valve") or {})                                         # 10/15 晚 C1 ③ 修正：阀门 → F4 的动态（回差 + 纯滞后 + 一阶，analysis/c1_lag_1015.py 从闭环日志拟合）；全 0 = 原来的"此刻开度"
    f4_bo, f4_bc, f4_lag = float(VAL.get("backlash_open", 0)), float(VAL.get("backlash_close", 0)), float(VAL.get("lag_s", 0))
    f4_bl = f4_u = float(u0.get(etv1, 20.0)); f4_buf = collections.deque([f4_bl] * (int(round(float(VAL.get("delay_s", 0)) / plant.Ts)) + 1), maxlen=int(round(float(VAL.get("delay_s", 0)) / plant.Ts)) + 1)
    if F4CON.get("enabled"): print(f"  C1 ③ ETV1 下限按 F4 ≥ {F4CON.get('f4_min', 1.0)} m³/h 每拍换算（低通 {F4CON.get('tau_s', 60)} s），不低于 mpc_bounds {MPC_BOUNDS.get(etv1, (20, 100))[0]}")
    shadow, shadow_left, pending_sw, sw_mtime = None, 0, None, None                  # 运行中切换：后台预热的新控制器、剩几拍、要切到的开关
    warm = int(float(HOT.get("warmup_s", 180)) / plant.Ts)
    csv = LOG_DIR / f"{a.mode}_{a.ctrl}_{stamp}.csv"; csv_fh = None; csv_wr = None; csv_cols: list[str] = []; n_rows_written = 0
    read_fail = 0; dry_bad = 0; hb_last = (d0.get(DRY_HB), time.time()); written = {}; wr_fail = 0; why = "时间到"
    t_wall = time.time()
    t_chk = None                                                             # 11/18 14:25：上一次过安全壳（= 上一次写指令）的时刻，用来算实测拍长 dt
    try:
        for k in range(n):
            tick = time.time(); t_rd = t_sv = t_wr = np.nan   # 11/09 晚 P9：本拍读 / 算 / 写用时（没写 = 空）
            if STOP_FILE.exists(): why = "STOP 文件"; break
            # --- 运行中切换（D2 ②，10/14）：switch.json 变了 → 只改 C1 ③ 的立即生效；其余新建控制器，后台用真实数据预热 warm 拍再接手（不停闭环）
            if a.ctrl == "mpc" and SWITCH_FILE.exists() and SWITCH_FILE.stat().st_mtime != sw_mtime:
                sw_mtime = SWITCH_FILE.stat().st_mtime
                try: new_sw = {**cli_sw, **{kk: vv for kk, vv in json.loads(SWITCH_FILE.read_text(encoding="utf-8")).items() if kk in cli_sw and kk != "a4_signal"}}
                except Exception as e: new_sw = None; print(f"  ⚠ {SWITCH_FILE.name} 读不懂，不切换：{e}")  # noqa: BLE001
                if new_sw is not None and new_sw != (pending_sw or cur_sw):
                    sw_desc = apply_switches(new_sw, etv1)
                    if all(new_sw.get(kk) == (pending_sw or cur_sw).get(kk) for kk in new_sw if kk != "f4_con"):   # 只改了 C1 ③：立即生效，正在预热的照旧
                        if pending_sw: pending_sw = new_sw
                        else: cur_sw = new_sw
                        if not F4CON.get("enabled") and getattr(ctrl, "mpc", None) is not None:
                            ctrl.mpc.set_eng_bounds(etv1, lo=float(MPC_BOUNDS.get(etv1, (20, 100))[0])); f4_lo = np.nan
                        print(f"  {time.strftime('%H:%M:%S')} 切换（立即生效）→ {sw_desc}")
                    else:
                        shadow = make_controller(a.ctrl, plant, sp, u_act if k else u0, y if k else y0, leash); shadow_left = warm; pending_sw = new_sw
                        print(f"  {time.strftime('%H:%M:%S')} 切换中：新控制器后台预热 {warm * plant.Ts:.0f} s 后接手 → {sw_desc}")
            # --- 设定值序列（有就按序列走；序列改 setpoints.json，下面的热更新统一处理）
            sp_new, note = (sp, None) if v3 else advance_schedule(sp, plant)          # V3 不用设定值序列（Tset 直接改 setpoints_v3.json）
            if note: print(f"  {time.strftime('%H:%M:%S')} {note}")
            # --- 设定值热更新
            if not v3 and SP_FILE.stat().st_mtime != sp_mtime:                          # V3：控制器每拍自己读 tset，不走这里（否则会当成控制目标变了而重建）
                new = load_setpoints(plant); sp_mtime = SP_FILE.stat().st_mtime
                if [t for t in plant.out_tags if new.get(t) is not None] != [t for t in plant.out_tags if sp.get(t) is not None]:
                    ctrl, desc = make_controller(a.ctrl, plant, new, u_act if k else u0, y if k else y0, leash)   # 控制目标集合变了 → 重建（从当前实际值无扰接上）
                    print(f"  {time.strftime('%H:%M:%S')} 控制目标变更 → {desc}")
                sp = new
                print(f"  {time.strftime('%H:%M:%S')} 设定值 → {', '.join(f'{plant.names[t]}={v if v is None else round(v, 3)}' for t, v in sp.items())}")
                try:
                    mpc_ = getattr(ctrl, "mpc", None); dd = {t: float(v) for t, v in zip(plant.out_tags, mpc_.d_est * mpc_.ys)} if mpc_ is not None else None
                    print(f"  可达性：{feasible.check(plant, sp, CFG, u_act if k else u0, dd)['msg']}")
                except Exception as e: print(f"  可达性没算出来：{e}")  # noqa: BLE001
            # --- 读
            try:
                t_rd0 = time.time(); d = read_values(tags); read_fail = 0; t_rd = time.time() - t_rd0   # 11/09 晚 P9：每拍分项计时（只记录）
            except Exception as e:  # noqa: BLE001
                read_fail += 1; print(f"  ⚠️ 读失败 {read_fail}：{e}")
                if read_fail >= 10: why = "连续 10 拍读不到数据"; break
                time.sleep(plant.Ts); continue
            y = {t: d.get(t, np.nan) for t in plant.out_tags + AUX_TAGS}; u_act = {t: d.get(t, np.nan) for t in plant.in_tags}   # AUX_TAGS：A4 用 P15−P16 时观测器要的额外测量（缺了本拍不写，同被控量）
            # --- 干度有效性：值 0~1，且心跳在动
            hb = d.get(DRY_HB) if DRY_HB else None
            if hb != hb_last[0]: hb_last = (hb, time.time())
            dry_ok = (not DRY_TAG) or ((0 <= y.get(DRY_TAG, -1) <= 1) and (not DRY_HB or time.time() - hb_last[1] < 5))
            ok = all(np.isfinite(list(y.values()) + list(u_act.values()))) and dry_ok and read_fail < 3
            mpc_ = getattr(ctrl, "mpc", None)
            if not ok:
                dry_bad += 1
                if dry_bad % 5 == 1: print(f"  ⚠️ 本拍不写：{'干度无效/心跳停' if not dry_ok else '数据不全'}（连续 {dry_bad} 拍）")
                if dry_bad * plant.Ts >= 30: why = "干度/数据连续 30 s 无效"; break
                time.sleep(max(0, plant.Ts / TS_SCALE - (time.time() - tick))); continue
            dry_bad = 0
            # --- 加热器：进水温度掉下去 = 加热器关了（1 h 限制），控制器再动也没用 → 冻结不写，超时自动停
            ht = d.get(HEATER["tag"]) if HEATER.get("tag") else None
            if ht is not None:
                heat_hist.append(ht); del heat_hist[:-int(60 / plant.Ts)]
            heat_drop = (heat_hist[0] - heat_hist[-1]) if len(heat_hist) >= int(60 / plant.Ts) else 0.0     # 最近 1 分钟掉了多少度
            if ht is not None and (ht < float(HEATER.get("min_c", 45)) or heat_drop > float(HEATER.get("drop_per_min", 1e9))):
                heat_bad += 1
                if heat_bad % 10 == 1: print(f"  🔥 加热器进水 {ht:.1f} ℃（1 min 掉 {heat_drop:.1f} ℃）：加热器可能关了，冻结不写（连续 {heat_bad} s）")
                if heat_bad * plant.Ts >= float(HEATER.get("hold_s", 60)): why = f"加热器进水温度 {d[HEATER['tag']]:.1f} ℃ 持续过低（加热器关了？重启后再来）"; break
                time.sleep(max(0, plant.Ts / TS_SCALE - (time.time() - tick))); continue
            heat_bad = 0
            # --- 算
            drift.step(u_act, y)
            if shadow is not None:                                                          # 预热：新控制器只跑观测器（喂实际执行器 + 测量），不出控制量
                if shadow_left <= 0:
                    ctrl, desc = shadow; shadow = None; cur_sw, pending_sw = pending_sw, None
                    print(f"  {time.strftime('%H:%M:%S')} 已切换：新控制器接手 → {desc}")
                else:
                    shadow[0].mpc.sync_u(u_act); shadow[0].mpc._correct(y); shadow_left -= 1
            if etv1 in u_act:                                                            # F4 此刻对应的阀位：开度过回差（夹在 [开度 − 开向空行程, 开度 + 关向空行程] 内）→ 纯滞后 → 一阶；每拍都跟（中途打开 C1 ③ 也接得上），只是测量模型、不进控制律
                f4_bl = float(np.clip(f4_bl, u_act[etv1] - f4_bo, u_act[etv1] + f4_bc)); f4_buf.append(f4_bl)
                f4_u += (f4_buf[0] - f4_u) * min(1.0, plant.Ts / max(f4_lag, plant.Ts))
            if F4CON.get("enabled") and getattr(ctrl, "mpc", None) is not None and etv1 in plant.in_tags and np.isfinite(d.get(F4_TAG, np.nan)):
                f4_ratio += (float(d[F4_TAG]) / float(np.interp(f4_u, f4u, f4f)) - f4_ratio) * plant.Ts / float(F4CON.get("tau_s", 60))
                f4_lo = max(float(MPC_BOUNDS.get(etv1, (20, 100))[0]), float(np.interp(float(F4CON.get("f4_min", 1.0)) / f4_ratio, f4f, f4u)))
                ctrl.mpc.set_eng_bounds(etv1, lo=f4_lo)                                   # 只改约束；控制器重建后下一拍照样设回
            if v2:                                                                       # 冷却水带走热量（60 s 平均）→ 冷却水阀力度；回液压力设定按 T9（V2 公式，设定值不是控制逻辑）
                if all(np.isfinite(d.get(t, np.nan)) for t in V2_HEAT_TAGS): heat_buf.append(V2.heat_kw(*(d[t] for t in V2_HEAT_TAGS)))
                if np.isfinite(d.get("cdu_s7_p_7", np.nan)): tc_buf.append(float(_rf.tsat(float(d["cdu_s7_p_7"]), _ds.fluid, _ds.gauge)))
                ctrl.mpc.set_heat(heat_now() if v3 else V2.K_ETV * float(np.mean(heat_buf)))             # V3 直接用热量 kW（11/10 晚起 = 能量守恒估计；c_cond_kj_k = 0 时同原来的 60 s 平均）
                if F4CON.get("enabled") and np.isfinite(f4_lo): ctrl.mpc.set_eng_bounds(etv1, lo=f4_lo)   # set_heat 按旧下限重算过，C1 ③ 的下限再套一次
                if v3 and HFLOOR.get("enabled") and F4CON.get("enabled") and np.isfinite(d.get(T9_TAG, np.nan)) and heat_buf:   # 11/09 晚「带热下限」：冷却水至少要带得走当前热量
                    q_now = heat_now(); m_ = ctrl.mpc                                                       #   F4 ≥ 热量 /（1.161 ×（冷凝温度上限 − T9））,冷凝温度上限 = P7 上限对应的饱和温度；出水温度最高 = 冷凝温度（ε = 1，最省流量），所以是物理最低
                    ts8_hist.append((tick, float(d.get(TS8_TAG, np.nan)))); _h = np.array([r for r in ts8_hist if tick - r[0] <= float(HFLOOR.get("store_win_s", 60)) and np.isfinite(r[1])])
                    q_now = q_now + float(HFLOOR.get("c_store_kj_k", 0.0)) * _slope(_h)   # 11/10 上台发现：冷却水带走的热在阀关小时当场变少（热暂存在液体里），下限跟着阀一起掉 → 振荡；加回"液体升温存进去的热" = C × dTS8/dt（今天开局拟合 C ≈ 170 kJ/K，热量波动 ±4.5 → ±2.3 kW）
                    if getattr(m_, "ifc", None) is not None and getattr(m_, "_wq_slow", None) is not None:                #   热量加观测器提前量（降负载时实测慢约 1 min）
                        q_now = max(q_now + float(m_._qfc["gain"]) * (float(getattr(m_, "_wq_lead", m_.xa[m_.n + m_.l + m_.ifc])) - m_._wq_slow), 0.0)   # 11/10 晚：同控制器里的提前量来源（q_lead.mix）
                    f4_need = q_now / (1.161 * max(HF_TC - float(d[T9_TAG]), 1.0))
                    hf_lo = float(np.interp(f4_need / f4_ratio, f4f, f4u)); f4_lo = max(f4_lo, hf_lo) if np.isfinite(f4_lo) else hf_lo
                    ctrl.mpc.set_eng_bounds(etv1, lo=f4_lo)
                if not v3: sp[V2.PS5] = V2.c1_sp(u_act[V2.T9])
            t_sv0 = time.time(); u_want = ctrl(y, sp, u_act); t_sv = time.time() - t_sv0
            for t in plant.in_tags:
                if t not in mvs: u_want[t] = u_act[t]                                     # 不在名单的执行器：原样（不写）
                elif t in leash or t in MPC_BOUNDS:                                    # 只对 PID 这类没有约束概念的控制器起作用；MPC 已把这些边界当约束
                    lo, hi = leash.get(t, (-np.inf, np.inf))
                    if t in MPC_BOUNDS: lo, hi = max(lo, MPC_BOUNDS[t][0]), min(hi, MPC_BOUNDS[t][1])
                    u_want[t] = float(np.clip(u_want[t], lo, hi))
            env.last_u = {t: v for t, v in u_act.items() if np.isfinite(v)}              # 速率相对实际位置
            env.heartbeat()
            # 11/18 14:25 用户定：限速的 dt 用实测拍长，不再用常量 plant.Ts。
            # 原来传常量 1.0 = "每拍 N"，拍长掉到 0.3 s 时等效 N/0.3 每秒（3 倍松），恰好在求解变快 / 突降时最松。
            # 现在 = "每秒 N"：pump 2 Hz/s、ETV1 10 %/s、EEV 10 %/s（safety.yaml max_rate 的口径原文就是 /s）。
            # 下界 0.05 s 防 dt≈0 把阀/泵冻住；上界 30 s 防长间隔（读重试、暂停）后一次冲过头。
            # 只影响限速：回退 / 急停的值在 envelope 里是整份替换，不过限速（10/12 起一直如此）。
            _t_now = time.time()
            dt_meas = plant.Ts if t_chk is None else float(min(max(_t_now - t_chk, 0.05), 30.0))
            u_safe, ev = env.check({t: v for t, v in u_want.items() if t in mvs or t in env.writable}, d, dt_meas)   # 可测扰动输入（功率）不是执行器，不送安全壳
            t_chk = _t_now
            evs = [e for e in ev if e.kind != "dry_run"]
            # --- 写
            u_out = {t: u_safe[t] for t in mvs}
            if env.latched:                                                              # 急停 / 回退：安全壳给的值全部写出去，然后退出
                if a.mode == "arm":
                    u_out = {t: v for t, v in u_safe.items() if t in env.writable}
                    # 11/20 14:17 事故：回退只写泵/阀，36 kW 加热继续烧 → 回退必须先切加热。
                    # 只写 24 路电压/电流（power_s7_*），不写 onekey_shutdown —— 那会触发 PLC 关机时序，不适合"回退"。
                    # 11/25 用户定：**任何功率下回退都 = 切热 + 停泵**（不再按负载分档）。
                    # 依据：回退后加热已切断，泵 55 只是干转 —— 11/24 19:16（12 kW 触发）45 s 内 SC 5.08 → 1.38。
                    # 安全前提：停泵必须等切热**写成功**（heat_ok）。切热没写出去还停泵 = 有热无流，绝对不允许。
                    heat_cut = {}
                    heat_ok = True
                    if env.latched == "fallback":
                        heat_cut = {t: 0.0 for t in env.estop_first if t.startswith("power_s7_")}
                        if heat_cut:
                            u_out.update(heat_cut)
                            t_w0 = time.time()
                            try:
                                write_values(heat_cut)
                                print(f"  🔴 回退：切加热已写出（{len(heat_cut)} 路，{time.time() - t_w0:.2f}s）")
                            except Exception as e:  # noqa: BLE001
                                heat_ok = False
                                print(f"  🔴 切加热写出失败：{e} —— 泵保持回退值，不执行停泵")
                        fa = getattr(env, "fallback_action", {}) or {}
                        _pump = fa.get("pump_tag") or MAIN_PUMP
                        if heat_ok and _pump in u_out:
                            u_out[_pump] = float(fa.get("pump", 0.0))
                            print(f"  🔴 回退：停泵（{_pump} → {u_out[_pump]:g}），阀保持回退值")
                    rest = {t: v for t, v in u_out.items() if t not in heat_cut}
                    if rest:
                        t_w1 = time.time()
                        try: write_values(rest); print(f"  🔴 {env.latched.upper()} 已写出：{rest}（{time.time() - t_w1:.2f}s）")
                        except Exception as e: print(f"  🔴 {env.latched.upper()} 写出失败：{e}")  # noqa: BLE001
                why = f"安全壳 {env.latched}：" + "；".join(str(e) for e in evs); break
            if a.mode == "arm":
                delta = {t: v for t, v in u_out.items() if abs(v - written.get(t, u_act[t])) > 0.01}
                if delta:
                    try:
                        t_wr0 = time.time(); write_values(delta); written.update(delta); wr_fail = 0; t_wr = time.time() - t_wr0
                    except Exception as e:  # noqa: BLE001
                        wr_fail += 1; print(f"  ⚠️ 写失败 {wr_fail}：{e}")
                        if wr_fail >= 3: why = "连续 3 次写失败"; break
            obs_info = {}
            if mpc_ is not None and v2:
                obs_info = {"load_est": mpc_.load_est, "cond_est": getattr(mpc_, "cond_est", np.nan), "heat_kw": float(np.mean(heat_buf)) if heat_buf else np.nan}
                if v3: obs_info.update(status=mpc_.last.get("status"), tset=mpc_.tset, tset_ts8=mpc_.ts8_tset())   # 11/11 tset_ts8 = TS8 范围用的生效设定（起步平滑关时 = tset）
                if v3:                                                              # 11/27：求解质量（只记录，判断"截断但可用"还是"病态不可信"）
                    for _k in ("qp_iter", "qp_prim", "qp_dual", "qp_kkt", "qp_obj", "qp_obj_ratio", "qp_stime"):
                        obs_info[_k] = mpc_.last.get(_k, np.nan)
                    _em = mpc_.last.get("eps_max") or {}
                    obs_info["eps_sc"] = _em.get(V3.SC, np.nan)
                    obs_info["eps_p4"] = _em.get(V3.P4, np.nan)
                    obs_info["etv1_at"] = (mpc_.last.get("u_at") or {}).get(etv1, 0)
                py = mpc_.last.get("pred_y")
                if py is not None: obs_info.update({f"pred90_{t}": float(py[min(90, len(py)) - 1, mpc_.out_tags.index(t)]) for t in plant.out_tags})
            elif mpc_ is not None:
                dd = mpc_.d_est * mpc_.ys                                            # 模型偏差 d（工程单位）：真台比模型高多少
                obs_info = {**{f"ref_{t}": v for t, v in getattr(mpc_, "last_ref", {}).items()},
                            **{f"d_{t}": float(dd[i]) for i, t in enumerate(plant.out_tags)},
                            **{f"qd_{t}": float(mpc_.qd[i]) for i, t in enumerate(plant.out_tags)},
                            "load_est": mpc_.load_est}                                     # A4：观测器估出的负载变化（ΔP 等效 kPa，相对启动时；不是功率）；没开 A4 = nan
                py = mpc_.last.get("pred_y")                                         # 控制器这一拍对 90 s 后的预测（离线把它往后挪 90 s 和实测比：预测错 = 模型不准，预测对但事后偏 = 突来扰动）
                if py is not None: obs_info.update({f"pred90_{t}": float(py[min(int(round(90 / plant.Ts)), len(py)) - 1, i]) for i, t in enumerate(plant.out_tags)})
            row_rec = dict(ts=pd.Timestamp.now(tz=CFG["window"]["timezone"]), t_read=t_rd, t_solve=t_sv, t_write=t_wr, t_tick=time.time() - tick, dt_s=dt_meas, **{f"y_{t}": v for t, v in y.items()}, **obs_info,
                           **{f"sp_{t}": sp.get(t) for t in plant.out_tags}, **{f"want_{t}": u_want[t] for t in plant.in_tags},
                           **{f"safe_{t}": u_safe.get(t, np.nan) for t in plant.in_tags}, **{f"act_{t}": u_act[t] for t in plant.in_tags},
                           **{f"x_{t}": d.get(t, np.nan) for t in LOG_EXTRA}, f4_ratio=f4_ratio, etv1_lo=f4_lo, etv1_f4pos=f4_u, sw=json.dumps(cur_sw, ensure_ascii=False), sw_pending=shadow is not None,
                           written=";".join(f"{t}={v:.2f}" for t, v in (delta.items() if a.mode == "arm" else [])),
                           events=";".join(f"{e.kind}:{e.tag}" for e in evs))
            # 轻量逐拍落盘（替代每拍构造 DataFrame + 内存累积全天字典，崩溃也不丢数据）
            if csv_wr is None:
                csv_cols = list(row_rec.keys())
                csv_fh = open(csv, "w", newline="", encoding="utf-8-sig")
                csv_wr = _csv_mod.DictWriter(csv_fh, fieldnames=csv_cols, extrasaction="ignore")
                csv_wr.writeheader()
            csv_wr.writerow({kk: ("" if (vv is None or (isinstance(vv, float) and np.isnan(vv))) else vv) for kk, vv in row_rec.items()})
            csv_fh.flush(); n_rows_written += 1
            write_state(running=True, mode=a.mode, gateway=BASE, ctrl=desc, t=time.strftime("%H:%M:%S"), k=k, n=n, sp=sp,
                        y={t: (None if not np.isfinite(v) else round(v, 4)) for t, v in y.items()},
                        u_act={t: round(v, 3) for t, v in u_act.items()}, u_want={t: round(u_want[t], 3) for t in plant.in_tags},
                        u_safe={t: round(u_safe.get(t, np.nan), 3) for t in plant.in_tags}, mvs=mvs, leash=leash,
                        monitored={t: d.get(t) for t in env.monitored}, events=[str(e) for e in evs][-5:], latched=env.latched,
                        drift=[{kk: (None if isinstance(vv, float) and not np.isfinite(vv) else vv) for kk, vv in r.items()} for r in drift.summary()] if k % 5 == 0 else None,
                        observer=(dict(kind="fixed", d={t: round(obs_info[f"d_{t}"], 4) for t in plant.out_tags}, qd={t: obs_info[f"qd_{t}"] for t in plant.out_tags}) if obs_info and not v2 else None),
                        names=plant.names, written=written, schedule=load_schedule(),
                        load_est=(round(float(obs_info["load_est"]), 3) if obs_info.get("load_est") is not None and np.isfinite(obs_info["load_est"]) else None))   # A4 负载估计（ΔP 等效 kPa），给操作页显示
            if k % 10 == 0:
                print(f"  {time.strftime('%H:%M:%S')} " + " ".join(f"{plant.names[t]} {y[t]:.3f}→{sp[t]:.3f}" for t in plant.out_tags if sp.get(t) is not None)
                      + " | " + " ".join(f"{plant.names[t]} {u_act[t]:.1f}→{u_out[t]:.1f}" for t in mvs) + (f" | 事件 {len(evs)}" if evs else ""))
            time.sleep(max(0, plant.Ts / TS_SCALE - (time.time() - tick)))
    except KeyboardInterrupt:
        why = "Ctrl+C"
    finally:
        if csv_fh is not None:
            try: csv_fh.close()
            except Exception: pass  # noqa: BLE001
    # --- 收尾：不再写任何东西，执行器保持最后的值
    if getattr(ctrl, "mpc", None) is not None and not v2:                                        # D2 ①：观测器状态存盘，下次重起接着用（不管 RESUME 开没开都存）
        try: resume.save(ctrl.mpc, resume_files(), dict(why=why, sw=cur_sw))
        except Exception as e: print(f"  观测器状态没存上：{e}")  # noqa: BLE001
    write_state(running=False, mode=a.mode, gateway=BASE, ctrl=desc, t=time.strftime("%H:%M:%S"), why=why, sp=sp, names=plant.names, mvs=mvs,
                written=written, latched=env.latched)
    df = pd.read_csv(csv, low_memory=False) if (n_rows_written > 0 and csv.exists()) else pd.DataFrame()
    print(f"\n结束（{why}）。执行器保持在最后的值：" + "  ".join(f"{plant.names[t]}={written.get(t, u_act.get(t, float('nan'))):.2f}" for t in mvs))
    if a.mode == "arm":
        try:
            from dispatch import steady_db
            n_add = steady_db.add_from_log(csv); print(f"  稳态点数据库 +{n_add} 条（data/steady_points.csv）")
        except Exception as e: print(f"  稳态点数据库没更新：{e}")  # noqa: BLE001
    leash_txt = ("±%g" % a.leash) if a.leash > 0 else "不用"                      # 11/13：拆成变量，兼容本机 Python 3.11（3.12+ 才能 f-string 里套同款引号；语义不变）
    L = [f"# 闭环{'（干跑）' if a.mode != 'arm' else ''}记录 {stamp}\n", f"- 控制器：{desc}；{len(df)} 拍 × {plant.Ts}s；牵绳 {leash_txt}；结束原因：{why}",
         f"- 设定值（最终）：{', '.join(f'{plant.names[t]}={v}' for t, v in sp.items())}", ""]
    if len(df):
        L += ["## 被控量：设定值 vs 实际（最后 5 分钟）\n", "| 被控量 | 设定值 | 均值 | 绝对误差均值 | 标准差 |", "|---|---|---|---|---|"]
        tail = df.tail(int(300 / plant.Ts))
        for t in plant.out_tags:
            s = tail[f"sp_{t}"].dropna()
            if len(s): L.append(f"| {plant.names[t]} | {s.iloc[-1]:.3f} | {tail[f'y_{t}'].mean():.3f} | {(tail[f'y_{t}'] - s.iloc[-1]).abs().mean():.3f} | {tail[f'y_{t}'].std():.3f} |")
        L += ["", "## 执行器\n", "| 执行器 | 起 | 止 | 最小 | 最大 | 想发被安全壳改动比例 |", "|---|---|---|---|---|---|"]
        for t in mvs:
            L.append(f"| {plant.names[t]} | {df[f'act_{t}'].iloc[0]:.2f} | {df[f'act_{t}'].iloc[-1]:.2f} | {df[f'safe_{t}'].min():.2f} | {df[f'safe_{t}'].max():.2f} | {((df[f'want_{t}'] - df[f'safe_{t}']).abs() > 1e-6).mean() * 100:.0f}% |")
        ev = df["events"].fillna("").astype(str).str.split(";").explode(); ev = ev[ev.astype(bool)]
        L += ["", "## 安全壳事件\n", ev.value_counts().to_frame("次数").to_markdown() if len(ev) else "无", ""]
        L += drift.report_md()
    md = LOG_DIR / f"{a.mode}_{a.ctrl}_{stamp}.md"; md.write_text("\n".join(L), encoding="utf-8")
    print(f"日志 {csv.name} · 报告 {md.name}")


if __name__ == "__main__":
    main()
