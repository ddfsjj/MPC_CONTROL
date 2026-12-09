"""
sim/fake_plant_v3.py —— V3 假台（离线模拟台架，V3-控制器 第 ③ 步，11/06）
=========================================
小白解释：
  逐秒推进的写法完全沿用 V2 假台（sim/fake_plant_v2.py：一阶惯性组 + 直通、冷却水阀 5 s 纯滞后 + 6 s 惯性 + 3 % 回差、传感器加实测噪声、网关回读指令值），
  只换模型文件和输出：P3 − P4（"dp34"）、TS6、TS8、P7、过冷度、P4。模型由 analysis/v3_fake_1106.py 拟合。
  两个版本（11/06 你定 A）：
    默认 sim/fake_plant_v3_1106_model.json    冷却水阀那一路 = 热量 ÷ 冷却水流量（和控制器写法相同；36 ↔ 19.2 kW 可信）
    flow sim/fake_plant_v3_1106_f4_model.json 冷却水阀那一路 = 冷却水流量（降到 2.4 / 0 kW 同时大关阀时更像；也当鲁棒性考验）
  **算不出泵抽空**（线性模型）。可信度见 reports/sim_1106/V3_假台G1_1106.md。

    fp = FakePlantV3(); y = fp.reset({PUMP: 60, EEV2: 0, ETV1: 100}, load_kw=36, t9=25)
    y = fp.step({PUMP: 60.5}, load_kw=19.2, t9=25)          # 一步 = 1 s；y["dp34"] 是 P3 − P4
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .fake_plant_v2 import EEV2, ETV1, PUMP, ROOT, T9, HEAT, FakePlantV2  # noqa: F401

MODELS = {"hf": ROOT / "sim/fake_plant_v3_1106_model.json", "flow": ROOT / "sim/fake_plant_v3_1106_f4_model.json",
          "cold": ROOT / "sim/fake_plant_v3_1109c_model.json"}   # 11/09 晚 1b：冷水校准（tcx = T9 + 冷凝温升(热量, 冷却水流量)，analysis/v3_fake_cold_1109.py）


# 11/08 冷板先热起来才沸腾（analysis/v3_warmup_1108.py 用 11/03–11/04 真台 13 次开环跳变拟）：从 0 kW 起步压差误差约减半，降负载不变
WARMUP_1108 = dict(C=160.0, dsub=2.5, n=3.0, kc=1.0, outs=("dp34", "cdu_s7_p_7", "cdu_s7_t_6", "cdu_s7_t_8"))


# 11/08 托盘脱离（验收格 2.4 / 2.5：该路加热 0 + 支路阀关到 0）的液路环节：泵曲线 × 并联支路阻力，只改压差 P3 − P4（乘一个系数）
#   泵曲线（冷态实测拟）：P3 − P4 能给到 a·Hz² − b·总流量²，b = 0.138 kPa/(L/min)²（9/24 60 Hz 三路全关 367 kPa、全开 38.7 L/min 时 168；9/21 关支路阀到 70 / 50 % 压差涨 3.5 / 9 kPa；9/20 单支路 40 Hz 143 kPa 都对得上）
#   每条支路阻力 Rb = 1.89 kPa/(L/min)²（36 kW 两相时 206 kPa、每路约 10.4 L/min）；开 k 路时外部阻力 = Rb / k²
#   泵不动时压差 ∝ R/(R + b) → 关 1 路 ×1.28（206 → 约 264，+58），关 2 路 ×1.55（+112）；泵 / 旁通的作用同样放大。真台没测过，不确定度按 ± 50 % 看
BRANCH_1108 = dict(Rb=1.89, b=0.138, tau=2.0)


# 11/08 降负载后过冷度的"谷底"（analysis/v3_replay_drop_1108.py 开环重放 11/04 真台 26 次跳变，拟真台 − 假台残差）：
#   真台 36 → 0 kW 后 20–60 s 过冷度比假台多掉 1–2 K（回汽一下子冷凝、压力先掉、液温跟不上）；升负载没有这个现象
#   补法：过冷度 += A × max(0, 负载慢跟(t2) − 负载快跟(t1)) / 36，负载先延迟 D 秒；满跳 36 → 0 最多补 −0.92 K（约第 29 s），0–75 s 残差 RMS 0.57 → 0.46 K
#   泵抽空时那一半多的谷底（F1 掉到 1–10 L/min 的几次）线性假台还是算不出来
DIP_1108 = dict(A=-3.67, t1=10.0, t2=20.0, D=15, out="derived_subcool_pump")


class FakePlantV3(FakePlantV2):
    def __init__(self, form: str = "hf", path: str | Path | None = None, warmup: dict | bool | None = None, dip: dict | bool | None = None, **kw):
        """warmup：True = WARMUP_1108；dict = 自定参数；None / False = 不用（11/08 前的假台，默认）。
        用时 warmup.outs 这几路输出吃"冷板真正变成汽的热量"当负载：往上受冷板温度限制（从低负载起步晚 15–25 s），往下直接跟下发负载"""
        super().__init__(path or MODELS[form], **kw)
        self.wu = WARMUP_1108 if warmup is True else (warmup or None)
        self.dip = DIP_1108 if dip is True else (dip or None); self._kwin = None   # 11/08 降负载过冷度谷底（默认不用）
        self.open = (1, 2, 3); self.br = dict(BRANCH_1108); self._bf = 1.0     # 11/08 开着的支路（托盘 1 / 2 / 3）；改 fp.open = (1, 3) 就是托盘 2 脱离
        # 11/09 晚 1b：冷水假台的 P3 − P4 仍用 11/06 流量写法假台算（液路和冷却水基本无关；新拟合压差均方根变差 48 %），温度 / P7 / 过冷度 / P4 用冷水校准的
        self.sub = FakePlantV3("flow", warmup=warmup, dip=None, **kw) if form == "cold" else None

    # ---------- 托盘脱离（支路阀）----------
    def _bfac(self) -> float:
        Rb, b = self.br["Rb"], self.br["b"]; f = lambda k: (Rb / k ** 2) / (Rb / k ** 2 + b)          # noqa: E731
        return f(max(len(self.open), 1)) / f(3)

    def _dip(self, y: dict) -> dict:
        """过冷度谷底：负载延迟 D 秒后两条一阶惯性之差，只取降负载那一侧"""
        g = self.dip; kw = self._kwin
        if kw is None: return y
        if not hasattr(self, "_dq"): self._dq = [kw] * (int(g["D"]) + 1); self._l1 = self._l2 = kw
        self._dq = self._dq[1:] + [kw]; k = self._dq[0]
        self._l1 += (k - self._l1) * (1.0 - np.exp(-1.0 / g["t1"])); self._l2 += (k - self._l2) * (1.0 - np.exp(-1.0 / g["t2"]))
        y = dict(y); y[g["out"]] = y[g["out"]] + g["A"] * max(self._l2 - self._l1, 0.0) / 36.0
        return y

    def _meas(self, y: dict, t9: float) -> dict:
        if self.dip: y = self._dip(y); self.y_true = y
        self._bf += (self._bfac() - self._bf) * (1.0 - np.exp(-1.0 / self.br["tau"]))
        if abs(self._bf - 1.0) > 1e-9: y = dict(y); y["dp34"] = y["dp34"] * self._bf
        return super()._meas(y, t9)

    def flows(self, dp34: float) -> dict:
        """托盘 1 / 2 / 3 流量和 F1（泵总流量，旁通不计）：每路 = √(压差 / Rb)，关着的 = 0"""
        q = float(np.sqrt(max(dp34, 0.0) / self.br["Rb"]))
        f = {g: (q if g in self.open else 0.0) for g in (1, 2, 3)}
        return {"cdu_s7_flow_15": f[1], "cdu_s7_flow_16": f[2], "cdu_s7_flow_17": f[3], "cdu_s7_flow_1": sum(f.values())}

    # ---------- 冷板环节 ----------
    def _wq(self, Tp):
        w = self.wu; return 36.0 * max(Tp, 0.0) ** w["n"] + w["kc"] * (Tp + w["dsub"])

    def _wss(self, kw):
        lo, hi = -self.wu["dsub"], 3.0
        for _ in range(60):
            m = 0.5 * (lo + hi); lo, hi = (m, hi) if self._wq(m) < kw else (lo, m)
        return 0.5 * (lo + hi)

    def _weff(self, kw):
        for _ in range(10): self.Tp += 0.1 * (kw - self._wq(self.Tp)) / self.wu["C"]
        return min(max(kw, 0.0), self._wq(self.Tp))

    def _mix(self, un, un2):
        """warmup.outs 用第二套负载状态（x2 / un2）算，其余照旧"""
        y = self._y(un)
        if not self.wu: return y
        x_keep = self.x; self.x = self.x2; y2 = self._y(un2); self.x = x_keep
        y.update({o: y2[o] for o in self.wu["outs"] if o in y2})
        return y

    def reset(self, u: dict, load_kw: float, t9: float) -> dict:
        self._kwin = max(float(load_kw), 0.0); self._tcxf = None
        if hasattr(self, "_dq"): del self._dq
        out = super().reset(u, load_kw, t9)
        if self.wu:
            self.Tp = self._wss(max(load_kw, 0.0)); self.x2 = self.x.copy()
        if self.sub is not None: self.sub.tf = self.tf; out = self._patch_dp(out, self.sub.reset(u, load_kw, t9))
        if float(self.m.get("tcx_tau", 0.0) or 0.0) > 0: self._tcxf = self._tcx_raw
        return out

    def _patch_dp(self, out: dict, ys: dict) -> dict:
        out = dict(out); out["dp34"] = ys["dp34"]; self.y_true = dict(self.y_true); self.y_true["dp34"] = self.sub.y_true["dp34"]; return out

    def step(self, cmd: dict, load_kw: float, t9: float) -> dict:
        tt = float(self.m.get("tcx_tau", 0.0) or 0.0)
        if tt > 0 and getattr(self, "_tcxf", None) is not None:                            # 用上一拍的原始值推进热惯性（执行器还没动，和拟合时逐秒滤波一致到 1 拍）
            self._tcxf += (self._tcx_raw - self._tcxf) * (1.0 - np.exp(-1.0 / tt))
        out = self._step0(cmd, load_kw, t9)
        if self.sub is None: return out
        self.sub.open = self.open; self.sub.tf = self.tf
        return self._patch_dp(out, self.sub.step(cmd, load_kw, t9))

    def _step0(self, cmd: dict, load_kw: float, t9: float) -> dict:
        self._kwin = max(float(load_kw), 0.0)
        if not self.wu: return super().step(cmd, load_kw, t9)
        for t, a in self.act.items(): a.step(cmd.get(t, a.cmd), self.Ts)
        self.qf = max(self.qf + self.a_qf * (self.m["qf_k"] * load_kw - self.qf), 0.5)
        un = self._un(load_kw, t9); un2 = self._un(self._weff(load_kw), t9)
        self.y_true = self._mix(un, un2)
        self.x = self.x + self.a_tau[:, None] * (un[None, :] - self.x)
        self.x2 = self.x2 + self.a_tau[:, None] * (un2[None, :] - self.x2)
        return self._meas(self.y_true, t9)

    def _un(self, load_kw: float, t9: float) -> np.ndarray:
        if self.m.get("etv_form") == "tcx":                                                  # 11/09 晚 1b：冷凝温度估计 = T9 + Q /（C·ε），C = 1.161·F4，ε = 1 − exp(−UA / C)
            f = max(float(np.interp(self.act[ETV1].pos, self.tu, self.tf)), 0.3); q = max(self.qf, 0.5); ua = float(self.m.get("ua", 0.0))
            lift = q / (1.161 * f * (1.0 - np.exp(-ua / (1.161 * f)))) if ua > 0 else q / f + q ** 0.32 / (0.485 * f ** 0.36)
            self._tcx_raw = t9 + lift; tcx = self._tcx_raw if getattr(self, "_tcxf", None) is None else self._tcxf   # 冷凝温度估计经热惯性（tcx_tau，step 里每拍走一次）
            v = {"pump": self.act[PUMP].pos, "eev2": self.act[EEV2].pos, "tcx": tcx, "fcw": f, "kwp": max(load_kw, 0.0) ** self.m["kw_exp"]}
            return (np.array([v[t] for t in self.inputs]) - self.u0) / self.us
        if self.m.get("etv_form") != "flow": return super()._un(load_kw, t9)
        f = float(np.interp(self.act[ETV1].pos, self.tu, self.tf))
        v = {"pump": self.act[PUMP].pos, "eev2": self.act[EEV2].pos, "etv": f, "t9": t9, "kwp": max(load_kw, 0.0) ** self.m["kw_exp"]}
        return (np.array([v[t] for t in self.inputs]) - self.u0) / self.us
