"""
sim/fake_plant_v2.py —— V2 假台（离线模拟台架，V2-控制器 第 4b 步，11/04 晚）
=========================================
小白解释：
  模型来自 analysis/v2_load_1104.py（第 4a 步；11/05 晚起默认 --hf 版 sim/fake_plant_v2_1105_model.json：冷却水阀那一路 = 热量 / 冷却水流量，拍板-12 选 A；旧版 _1104）：每个输入经几条一阶惯性（1–300 s）+ 直通 + 常数。
  输入 = 泵频率、旁通阀、冷却水阀、T9（冷却水进水温度）、负载（加热总功率，假台可以当已知输入，10/22 你同意；控制器看不到）。
  输出 = ΔP（托盘压差，C0）、PS5（回液压力，C1）、P7（储液罐压力）、泵前过冷度、P16（回汽总管压力），外加 T9 和"冷却水带走的热量"
  （产品上 = 冷却水流量 ×（出水 − 进水温度），控制器拿来调冷却水阀增益；假台里 = 0.91 × 负载经 60 s 惯性）。
  执行器：冷却水阀 5 s 纯滞后 + 6 s 惯性 + 3 % 回差（9/30 实测）；泵、旁通阀按指令（它们的快慢已在模型的惯性里）。
  传感器：各输出加实测大小的白噪声（11/04 稳健估计）。
  **算不出泵抽空**（线性模型）：2.3（36 → 0）里"泵流量崩不崩"只能上真台看。
  可信度（G1，reports/sim_1104/V2_4a_假台模型_1104.md）：36 ↔ 19.2 kW 可信；36 ↔ 2.4 / 0 kW 同时大动冷却水阀时只能查程序和方向。

    fp = FakePlantV2(); y = fp.reset({PUMP: 60, EEV2: 0, ETV1: 100}, load_kw=36, t9=25)
    y = fp.step({PUMP: 60.5}, load_kw=19.2, t9=25)          # 一步 = 1 s
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .plant import Actuator

ROOT = Path(__file__).parent.parent
PUMP, EEV2, ETV1 = "cdu_s7_pump2_write_0", "cdu_s7_eev_2", "tag_1785493045407"
T9, HEAT = "cdu_s7_t_9", "heat_kw"


class FakePlantV2:
    Ts = 1.0

    def __init__(self, path: str | Path = ROOT / "sim/fake_plant_v2_1105_model.json", seed: int = 0, noise: bool = True,
                 backlash: float = 3.0):
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        self.m, self.inputs, self.taus, self.direct = m, m["inputs"], np.array(m["taus"], float), m["direct"]
        self.u0, self.us = np.array(m["u0"]), np.array(m["us"])
        self.out_tags = m["outs"]
        self.C = {o: np.array(m["c"][o]) for o in self.out_tags}; self.const = m["const"]
        self.noise = {o: (m.get("noise", {}).get(o, 0.0) if noise else 0.0) for o in self.out_tags}
        self.tu, self.tf = np.array(m["etv1_table_u"]), np.array(m["etv1_table_f"])
        self.act = {PUMP: Actuator(lo=0, hi=70), EEV2: Actuator(lo=0, hi=100),
                    ETV1: Actuator(lo=0, hi=100, lag_s=m["valve"]["lag_s"], delay_steps=int(m["valve"]["delay_s"]), backlash=backlash or None)}
        self.a_tau = 1.0 - np.exp(-1.0 / self.taus)
        self.a_qf = 1.0 / (m["qf_tau"] + 1.0)
        self.rng = np.random.default_rng(seed)

    # ---------- 内部 ----------
    def _un(self, load_kw: float, t9: float) -> np.ndarray:
        f = float(np.interp(self.act[ETV1].pos, self.tu, self.tf))
        etv = self.qf / max(f, 0.3) if self.m.get("etv_form") == "heat_over_flow" else (f - self.m["f4_full"]) * self.qf / 20.0   # 11/05 晚 A：热量 / 冷却水流量
        v = {"pump": self.act[PUMP].pos, "eev2": self.act[EEV2].pos, "etv": etv,
             "t9": t9, "kwp": max(load_kw, 0.0) ** self.m["kw_exp"]}
        return (np.array([v[t] for t in self.inputs]) - self.u0) / self.us

    def _y(self, un: np.ndarray) -> dict:
        n = len(self.inputs); di = [self.inputs.index(t) for t in self.direct]
        feat = np.concatenate([self.x.reshape(-1), un[di]])            # 和 analysis/v2_load_1104.basis 同一排列：先按 τ 再按输入，最后直通
        return {o: float(feat @ self.C[o] + self.const[o]) for o in self.out_tags}

    def _meas(self, y: dict, t9: float) -> dict:
        out = {o: v + (self.rng.normal(0, self.noise[o]) if self.noise[o] else 0.0) for o, v in y.items()}
        out[T9], out[HEAT] = t9, self.qf
        out.update({t: a.cmd for t, a in self.act.items()})            # 网关回读的是指令值
        return out

    # ---------- 接口 ----------
    def reset(self, u: dict, load_kw: float, t9: float) -> dict:
        """在给定执行器位置、负载、T9 下的稳态起步"""
        for t, a in self.act.items(): a.reset(u.get(t, {PUMP: 60.0, EEV2: 0.0, ETV1: 100.0}[t]))
        self.qf = max(self.m["qf_k"] * load_kw, 0.5)
        un = self._un(load_kw, t9)
        self.x = np.tile(un, (len(self.taus), 1))                         # 每条惯性的状态 = 当前输入（稳态）
        self.y_true = self._y(un)
        return self._meas(self.y_true, t9)

    def step(self, cmd: dict, load_kw: float, t9: float) -> dict:
        """推进 1 s：执行器动 → 热量跟负载 → 输出（用推进前的惯性状态 + 本拍直通）→ 惯性状态更新 → 传感器"""
        for t, a in self.act.items(): a.step(cmd.get(t, a.cmd), self.Ts)
        self.qf = max(self.qf + self.a_qf * (self.m["qf_k"] * load_kw - self.qf), 0.5)
        un = self._un(load_kw, t9)
        self.y_true = self._y(un)
        self.x = self.x + self.a_tau[:, None] * (un[None, :] - self.x)
        return self._meas(self.y_true, t9)
