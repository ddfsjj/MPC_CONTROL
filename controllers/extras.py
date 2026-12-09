"""
controllers/extras.py —— 控制器库补充成员：串级 PID / 前馈 / ADRC
=========================================
小白解释：
  串级 Cascade    外环（慢，比如干度）算出内环的设定值（快，比如 FS-1），内环再去动执行器。
                  好处：内环把泵/阀的"不听话"先消化掉，外环只管慢变量。
  前馈 Feedforward 可测扰动（DC 加热功率、进水温度）一变，立刻按模型补一个动作，不等偏差出现。
                  叠在 PID / MPC 输出上：u = u_fb + Kff · (d − d0)，Kff 可以直接从模型增益算：−K_d / K_u。
  ADRC            自抗扰：用"扩张状态观测器"实时估计"总扰动"（模型误差 + 外扰 一起算），然后直接抵消。
                  模型不准时比 PID 稳，参数只有 3 个（带宽 ω_c、观测器带宽 ω_o、增益 b0）。

    cas = Cascade(outer=PID(...), inner=PID(...))
    u = cas.step(sp_outer, y_outer, y_inner)

    ff = Feedforward({"tag_1784_dc_power": -0.02}, d0={"tag_1784_dc_power": 500})
    u = u_pid + ff.step(d_meas)

    adrc = LADRC(b0=0.15, wc=0.3, wo=1.0, Ts=1.0, u_min=0, u_max=50)
    u = adrc.step(sp, y)
"""
from __future__ import annotations

import numpy as np

from .pid import PID


class Cascade:
    def __init__(self, outer: PID, inner: PID, inner_sp_min: float = -np.inf, inner_sp_max: float = np.inf):
        self.outer, self.inner = outer, inner
        self.lo, self.hi = inner_sp_min, inner_sp_max
        self.inner_sp = None

    def reset(self, u0: float, y_inner: float, y_outer: float):
        self.inner.reset(u0=u0, y0=y_inner)
        self.outer.reset(u0=y_inner, y0=y_outer)      # 外环输出 = 内环设定值，初值 = 当前内环测量（无扰）
        self.inner_sp = y_inner

    def step(self, sp_outer: float, y_outer: float, y_inner: float) -> float:
        self.inner_sp = float(np.clip(self.outer.step(sp_outer, y_outer), self.lo, self.hi))
        return self.inner.step(self.inner_sp, y_inner)


class Feedforward:
    def __init__(self, gains: dict[str, float], d0: dict[str, float] | None = None, tau_s: float = 0.0, Ts: float = 1.0):
        """gains: {扰动tag: 前馈增益}（Δu / Δd）；d0: 扰动基准；tau_s: 一阶滤波（避免扰动噪声直通）"""
        self.g, self.d0, self.tau, self.Ts = dict(gains), dict(d0 or {}), tau_s, Ts
        self.f = {t: 0.0 for t in gains}

    @staticmethod
    def from_gains(K_u: float, K_d: float) -> float:
        """静态前馈增益：让扰动对输出的影响被执行器抵消 → Kff = −K_d / K_u"""
        return -K_d / K_u if abs(K_u) > 1e-12 else 0.0

    def step(self, d: dict[str, float]) -> float:
        u = 0.0
        for t, g in self.g.items():
            if t not in d or d[t] is None or np.isnan(d[t]): continue
            x = d[t] - self.d0.get(t, 0.0)
            if self.tau > 0:
                a = self.Ts / (self.tau + self.Ts); self.f[t] += a * (x - self.f[t]); x = self.f[t]
            u += g * x
        return u


class LADRC:
    """一阶线性自抗扰（对 FS-1 这类一阶为主的回路够用）"""

    def __init__(self, b0: float, wc: float, wo: float, Ts: float, u_min: float = -1e9, u_max: float = 1e9):
        """
        b0  过程增益 / 时间常数 的粗估（K/τ），错一倍也能工作
        wc  控制器带宽（rad/s），≈ 3~5 / 期望调节时间
        wo  观测器带宽，一般 3~5 × wc
        """
        self.b0, self.wc, self.wo, self.Ts = b0, wc, wo, Ts
        self.u_min, self.u_max = u_min, u_max
        self.z1 = self.z2 = 0.0; self.u = 0.0
        self.l1, self.l2 = 2 * wo, wo ** 2        # ESO 增益（极点全放在 −wo）

    def reset(self, u0: float, y0: float):
        self.z1, self.z2, self.u = y0, -self.b0 * u0, u0          # z2 初值 = −b0·u0：第一拍输出仍是 u0（无扰切换）

    def step(self, sp: float, y: float) -> float:
        # 扩张状态观测器：z1 ≈ y，z2 ≈ 总扰动 f
        e = y - self.z1
        self.z1 += self.Ts * (self.z2 + self.b0 * self.u + self.l1 * e)
        self.z2 += self.Ts * (self.l2 * e)
        u0 = self.wc * (sp - self.z1)              # 比例律
        self.u = float(np.clip((u0 - self.z2) / self.b0, self.u_min, self.u_max))   # 抵消总扰动
        return self.u
