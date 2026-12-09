"""
controllers/pid.py —— 离散 PID（L3 控制器库的第一个成员）
=========================================
带：输出限幅、抗积分饱和（back-calculation）、微分只作用于测量（避免设定值阶跃时的微分冲击）、无扰切换。

    pid = PID(kp=8, ki=0.4, kd=0, u_min=0, u_max=50, Ts=1.0)
    u = pid.step(sp, y)
"""
from __future__ import annotations


class PID:
    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0, Ts: float = 1.0,
                 u_min: float = -1e9, u_max: float = 1e9, direct: bool = True, tau_d: float = 0.0):
        """
        direct   True = 正作用（u 增大 → y 增大）；反作用系统填 False
        tau_d    微分滤波时间常数（秒），0 = 不滤波
        """
        self.kp, self.ki, self.kd, self.Ts = kp, ki, kd, Ts
        self.u_min, self.u_max = u_min, u_max
        self.sign = 1.0 if direct else -1.0
        self.tau_d = tau_d
        self.reset()

    def reset(self, u0: float = 0.0, y0: float | None = None):
        self.i = u0          # 积分项初值 = 当前输出（无扰切换）
        self.y_prev = y0
        self.d = 0.0

    def track(self, u_actual: float):
        """跟踪模式（影子 / 手动）：把积分项拉到实际输出，避免接管时跳变"""
        self.i = u_actual - self.d
        if self.y_prev is not None:
            pass

    def step(self, sp: float, y: float) -> float:
        e = self.sign * (sp - y)
        p = self.kp * e
        if self.y_prev is None: self.y_prev = y
        d_raw = -self.sign * self.kd * (y - self.y_prev) / self.Ts     # 微分作用于测量
        if self.tau_d > 0:
            a = self.Ts / (self.tau_d + self.Ts); self.d += a * (d_raw - self.d)
        else:
            self.d = d_raw
        self.y_prev = y
        u_raw = p + self.i + self.d
        u = min(max(u_raw, self.u_min), self.u_max)
        # 抗饱和：积分只在未饱和（或朝着退出饱和的方向）时累积
        if self.ki:
            self.i += self.ki * e * self.Ts + (u - u_raw) * 0.5     # back-calculation
        return u
