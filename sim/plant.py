"""
sim/plant.py —— 被控对象仿真器（L2 的核心）
=========================================
一个 Plant = 线性模型（N4SID / TF / SS 都行）+ 执行器行为 + 传感器行为 + 工作点。

    plant = Plant.load("sim/plant_n4sid.json")
    plant.reset()
    y = plant.step({"econtrol_pump_1": 25, "econtrol_eev_1": 60, ...})   # 一步 = Ts 秒
    # y = {"econtrol_fs_1": 3.21, "econtrol_em_1": 12.4, "tag_1785738730448": 0.31}

小白解释：
  线性模型只描述"平均"的因果关系；真实执行器会限速、有死区、走不到小数；真实传感器有噪声、
  分辨率有限。这些"不听话"的部分单独建模，叠在线性模型外面，这样后面训练出的控制器才不会
  在真机上"水土不服"。每一项都可以在 config.yaml: sim 段关掉或改数。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ------------------------------------------------------------
# 执行器：指令 → 实际位置
# ------------------------------------------------------------
@dataclass
class Actuator:
    lo: float = 0.0
    hi: float = 100.0
    rate: float | None = None        # 每秒最多走多少（None = 瞬间到位）
    lag_s: float = 0.0               # 一阶滞后时间常数（0 = 无）
    quant: float | None = None       # 分辨率（None = 连续）
    dead_zone: tuple[float, float] | None = None   # 在这个区间内位置变化对过程无效
    delay_steps: int = 0             # 指令纯延迟（通信 / PLC 扫描周期）
    backlash: float | None = None    # 回差（齿隙）：换向时指令先要走过这么多，阀芯才跟着动（9/30 B2：ETV1 约 3 个开度点，sim/etv1_valve_0930.json）
    pos: float = field(default=0.0, init=False)
    cmd: float = field(default=0.0, init=False)     # 最近一次（量化后的）指令：真机网关回读的 econtrol_* 就是指令值，不是物理位置
    _filt: float = field(default=0.0, init=False)
    _q: list = field(default_factory=list, init=False)
    _bl: float = field(default=0.0, init=False)

    def reset(self, pos: float):
        self.pos = self._filt = self.cmd = self._bl = float(np.clip(pos, self.lo, self.hi))
        self._q = [self.pos] * self.delay_steps

    def step(self, cmd: float, dt: float) -> float:
        cmd = float(np.clip(cmd, self.lo, self.hi))
        if self.delay_steps:
            self._q.append(cmd); cmd = self._q.pop(0)
        if self.quant:
            cmd = round(cmd / self.quant) * self.quant
        self.cmd = cmd
        if self.backlash:
            h = self.backlash / 2                    # 阀芯停在 [指令 − h, 指令 + h] 里就不动；被推出去才跟着走
            self._bl = float(np.clip(self._bl, cmd - h, cmd + h)); cmd = self._bl
        if self.rate is not None:
            step = self.rate * dt
            cmd = self.pos + np.clip(cmd - self.pos, -step, step)
        if self.lag_s > 0:
            a = dt / (self.lag_s + dt)
            self._filt += a * (cmd - self._filt)
            self.pos = self._filt
        else:
            self.pos = self._filt = cmd
        return self.pos

    def effective(self) -> float:
        """过程真正"感受到"的位置：死区内视为死区下沿"""
        if self.dead_zone and self.dead_zone[0] <= self.pos <= self.dead_zone[1]:
            return self.dead_zone[0]
        return self.pos


# ------------------------------------------------------------
# 传感器：真实值 → 测量值
# ------------------------------------------------------------
@dataclass
class Sensor:
    noise_std: float = 0.0
    quant: float | None = None
    delay_steps: int = 0
    update_every: int = 1            # 每几步刷新一次读数（干度 1.45 s 更新 → Ts=0.2 时填 7）
    lo: float | None = None
    hi: float | None = None
    _buf: list = field(default_factory=list, init=False)
    _k: int = field(default=0, init=False)
    _held: float = field(default=0.0, init=False)

    def reset(self, y: float):
        self._buf = [float(y)] * (self.delay_steps + 1)
        self._k = 0; self._held = float(y)

    def step(self, y_true: float, rng: np.random.Generator) -> float:
        self._buf.append(float(y_true))
        y = self._buf.pop(0)
        self._k += 1
        if self.update_every > 1 and self._k % self.update_every:
            return self._held                       # 还没到刷新时刻：保持上次读数
        if self.noise_std:
            y += rng.normal(0, self.noise_std)
        if self.quant:
            y = round(y / self.quant) * self.quant
        if self.lo is not None: y = max(y, self.lo)
        if self.hi is not None: y = min(y, self.hi)
        self._held = y
        return y


def add_input_delay(A, B, C, D, k: int, d: int):
    """给第 k 个输入加 d 拍纯滞后（状态空间增广：d 个移位寄存器）。
    原模型的第 k 列改由"滞后 d 拍的输入" z_d 驱动：x⁺ = A x + B_{-k} u + B_k z_d，z₁⁺ = u_k，z_{i+1}⁺ = z_i；y = C x + D_{-k} u + D_k z_d。
    9/23 假台：ETV1 → T8 有约 60 s 纯滞后，模型不含滞后时 MPC 以为"动了马上见效"→ 用力过猛 → 振荡。"""
    A, B, C, D = (np.asarray(M, float) for M in (A, B, C, D))
    if d <= 0: return A, B, C, D
    n, m, l = A.shape[0], B.shape[1], C.shape[0]
    A2 = np.zeros((n + d, n + d)); A2[:n, :n] = A; A2[:n, n + d - 1] = B[:, k]
    for i in range(1, d): A2[n + i, n + i - 1] = 1.0
    B2 = np.zeros((n + d, m)); B2[:n] = B; B2[:n, k] = 0.0; B2[n, k] = 1.0
    C2 = np.zeros((l, n + d)); C2[:, :n] = C; C2[:, n + d - 1] = D[:, k]
    D2 = D.copy(); D2[:, k] = 0.0
    return A2, B2, C2, D2


# ------------------------------------------------------------
# 被控对象
# ------------------------------------------------------------
class Plant:
    def __init__(self, A, B, C, D, Ts: float, in_tags: list[str], out_tags: list[str],
                 u0, us, y0, ys, actuators: dict[str, Actuator] | None = None,
                 sensors: dict[str, Sensor] | None = None, names: dict[str, str] | None = None, seed: int = 0,
                 input_curves: dict | None = None):
        self.A, self.B, self.C, self.D = (np.asarray(M, float) for M in (A, B, C, D))
        self.Ts = float(Ts)
        self.in_tags, self.out_tags = list(in_tags), list(out_tags)
        self.u0, self.us, self.y0, self.ys = (np.asarray(v, float) for v in (u0, us, y0, ys))
        self.act = {t: (actuators or {}).get(t, Actuator()) for t in self.in_tags}
        self.sen = {t: (sensors or {}).get(t, Sensor()) for t in self.out_tags}
        self.names = names or {}
        # 拉直换算（controllers/input_curve.py）：{tag: 曲线}。有曲线的执行器，模型（A/B/C/D、u0、us）里用的是新刻度 v = f(开度)，
        # 对外（指令、位置、仿真接口）仍是开度——换算只发生在 _u_norm 这一个地方，所以仿真台本身就是"弯"的
        from controllers.input_curve import InputCurve
        self.curves = {t: (c if isinstance(c, InputCurve) else InputCurve.from_dict(c)) for t, c in (input_curves or {}).items() if t in self.in_tags}
        self.u0_eng = np.array([float(self.curves[t].inv(self.u0[k])) if t in self.curves else self.u0[k] for k, t in enumerate(self.in_tags)])   # 工作点（开度单位）
        self.rng = np.random.default_rng(seed)
        self.n = self.A.shape[0]
        self.x = np.zeros(self.n)
        self.dist = np.zeros(len(self.out_tags))   # 输出端加性扰动（工程单位）
        self.u_off = np.zeros(len(self.in_tags))   # 执行器端加性扰动（工程单位）：过程"感受到"的位置 = 实际位置 + 偏移（仿真工作台的 u: 扰动用）
        self.t = 0.0
        self.y_true = self.y0.copy()

    # ---------- 状态 ----------
    def reset(self, u: dict[str, float] | None = None, steady: bool = True):
        """回到工作点；给了 u 就在该 u 下算稳态（steady=True），否则状态归零"""
        self.t = 0.0; self.dist[:] = 0; self.u_off[:] = 0
        u_vec = np.array([(u or {}).get(t, self.u0_eng[k]) for k, t in enumerate(self.in_tags)])
        for k, t in enumerate(self.in_tags):
            self.act[t].reset(u_vec[k])
        un = self._u_norm()
        if steady:
            self.x = np.linalg.solve(np.eye(self.n) - self.A, self.B @ un)   # x = A x + B u 的不动点
        else:
            self.x = np.zeros(self.n)
        self.y_true = self.y0 + self.ys * (self.C @ self.x + self.D @ un)
        for k, t in enumerate(self.out_tags):
            self.sen[t].reset(self.y_true[k])
        return self.measure(advance=False)

    def to_model(self, u_eng) -> np.ndarray:
        """开度（工程单位）向量 → 模型归一化输入（有拉直曲线的先换成新刻度）。回放 / 体检 / 观测器喂数据都走这里"""
        ue = np.asarray(u_eng, float).copy()
        for k, t in enumerate(self.in_tags):
            if t in self.curves: ue[..., k] = self.curves[t].fwd(ue[..., k])
        return (ue - self.u0) / self.us

    def _u_norm(self) -> np.ndarray:
        ue = np.array([self.act[t].effective() for t in self.in_tags]) + self.u_off
        ue = np.array([float(self.curves[t].fwd(ue[k])) if t in self.curves else ue[k] for k, t in enumerate(self.in_tags)])   # 开度 → 新刻度
        return (ue - self.u0) / self.us

    def step(self, u_cmd: dict[str, float]) -> dict[str, float]:
        """推进一步（Ts 秒）：执行器动 → 线性模型 → 传感器。返回测量值 {tag: value}"""
        for t in self.in_tags:
            if t in u_cmd:
                self.act[t].step(u_cmd[t], self.Ts)
            else:
                self.act[t].step(self.act[t].pos, self.Ts)
        un = self._u_norm()
        self.y_true = self.y0 + self.ys * (self.C @ self.x + self.D @ un) + self.dist
        self.x = self.A @ self.x + self.B @ un
        self.t += self.Ts
        return self.measure()

    def measure(self, advance: bool = True) -> dict[str, float]:
        out = {}
        for k, t in enumerate(self.out_tags):
            out[t] = self.sen[t].step(self.y_true[k], self.rng) if advance else self.sen[t]._buf[0]
        return out

    def positions(self) -> dict[str, float]:
        return {t: self.act[t].pos for t in self.in_tags}

    def commands(self) -> dict[str, float]:
        """指令回读（量化后）：闭环里 u_act 该用这个——真机读回来的 econtrol_* 是指令，物理位置带滞后/限速看不到"""
        return {t: self.act[t].cmd for t in self.in_tags}

    def add_disturbance(self, tag: str, value: float):
        """给某个输出加一个常值扰动（比如冷源温度变了）"""
        self.dist[self.out_tags.index(tag)] += value

    # ---------- 分析 ----------
    def dc_gain(self) -> np.ndarray:
        """稳态增益矩阵（工程单位：输出变化 / 输入变化）。有拉直曲线的输入：单位是"每单位新刻度"，要乘 curve.slope(u) 才是每 % 开度"""
        Kn = self.C @ np.linalg.solve(np.eye(self.n) - self.A, self.B) + self.D
        return Kn * self.ys[:, None] / self.us[None, :]

    def poles(self) -> np.ndarray:
        return np.linalg.eigvals(self.A)

    def describe(self) -> str:
        K = self.dc_gain()
        L = [f"Plant: {self.n} 阶，Ts={self.Ts}s，{len(self.in_tags)} 输入 → {len(self.out_tags)} 输出",
             f"  主导时间常数 ≈ {-self.Ts/np.log(np.max(np.abs(self.poles()))):.1f} s，{'稳定' if np.max(np.abs(self.poles()))<1 else '不稳定'}",
             "  稳态增益（工程单位）：" + "  ".join(f"{self.names.get(t,t):>8s}" for t in self.in_tags)]
        for r, t in enumerate(self.out_tags):
            L.append(f"    {self.names.get(t,t):>8s}  " + "  ".join(f"{K[r,c]:+8.4f}" for c in range(len(self.in_tags))))
        L.append("  执行器：" + "; ".join(f"{self.names.get(t,t)} 限速{a.rate} 滞后{a.lag_s}s" + (f" 死区{a.dead_zone}" if a.dead_zone else "") for t, a in self.act.items()))
        L.append("  传感器：" + "; ".join(f"{self.names.get(t,t)} 噪声σ={s.noise_std:.3g}" for t, s in self.sen.items()))
        return "\n".join(L)

    # ---------- 存取 ----------
    def save(self, path: str | Path):
        d = dict(A=self.A.tolist(), B=self.B.tolist(), C=self.C.tolist(), D=self.D.tolist(), Ts=self.Ts,
                 in_tags=self.in_tags, out_tags=self.out_tags, u0=self.u0.tolist(), us=self.us.tolist(),
                 y0=self.y0.tolist(), ys=self.ys.tolist(), names=self.names,
                 actuators={t: dict(lo=a.lo, hi=a.hi, rate=a.rate, lag_s=a.lag_s, quant=a.quant, dead_zone=a.dead_zone, delay_steps=a.delay_steps,
                                    **({"backlash": a.backlash} if a.backlash else {})) for t, a in self.act.items()},
                 sensors={t: dict(noise_std=s.noise_std, quant=s.quant, delay_steps=s.delay_steps, update_every=s.update_every, lo=s.lo, hi=s.hi) for t, s in self.sen.items()})
        if self.curves: d["input_curves"] = {t: c.to_dict() for t, c in self.curves.items()}
        Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> "Plant":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        acts = {t: Actuator(**{**a, "dead_zone": tuple(a["dead_zone"]) if a.get("dead_zone") else None}) for t, a in d["actuators"].items()}
        sens = {t: Sensor(**s) for t, s in d["sensors"].items()}
        return cls(d["A"], d["B"], d["C"], d["D"], d["Ts"], d["in_tags"], d["out_tags"], d["u0"], d["us"], d["y0"], d["ys"],
                   acts, sens, d.get("names"), seed, d.get("input_curves"))
