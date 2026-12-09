"""
controllers/mpc.py —— 线性 MPC（模型预测控制），带约束、偏移消除
=========================================
小白解释：
  PID 只看"现在差多少"；MPC 拿着模型往前算 Np 步"如果我这样动，未来会怎样"，
  在满足约束（执行器上下限、速率、被控量上下限）的前提下，选一串最优动作，只执行第一步，下一拍重来。
  多个执行器、多个被控量一起算，天然处理耦合——这正是 RGA 说"耦合强"时该用的东西。

  组成：
    ① 预测模型      来自 sim/plant_n4sid.json 的 A/B/C/D（归一化单位）
    ② 状态观测器    稳态 Kalman 滤波 + 输出扰动积分（保证稳态无偏差，模型不准也能拉回设定值）
    ③ QP 求解       OSQP。变量 = 未来 Nc 步的 Δu + 输出软约束松弛量
    ④ 约束          u ∈ [min,max]、|Δu| ≤ rate·Ts（默认直接读 safety.yaml）、y ∈ [min,max]（软）

    mpc = MPC.from_plant_json("sim/plant_n4sid.json", Np=30, Nc=8)
    mpc.reset(u_now)                          # 无扰切换
    u = mpc.step(y_meas, sp)                  # 都是 {tag: value} 工程单位
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp
import yaml
from scipy.linalg import solve_discrete_are

ROOT = Path(__file__).parent.parent


class MPC:
    def __init__(self, A, B, C, D, Ts: float, in_tags: list[str], out_tags: list[str], u0, us, y0, ys,
                 Np: int = 30, Nc: int = 8, Q: dict[str, float] | None = None, R: dict[str, float] | None = None,
                 u_bounds: dict[str, tuple] | None = None, du_max: dict[str, float] | None = None,
                 y_bounds: dict[str, tuple] | None = None, slack_weight: float = 1e4,
                 kf_q: float = 1e-3, kf_r: float = 1e-2, kf_qd: float = 1e-2,
                 hold: dict[str, float] | None = None, hold_ref: dict[str, float] | None = None,
                 u_cost: dict[str, float] | None = None,
                 zone: dict[str, float] | None = None, zone_q_in: float | dict[str, float] = 0.1,
                 quant: dict[str, float] | None = None, ref_traj: bool = False, pairing: dict[str, str] | None = None,
                 input_curves: dict | None = None, load_model: dict | None = None, aux_meas: dict | None = None,
                 load_hold_pred: bool = False, ddu: float = 0.0):
        """zone：区间控制 {tag: 半带宽（工程单位）}——目标 ± 带宽内只留 Q·zone_q_in 的小权重（轻轻往中间拉，不追噪声），
        出带才按原 Q 用力拉回（用第二组松弛变量 eps_z 实现：Σ Q·eps_z²，eps_z = 出带的量）。没写的 CV = 点控制（原样）。
        hold：「回基准」惩罚 {tag: 权重}——备用手（如旁通阀）平时待在基准位 hold_ref[tag]（默认工作点），
        只有主手不够用、跟踪代价大于这个惩罚时才动；主手一恢复它就回去（阀位控制 / 量程扩展）。
        kf_qd：观测器"多信测量"的程度，可按被控量给 {tag: qd}（analysis/qd_tune.py 用真机回放定）。
        quant：{tag: 档距（工程单位）}——执行器只认离散档（如变频器整数 Hz）。当成优化约束处理：本拍要写出去的第一步动作必须落在档上。
          做法 = 先解松弛 QP 得连续值，取它上下相邻的两档，各固定为第一步再解一次 QP，取目标函数值小的那个（第一步整数、其余步连续的精确解）。
          不用回差 / 滞回这类规则：两档代价接近时，Δu 权重 R 自然让它不换档。
        ref_traj：参考轨迹。设定值变了不一步跳，而是一条一阶指数曲线 r(t) = sp − (sp − r0)·e^(−t/τ) 铺满整个预测域，MPC 追这条线。
          τ 不用人填：τ = 这次要走的距离 ÷ 该量每秒最多能变多少（主手限速 × 稳态增益）——开头的斜率正好是设备给得出的，之后放缓，
          控制器不会被逼到限速上冲过头。轨迹只跟设定值走、不跟测量值走：抗扰速度不变。启动时轨迹从当前测量值出发。
        pairing：{cv: 主手 mv}，算 τ 用；没给的 CV 用"最快的那只手"。
        input_curves：拉直换算 {tag: 曲线}（controllers/input_curve.py；plant_n4sid.json 的 input_curves 自动带进来）。
          模型里这只手用新刻度 v = f(开度)；对外接口（u_now / u_actual / 返回值 / 边界 / 限速 / hold_ref）一律是开度。
          换算只在进出口：读进来 f，写出去 f⁻¹；边界按 f 换；限速每拍按当前开度的坡度 |f'(u)| 换——都是公式，没有 if。
        load_model：看不见的负载（A4，"提前量"）{"gain": {cv: 每单位负载变多少（工程单位）}, "delay_s": {cv: 纯滞后}, "tau_s": {cv: 一阶惯性},
          "q": 负载每拍随机游走方差, "leak_s": w 自己泄掉的时间常数（默认 600 s）}。观测器多一个负载状态 w，按这组动态同时影响各 CV：ΔP 几秒就变、T8 要等约 1 min。
          ΔP 一跳，观测器就推出 w 变了，预测里 T8 过一会儿会跟着变 → ETV1 提前动，不用等 T8 自己变。
          None = 没有这个状态（和原来一样）。增益来自 analysis/load_ident_0924.py（sim/load_model.json）。
        aux_meas：额外的"负载测量"（9/28 晚，analysis/load_signal_screen.py：P15−P16 气相集管上下静压差，泵几乎不动它、负载一变它就变）
          {"tags": [...], "gain": {tag: 每单位负载 w 变多少（工程单位）}, "r": {tag: 测量噪声方差}, "qb": {tag: 自身零点漂移的随机游走方差},
           "u_gain": {tag: {执行器: 每单位（有拉直曲线的按新刻度）让它变多少}}（可选，实测稳态灵敏度；不扣的话 ETV1 自己的动作会被当成负载，正反馈）}。
          只进观测器、帮着估 w，不是被控量、不进 QP；每个信号各带一个零点状态 b（长期偏差归 b，负载归 w：w 会泄掉、b 不会，所以分得开）。
          step / observe 的 y_meas 里要带这些 tag。None = 没有（矩阵和原来完全一样）。
        load_hold_pred：10/16 DP1。负载状态 w 在观测器里照旧按 leak_s 泄掉（不然和 d 分不清），但做预测时 w 保持当前值——
          和输出扰动 d 一样"按现在的样子延续"。不开时预测里 w 也泄，而 d 不跟着补，预测就会以为负载的影响会自己消失
          （10/15 降到 70 V 后负载估计 −9 ~ −12，ΔP 预测偏高 1.4–1.8 kPa，控制器以为 ΔP 会自己回来）。False = 和原来一样。"""
        self.A, self.B, self.C, self.D = (np.asarray(M, float) for M in (A, B, C, D))
        self.Ts, self.Np, self.Nc = float(Ts), int(Np), int(Nc)
        self.ddu = float(ddu)                  # 11/26：动作加速度惩罚 ρ·Σ(Δu_k − Δu_{k−1})²；0 = 原样（只罚速度 R，不罚反向）
        self._u_prevprev = None                # 上一拍的上一拍位置，用来算 Δu_{−1}
        self.in_tags, self.out_tags = list(in_tags), list(out_tags)
        self.u0, self.us, self.y0, self.ys = (np.asarray(v, float) for v in (u0, us, y0, ys))
        from controllers.input_curve import InputCurve
        self.curves = {t: (c if isinstance(c, InputCurve) else InputCurve.from_dict(c)) for t, c in (input_curves or {}).items() if t in self.in_tags}
        self.u0_eng = np.array([float(self.curves[t].inv(self.u0[k])) if t in self.curves else self.u0[k] for k, t in enumerate(self.in_tags)])
        n, m, l = self.A.shape[0], self.B.shape[1], self.C.shape[0]
        self.n, self.m, self.l = n, m, l
        # 权重（归一化单位下；Q 按 CV，R 按 Δu）
        self.Q = np.diag([(Q or {}).get(t, 1.0) for t in out_tags])
        zn = zone or {}
        self.zone_hw = np.array([zn[t] / self.ys[k] if (t in zn and zn[t] is not None) else np.inf for k, t in enumerate(out_tags)])  # 半带宽（σ 单位），inf = 点控制
        self.has_zone = bool(np.any(np.isfinite(self.zone_hw)))
        if self.has_zone:
            self.Qz = np.diag([self.Q[k, k] if np.isfinite(self.zone_hw[k]) else 0.0 for k in range(l)])   # 出带惩罚 = 原 Q
            for k in range(l):
                if np.isfinite(self.zone_hw[k]): self.Q[k, k] *= float(zone_q_in.get(out_tags[k], 0.1) if isinstance(zone_q_in, dict) else zone_q_in)   # 带内小权重（可按 CV 给；0 = 带内完全不管，纯范围约束）
        self.R = np.diag([(R or {}).get(t, 0.1) for t in in_tags])
        self.slack_w = slack_weight
        self.Wh = np.diag([(hold or {}).get(t, 0.0) for t in in_tags])                                   # 回基准权重（归一化单位）
        self.u_hold = self.to_model(np.array([(hold_ref or {}).get(t, self.u0_eng[k]) for k, t in enumerate(in_tags)]))   # hold_ref 是开度
        self.u_cost = np.array([(u_cost or {}).get(t, 0.0) for t in in_tags])                          # 经济项：每步 Σ c·u（归一化单位；正 = 这只手越小越省，如泵能耗）
        # 约束（工程单位 → 归一化）
        ub = u_bounds or {}
        e_lo = np.array([ub.get(t, (-np.inf, np.inf))[0] for t in in_tags], float); e_hi = np.array([ub.get(t, (-np.inf, np.inf))[1] for t in in_tags], float)
        self.u_lo, self.u_hi = (e_lo - self.u0) / self.us, (e_hi - self.u0) / self.us
        for k, t in enumerate(in_tags):                                                         # 有曲线的手：两端各自换成新刻度（曲线单调，小的是下界）
            if t in self.curves:
                self.u_lo[k], self.u_hi[k] = -np.inf, np.inf                                     # 只有一边有界时不换（safety.yaml 的可写点都两边有界）
            if t in self.curves and np.isfinite(e_lo[k]) and np.isfinite(e_hi[k]):
                a, b =self.to_model(np.where(np.arange(len(in_tags)) == k, e_lo[k], self.u0_eng))[k], self.to_model(np.where(np.arange(len(in_tags)) == k, e_hi[k], self.u0_eng))[k]
                self.u_lo[k], self.u_hi[k] = min(a, b), max(a, b)
        self.u_eng_lo = np.array([ub.get(t, (-np.inf, np.inf))[0] for t in in_tags])   # 工程单位边界：出口再裁一次，防止归一化来回算出 -7e-15 这种"越界"
        self.u_eng_hi = np.array([ub.get(t, (-np.inf, np.inf))[1] for t in in_tags])
        dm = du_max or {}
        self.rate_eng = np.array([dm.get(t, np.inf) for t in in_tags], float)                   # 开度单位的每秒限速
        self.du = self._du_at(self.u0_eng)
        yb = y_bounds or {}
        # 11/17：null 表示"该侧不设限"（config analysis.mpc_y_bounds 的写法）。原来是直接减，None 会抛 TypeError
        #   让 build() 起不来；现在显式换成 ±inf，和 y_bounds 注释里的语义一致。
        self.y_lo = np.array([((yb.get(t, (-np.inf, np.inf))[0] if yb.get(t, (-np.inf, np.inf))[0] is not None else -np.inf) - self.y0[k]) / self.ys[k] for k, t in enumerate(out_tags)])
        self.y_hi = np.array([((yb.get(t, (-np.inf, np.inf))[1] if yb.get(t, (-np.inf, np.inf))[1] is not None else np.inf) - self.y0[k]) / self.ys[k] for k, t in enumerate(out_tags)])
        self._y_lo0, self._y_hi0 = self.y_lo.copy(), self.y_hi.copy()                      # 未收缩的原值（set_tightening 从这里重算，可反复开关）
        self._tight: dict[str, tuple[float, float]] = {}                                   # 约束收缩量（工程单位）：{tag: (抬下界, 收上界)}
        self._igate = None                                                                 # 新息门控（默认关，set_innov_gate 打开）

        self.quant = {t: float(q) for t, q in (quant or {}).items() if t in in_tags and q}          # 离散档执行器 {tag: 档距（工程单位）}
        self.ref_traj = bool(ref_traj); self.pairing = dict(pairing or {})
        Kn = self.C @ np.linalg.solve(np.eye(n) - self.A, self.B) + self.D                        # 归一化稳态增益
        rate_n = np.where(np.isfinite(self.du), self.du, 0.0) / self.Ts                             # 每只手每秒最多走多少（归一化）；固定的手 = 0
        self.v_max = np.zeros(l)
        for k, cv in enumerate(out_tags):
            mv = self.pairing.get(cv)
            cand = [in_tags.index(mv)] if mv in in_tags else range(m)
            self.v_max[k] = max((rate_n[i] * abs(Kn[k, i]) for i in cand), default=0.0)
        self.r_ref = None; self.r_target = None; self.tau_ref = np.full(l, self.Ts)
        self.kf_q, self.kf_r = float(kf_q), float(kf_r)
        self.qd = np.array([float(kf_qd.get(t, 3e-3)) for t in out_tags]) if isinstance(kf_qd, dict) else np.full(l, float(kf_qd))   # 每个被控量各自的扰动噪声（analysis/qd_tune.py 用真机回放定）
        self.load_hold_pred = bool(load_hold_pred)
        self._build_load(load_model)
        self._build_aux(aux_meas)
        self._build_observer(kf_q, kf_r, self.qd)
        self._build_prediction()
        self.reset()

    # ---------- 拉直换算（开度 ↔ 模型归一化） ----------
    def to_model(self, u_eng) -> np.ndarray:
        """开度向量（或 N×m 矩阵）→ 模型归一化输入"""
        ue = np.array(u_eng, float, copy=True)
        for k, t in enumerate(self.in_tags):
            if t in self.curves: ue[..., k] = self.curves[t].fwd(ue[..., k])
        return (ue - self.u0) / self.us

    def to_eng(self, u_n) -> np.ndarray:
        """模型归一化输入 → 开度"""
        ue = np.asarray(u_n, float) * self.us + self.u0
        for k, t in enumerate(self.in_tags):
            if t in self.curves: ue[..., k] = self.curves[t].inv(ue[..., k])
        return ue

    def _du_at(self, u_eng) -> np.ndarray:
        """本拍每只手最多动多少（归一化）：开度限速 × 当前开度处的坡度 |f'(u)|（没曲线的坡度 = 1）"""
        sl = np.array([abs(float(self.curves[t].slope(u_eng[k]))) if t in self.curves else 1.0 for k, t in enumerate(self.in_tags)])
        return np.where(np.isfinite(self.rate_eng), self.rate_eng * sl, np.inf) * self.Ts / self.us

    # ---------- 构造 ----------
    @classmethod
    def from_plant_json(cls, path: str | Path, safety_yaml: str | Path | None = ROOT / "safety/safety.yaml", mvs: list[str] | None = None,
                        rate_override: dict[str, float] | None = None, bounds_override: dict[str, tuple] | None = None, lo_widen: dict[str, float] | None = None, **kw) -> "MPC":
        """mvs：允许 MPC 动的执行器；不在名单里的执行器每拍变化量限 0（固定在当前值 / 工作点，影子模式下跟随人工实际值）。
        None = 全部都动。"""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        ub, dm = {}, {}
        if safety_yaml and Path(safety_yaml).exists():
            SY = yaml.safe_load(Path(safety_yaml).read_text(encoding="utf-8"))["safety"]; S = SY["writable"]
            for t in d["in_tags"]:
                s = S.get(t, {})
                ub[t] = (s.get("min", -np.inf) if s.get("min") is not None else -np.inf, s.get("max", np.inf) if s.get("max") is not None else np.inf)
                if s.get("max_rate"): dm[t] = s["max_rate"] * 0.95        # 留 5% 余量，免得 QP 数值误差被安全壳判成超速
            # 联锁里 "require: <执行器> >= v / <= v" 的，运行期间当硬边界（比如泵运行时 EEV-1 ≥ 10），MPC 提前知道就不会去撞
            import re
            for il in SY.get("interlocks") or []:
                m = re.match(r"\s*(\S+)\s*(>=|<=|>|<)\s*([-\d.]+)", il.get("require", ""))
                if m and m.group(1) in d["in_tags"]:
                    t, op, v = m.group(1), m.group(2), float(m.group(3)); lo, hi = ub[t]
                    ub[t] = (max(lo, v), hi) if op in (">=", ">") else (lo, min(hi, v))
        for t, a in d["actuators"].items():           # 执行器自身范围也算进去
            lo, hi = ub.get(t, (-np.inf, np.inf)); ub[t] = (max(lo, a["lo"]), min(hi, a["hi"]))
        for t, v in (lo_widen or {}).items():          # 10/10 C1 ②：上台临时放低下限（loop.py --etv1-min），安全壳 / 模型执行器范围里的下限一起放；只会放宽下限
            if t in ub: ub[t] = (min(ub[t][0], float(v)), ub[t][1])
        for t, (blo, bhi) in (bounds_override or {}).items():   # 控制器自己的范围（只能比安全壳更窄，比如"建模数据覆盖过的范围"）
            if t in d["in_tags"]:
                lo, hi = ub.get(t, (-np.inf, np.inf)); ub[t] = (max(lo, float(blo)), min(hi, float(bhi)))
        for t, r in (rate_override or {}).items():         # 控制器自己的限速（只能比安全壳更紧）
            if t in d["in_tags"]: dm[t] = min(dm.get(t, np.inf), float(r))
        if mvs is not None:
            for t in d["in_tags"]:
                if t not in mvs: dm[t] = 0.0
        kw.setdefault("u_bounds", ub); kw.setdefault("du_max", dm); kw.setdefault("input_curves", d.get("input_curves"))
        return cls(d["A"], d["B"], d["C"], d["D"], d["Ts"], d["in_tags"], d["out_tags"], d["u0"], d["us"], d["y0"], d["ys"], **kw)

    def _build_load(self, lm: dict | None):
        """负载状态块 z = [w; 每个受影响 CV 的延迟寄存器…; 一阶惯性]：w 随机游走，经"纯滞后 + 一阶"进 CV（归一化单位）。
        没有 load_model → 0 维（整套矩阵和原来一样）"""
        l = self.l; lm = lm or {}; g = lm.get("gain") or {}
        cvs = [(k, t) for k, t in enumerate(self.out_tags) if g.get(t)]
        dl = {t: max(int(round(float((lm.get("delay_s") or {}).get(t, 0)) / self.Ts)) - 1, 0) for _, t in cvs}   # 惯性本身占 1 拍
        nz = (1 + sum(dl[t] + 1 for _, t in cvs)) if cvs else 0
        AL, CL = np.zeros((nz, nz)), np.zeros((l, nz))
        # w 慢慢"泄掉"（leak_s，默认 600 s）：长期偏差 w 和输出扰动 d 效果一样、观测器分不清（不可观测，Kalman 无解）；
        # 泄掉后：负载刚变的几分钟算给 w（用来提前量），之后长期偏差逐步交还给 d
        if nz: AL[0, 0] = np.exp(-self.Ts / float(lm.get("leak_s", 600.0)))
        i = 1
        for k, t in cvs:
            src = 0
            for _ in range(dl[t]): AL[i, src] = 1.0; src = i; i += 1                     # 移位寄存器：纯滞后
            a = np.exp(-self.Ts / max(float((lm.get("tau_s") or {}).get(t, self.Ts)), 1e-6))
            AL[i, i], AL[i, src] = a, 1 - a; CL[k, i] = float(g[t]) / self.ys[k]; i += 1    # 一阶惯性 → CV（工程增益换归一化）
        self.nz, self.AL, self.CL, self.q_load = nz, AL, CL, float(lm.get("q", 0.0))
        self.AL_pred = AL.copy()                                                            # 预测用的负载动态：load_hold_pred 时 w 不泄（观测器仍用 AL）
        if nz and getattr(self, "load_hold_pred", False): self.AL_pred[0, 0] = 1.0

    def _build_aux(self, am: dict | None):
        """额外负载测量：a = gain·w + b + 噪声（工程单位，不归一化）。b = 该信号自己的零点，随机游走。没有 = 0 维"""
        am = am or {}; tags = list(am.get("tags") or [])
        self.aux_tags, self.na = tags, len(tags)
        self.CLa = np.zeros((self.na, self.nz)); self.CLa[:, :1] = np.array([float(am["gain"][t]) for t in tags])[:, None]   # 只看 w 本身（这类信号几秒就跟上负载）
        self.aux_r = np.array([float(am["r"][t]) for t in tags]); self.aux_qb = np.array([float(am["qb"][t]) for t in tags])
        ug = am.get("u_gain") or {}
        self.Da = np.array([[float((ug.get(t) or {}).get(i, 0.0)) * self.us[k] for k, i in enumerate(self.in_tags)] for t in tags]).reshape(self.na, self.m)   # 执行器 → 该信号（工程单位 / 归一化输入）

    @property
    def d_est(self) -> np.ndarray:
        """输出扰动 d（σ 单位）：真台比模型高多少（不含负载状态）"""
        return self.xa[self.n:self.n + self.l]

    @property
    def load_est(self) -> float:
        """观测器估出来的负载变化（load_model 的单位：现用 ΔP 等效 kPa）；没有负载状态 = nan"""
        return float(self.xa[self.n + self.l]) if self.nz else float("nan")

    def _build_observer(self, q, r, qd):
        """增广系统 [x; d; z]，d 为输出常值扰动（随机游走），z 为负载状态块（可为 0 维）→ 稳态 Kalman 增益"""
        n, l, nz, na = self.n, self.l, self.nz, self.na
        N = n + l + nz + na                                                                      # 增广状态 [x; d; z; b]（b = 额外负载测量的零点，没有就 0 维）
        Aa = np.eye(N); Aa[:n, :n] = self.A; Aa[n + l:n + l + nz, n + l:n + l + nz] = self.AL
        Ca = np.hstack([self.C, np.eye(l), self.CL, np.zeros((l, na))])                           # 被控量的输出
        Cm = np.vstack([Ca, np.hstack([np.zeros((na, n + l)), self.CLa, np.eye(na)])])           # 观测器实际用的测量 = 被控量 + 额外负载测量
        qz = [self.q_load] + [1e-10] * (nz - 1) if nz else []                                   # 只有 w 本身有随机游走；寄存器 / 惯性给极小值保证数值可解
        Qa = np.diag([q] * n + list(np.broadcast_to(qd, (l,))) + qz + list(self.aux_qb)); Ra = np.diag([r] * l + list(self.aux_r))
        P = solve_discrete_are(Aa.T, Cm.T, Qa, Ra)
        self.L = P @ Cm.T @ np.linalg.inv(Cm @ P @ Cm.T + Ra)
        S = Cm @ P @ Cm.T + Ra                                                        # 新息协方差（稳态）：门控要按它标度，不能按原始幅值设阈值
        self.S_innov = S
        self.innov_sd = np.sqrt(np.maximum(np.diag(S), 1e-12))                        # 只用对角：一个通道的野值不该把别的通道也一起压掉
        self.Aa, self.Ca, self.Cm = Aa, Ca, Cm
        self.Ba = np.vstack([self.B, np.zeros((l + nz + na, self.B.shape[1]))])
        self.Dm = np.vstack([self.D, self.Da])

    def _meas(self, y_meas: dict[str, float]) -> np.ndarray:
        """观测器的测量向量：被控量（归一化）+ 额外负载测量（工程单位）"""
        return np.concatenate([(np.array([y_meas[t] for t in self.out_tags]) - self.y0) / self.ys, [float(y_meas[t]) for t in self.aux_tags]])

    def _correct(self, y_meas: dict[str, float]):
        """观测器一拍：先用上一拍 u 预测，再用本拍测量校正；last_innov 只留被控量那几个（对外接口不变）"""
        self.xa = self.Aa @ self.xa + self.Ba @ self.u_prev
        innov = self._meas(y_meas) - self.Cm @ self.xa - self.Dm @ self.u_prev
        self.last_innov_raw = innov.copy()
        innov = self._gate_innov(innov)
        self.xa = self.xa + self.L @ innov
        self.last_innov, self.last_innov_aux = innov[:self.l], innov[self.l:]
        return innov[:self.l]

    # ---------- 新息门控（观测器抗野值，11/15） ----------
    def set_innov_gate(self, spec: dict | None = None):
        """按**归一化新息**判野值，阈值逐通道给。None = 关闭（默认）。

        spec = dict(persist=2, channels={tag: (k1, k2), ...})
          channels 只写要门控的通道；没写的通道原样（不门控）。
          channels 也可以给 [tag,...]（此时用 spec 里的全局 k1/k2），或省略（= 全部通道用全局阈值）。

        为什么必须归一化：各通道噪声量级差几十倍（压差 r=0.5、温度 r=0.01），
        按工程幅值设阈值等于只给压差设阈值；而 S = Cm·P·Cmᵀ + R 已经把"这台观测器认为
        多大的新息算正常"编码进去了，z = ν / √diag(S) 在模型对、无故障时是单位方差的。
        只用对角（不做完整白化）：完整白化会把一个通道的野值摊到相关通道上，
        P7 跳一下连带把 TS6 的新息也压掉，那是拿保护换"数学漂亮"。

        为什么阈值必须逐通道、而且必须从日志标定（analysis/innov_stats_1115.py --emit）：
        真台日志里 TS6 的 |z| 平时就有 3.5（模型失配），若按"3σ 就压"，门控从第一拍就半开，
        控制器轨迹整体跑偏——这不是抗野值，是偷偷改了观测器增益。所以 k1 取该通道
        |z| 的 P99.9，保证正常工况下门控一次都不触发（可用"开门控 vs 不开"逐拍相同来验证）。

        区分野值与真突变靠持续性（不能靠幅值）：
          ① |z| ≤ k1        正常，全信；
          ② k1 < |z| ≤ k2   Huber：权重 k1/|z|（可疑但不全丢）；
          ③ |z| > k2        单点跳 = 野值，权重 0（本拍不采信，状态按预测走）；
                            连续 persist 拍同号 → 认定真突变，恢复全信。
        代价：真突变晚 persist−1 拍（默认 1 拍）进入观测器。k2 要取到"物理上不可能"的量级。
        """
        if not spec:
            self._igate = None
            return self
        g = dict(k1=3.0, k2=6.0, persist=2)
        g.update(spec)
        n = self.Cm.shape[0]
        tags = [self.out_tags[k] for k in getattr(self, "mi", range(self.l))]          # 观测器实际吃的测量（V3 有复制行，mi 才是真测量）
        ch = g.pop("channels", None)
        k1 = np.full(n, np.inf); k2 = np.full(n, np.inf)                               # inf = 该通道不门控
        if isinstance(ch, dict):                                                       # 逐通道阈值：{tag: (k1, k2)}，只有写了的通道才开
            for t, v in ch.items():
                if t not in tags: continue
                a, b = (v, v) if np.isscalar(v) else v[:2]
                i = tags.index(t); k1[i], k2[i] = float(a), float(b)
        else:
            sel = set(ch) if ch else set(tags)
            for i, t in enumerate(tags):
                if t in sel:
                    k1[i], k2[i] = float(g["k1"]), float(g["k2"])
        self._igate = dict(persist=int(g["persist"]))
        self._igate_k1, self._igate_k2 = k1[:n], k2[:n]
        self._igate_on = np.isfinite(k1[:n])
        self._igate_run = np.zeros(n, int)
        self._igate_sign = np.zeros(n)
        self._igate_w = np.ones(n)
        return self

    def _gate_innov(self, innov: np.ndarray) -> np.ndarray:
        """返回加权后的新息（权重作用在原始新息上 ≡ 缩放该通道的卡尔曼增益）；诊断量存 _igate_w / last_z。"""
        if self._igate is None:
            self.last_gate_w = None
            return innov
        m = len(innov); out = innov.copy(); w = np.ones(m)
        z = innov / (self.innov_sd[:m] if len(self.innov_sd) >= m else np.resize(self.innov_sd, m))
        per = int(self._igate["persist"])
        for i in np.nonzero(self._igate_on[:m])[0]:
            zi, a, k1, k2 = float(z[i]), abs(float(z[i])), self._igate_k1[i], self._igate_k2[i]
            s = 1.0 if zi >= 0 else -1.0
            if a <= k1:                                                              # 正常：清零连续计数
                self._igate_run[i], self._igate_sign[i] = 0, 0.0
                continue
            if self._igate_sign[i] == s:
                self._igate_run[i] += 1
            else:
                self._igate_sign[i], self._igate_run[i] = s, 1
            if a <= k2:
                w[i] = k1 / a                                                        # Huber
            else:
                w[i] = 1.0 if self._igate_run[i] >= per else 0.0                      # 单点跳丢、连续同号收
        self._igate_w, self.last_z = w, z
        return innov * w

    def _build_prediction(self):
        """Y = F·xa + G_u·u_prev + G_du·ΔU ；ΔU 是 Nc 步（之后保持）"""
        n, m, l, Np, Nc = self.n, self.m, self.l, self.Np, self.Nc
        A, B, C, D = self.A, self.B, self.C, self.D
        # 输出对状态 / 对历史输入 / 对 Δu 的响应
        F = np.zeros((Np * l, n + l + self.nz + self.na)); Gu = np.zeros((Np * l, m)); Gd = np.zeros((Np * l, Nc * m))
        Ak = np.eye(n)
        # 冲激（阶跃）响应系数：y_k 对 u 阶跃的响应 S_k = C Σ_{i<k} A^i B + D
        S = [D.copy()]
        acc = np.zeros((n, m))
        for k in range(1, Np + 1):
            acc = acc + Ak @ B; Ak = Ak @ A
            S.append(C @ acc + D)
        Ak = np.eye(n); ALk = np.eye(self.nz)
        for k in range(Np):
            Ak = Ak @ A; ALk = ALk @ self.AL_pred
            F[k * l:(k + 1) * l, :n] = C @ Ak
            F[k * l:(k + 1) * l, n:n + l] = np.eye(l)
            F[k * l:(k + 1) * l, n + l:n + l + self.nz] = self.CL @ ALk                 # 负载状态往后走：ΔP 马上、T8 约 1 min 后才受影响（提前量就在这里）
            Gu[k * l:(k + 1) * l] = S[k + 1]
            for j in range(min(k + 1, Nc)):
                Gd[k * l:(k + 1) * l, j * m:(j + 1) * m] = S[k + 1 - j]
        self.F, self.Gu, self.Gd = F, Gu, Gd
        # QP 常量部分：变量 z = [ΔU (Nc·m); eps (Np·l)]
        Qbar = np.kron(np.eye(Np), self.Q); Rbar = np.kron(np.eye(Nc), self.R)
        nzz = Np * l if self.has_zone else 0                      # 区间控制的第二组松弛 eps_z（出带量）
        nz = Nc * m + Np * l + nzz
        H = np.zeros((nz, nz))
        T = np.kron(np.tril(np.ones((Nc, Nc))), np.eye(m))
        Whbar = np.kron(np.eye(Nc), self.Wh)                     # 每一步的 u 离基准位的惩罚：Σ (u_prev + TΔU − u_hold)ᵀ Wh (…)
        H[:Nc * m, :Nc * m] = Gd.T @ Qbar @ Gd + Rbar + T.T @ Whbar @ T
        if self.ddu > 0:                                          # 11/26：动作加速度惩罚 ρ·‖D·ΔU − d‖²，D = kron(下双对角, I_m)
            D1 = np.eye(Nc) - np.eye(Nc, k=-1)                    # ΔΔu_k = Δu_k − Δu_{k−1}（k=0 时减上一拍实际动作 d）
            self._Dm = np.kron(D1, np.eye(m))
            H[:Nc * m, :Nc * m] += 2.0 * self.ddu * (self._Dm.T @ self._Dm)
        H[Nc * m:Nc * m + Np * l, Nc * m:Nc * m + Np * l] = np.diag(np.tile(np.broadcast_to(np.asarray(self.slack_w, float), (l,)), Np))   # 11/10：越线代价可按输出各取一个数（标量 = 全部一样，原样）
        if self.has_zone: H[Nc * m + Np * l:, Nc * m + Np * l:] = np.kron(np.eye(Np), self.Qz)
        self.Whbar, self.Th, self.nzz = Whbar, T, nzz
        self.H = sp.csc_matrix(H + 1e-9 * np.eye(nz)); self.Qbar = Qbar
        self._q_diag = np.diag(Qbar).copy()                       # 对角权重向量（避免每拍稠密 Npl×Npl 矩阵乘）
        self._q_nz = np.nonzero(self._q_diag > 0)[0]
        # 约束矩阵：ΔU 上下限；U = u_prev + T·ΔU 上下限；Y − eps ≤ y_hi, Y + eps ≥ y_lo
        T = np.kron(np.tril(np.ones((Nc, Nc))), np.eye(m))
        I_eps = np.eye(Np * l)
        Z = np.zeros((Np * l, nzz)); Zu = np.zeros((Nc * m, nzz))
        rows = [
            np.hstack([np.eye(Nc * m), np.zeros((Nc * m, Np * l)), Zu]),  # ΔU
            np.hstack([T, np.zeros((Nc * m, Np * l)), Zu]),                # U − u_prev
            np.hstack([Gd, -I_eps, Z]),                                    # Y − eps ≤ y_hi
            np.hstack([Gd, I_eps, Z]),                                     # Y + eps ≥ y_lo
            np.hstack([np.zeros((Np * l, Nc * m)), I_eps, Z]),             # eps ≥ 0
        ]
        if self.has_zone:
            rows += [np.hstack([Gd, Z, -I_eps]),                           # Y − eps_z ≤ sp + 带宽
                     np.hstack([Gd, Z, I_eps]),                            # Y + eps_z ≥ sp − 带宽
                     np.hstack([np.zeros((Np * l, Nc * m)), Z, I_eps])]    # eps_z ≥ 0
        self.Acon = sp.csc_matrix(np.vstack(rows)); self.T = T
        self.prob = None

    # ---------- 运行 ----------
    def reset(self, u_now: dict[str, float] | None = None, y_now: dict[str, float] | None = None):
        self.xa = np.zeros(self.n + self.l + self.nz + self.na)
        self.u_prev = np.zeros(self.m) if u_now is None else self.to_model(np.array([u_now[t] for t in self.in_tags]))
        self._u_prevprev = self.u_prev.copy()        # ΔΔu 的起点：第一拍把"上一拍没动作"当成初值
        # 初始状态 = 当前输入下模型的稳态 x_ss（不是 0！x 从 0 出发会让"自由响应"在预测域里大幅漂移，控制器第一拍就猛冲——
        # 9/17 真机每次启动/重启 FS-1 都先窜 0.3~0.6 就是这个；9/18 修）；初始输出扰动 d = 测量 − 模型稳态输出
        self.xa[:self.n] = np.linalg.solve(np.eye(self.n) - self.A, self.B @ self.u_prev)
        if y_now is not None:
            yn = (np.array([y_now[t] for t in self.out_tags]) - self.y0) / self.ys
            self.xa[self.n:self.n + self.l] = yn - (self.C @ self.xa[:self.n] + self.D @ self.u_prev)
            self.xa[self.n + self.l + self.nz:] = np.array([float(y_now.get(t, 0.0)) for t in self.aux_tags]) - self.Da @ self.u_prev   # 额外负载测量：当前读数（扣掉执行器那份）就是零点，负载变化 w 从 0 起算
        self.last = {}; self.last_quant = {}
        self.r_ref = None; self.r_target = None                                                     # 参考轨迹：下一拍从当前估计出发
        self.last_innov = np.zeros(self.l); self.last_innov_aux = np.zeros(self.na)
        if self._igate is not None:                                                        # 门控的连续性判据从零起（重启后不继承上一次的"连续同号"）
            self._igate_run[:] = 0; self._igate_sign[:] = 0.0; self._igate_w[:] = 1.0

    def set_eng_bounds(self, tag: str, lo: float | None = None, hi: float | None = None):
        """运行中改某只手的上下限（工程单位，开度 %）。10/14 C1 ③：ETV1 下限由"F4 ≥ 下限"每拍换算而来。
        不调用就和原来完全一样；有拉直曲线的手按曲线换成新刻度（曲线单调，小的是下界）"""
        k = self.in_tags.index(tag)
        if lo is not None: self.u_eng_lo[k] = float(lo)
        if hi is not None: self.u_eng_hi[k] = float(hi)
        e_lo, e_hi = self.u_eng_lo[k], self.u_eng_hi[k]
        if tag in self.curves:
            a = self.to_model(np.where(np.arange(self.m) == k, e_lo, self.u0_eng))[k]; b = self.to_model(np.where(np.arange(self.m) == k, e_hi, self.u0_eng))[k]
            self.u_lo[k], self.u_hi[k] = min(a, b), max(a, b)
        else:
            self.u_lo[k], self.u_hi[k] = (e_lo - self.u0[k]) / self.us[k], (e_hi - self.u0[k]) / self.us[k]

    # ---------- 约束收缩（刚性 tube 的最简形式：K = 0，只收名义约束） ----------
    def set_tightening(self, spec: dict | None = None):
        """按**工程单位**收紧输出约束：spec = {tag: (抬下界, 收上界)}，None / {} = 恢复原样。

        原理：真实输出与模型预测的偏差若满足 |e| ≤ δ 且 δ 有界，把名义约束收紧 δ 再求解，
        实际系统就不越线（y = ŷ + e，ŷ ≤ ȳ_hi + δ = y_hi）。这是 tube MPC 的 K = 0 版本，
        保证性来自"每拍用实测状态重解"这个隐式反馈，所以 δ 取残差 P95、不取 max。

        为什么不能靠"调大 slack 权重"替代：松弛权重是标量、一个数管所有通道，
        而各通道误差量级差三倍以上（P7 6 kPa / TS6 1.5 K / 过冷 2 K），标量标不出来。

        y_lo / y_hi 是归一化刻度，δ 必须先减在工程值上、再除 ys（直接减工程值会错一个量级）。
        """
        self._tight = {t: (float(v[0] or 0.0), float(v[1] or 0.0))
                       for t, v in (spec or {}).items() if t in self.out_tags}
        self.y_lo, self.y_hi = self._y_lo0.copy(), self._y_hi0.copy()
        for t, (dlo, dhi) in self._tight.items():
            k = self.out_tags.index(t)
            if dhi and np.isfinite(self.y_hi[k]): self.y_hi[k] -= dhi / self.ys[k]
            if dlo and np.isfinite(self.y_lo[k]): self.y_lo[k] += dlo / self.ys[k]
        self._tight_after()
        return self

    def _tight_after(self):
        """子类钩子：某些约束边是"随设定值重算"的（如 TS6 的上界跟着 Tset 走），
        重算时必须把 δ 补回去，否则一换档收缩就丢（11/14 踩过）。"""

    def tightening_check(self, y_now: dict | None = None) -> dict:
        """可行性自检。

        单通道必要条件 δ < 带宽/2 —— 但对**单边约束**（P7 只有上界、过冷只有下界）带宽是 inf，
        这条永远成立、等于没检查。所以再给 y_now（工程单位的当前测量）时，额外检查
        "δ 是否小于当前值到边界的余量"：δ 一旦大于余量，收缩就把约束收到当前值里面，
        slack 常驻、控制器一开始就贴死，等于失去工作空间。

        多通道耦合时受限更强，单通道检查过不了这一关：x1 的 Tset=29 档是压 P7 只能开阀、
        开阀抬 TS6，三条保护同时在界外，Y⊖CZ 实际是空集（越收越糟，182.7 → 181.9）。
        """
        out = {}
        for t, (dlo, dhi) in self._tight.items():
            k = self.out_tags.index(t)
            w = (self.y_hi[k] - self.y_lo[k]) * self.ys[k]          # 带宽（工程单位）；单边约束时是 inf
            d = dlo + dhi
            ok = (not np.isfinite(w)) or d < 0.5 * w
            rec = dict(width=float(w), delta=float(d), ok=bool(ok))
            if y_now and t in y_now:
                hi_e = self.y0[k] + self.y_hi[k] * self.ys[k]
                lo_e = self.y0[k] + self.y_lo[k] * self.ys[k]
                m_hi = hi_e - float(y_now[t]) if dhi else np.inf
                m_lo = float(y_now[t]) - lo_e if dlo else np.inf
                rec["margin"] = float(min(m_hi, m_lo))
                rec["ok"] = bool(ok and rec["margin"] > d)
            out[t] = rec
        return out

    def sync_u(self, u_actual: dict[str, float]):
        """影子模式 / 手动接管时：告诉 MPC 实际下发的是什么（观测器要用真实输入）"""
        self._u_prevprev = self.u_prev.copy()        # 人工/安全壳改过位置：下一拍不算"控制器反向"
        self.u_prev = self.to_model(np.array([u_actual[t] for t in self.in_tags]))

    def observe(self, y_meas: dict[str, float], u_actual: dict[str, float]) -> dict:
        """只跑观测器不算 QP（回放 / 体检用）：喂本拍测量 + 本拍实际执行器位置。返回新息、扰动估计 d（都是 σ 单位）"""
        innov = self._correct(y_meas)
        self.sync_u(u_actual)
        return dict(innov=innov, d=self.d_est.copy())

    def predict(self, u_future: np.ndarray) -> np.ndarray:
        """从当前估计（时刻 k）出发，给未来输入 u_k..u_{k+K-1}（归一化，K×m），返回 y_{k+1}..y_{k+K} 的预测（工程单位，K×l）。扰动 d 保持不变，负载状态按自身动态往后走。"""
        x = self.xa[:self.n].copy(); d = self.d_est; z = self.xa[self.n + self.l:self.n + self.l + self.nz].copy(); out = []; K = len(u_future)
        for j in range(K):
            x = self.A @ x + self.B @ u_future[j]; z = self.AL_pred @ z
            out.append(self.C @ x + self.D @ u_future[min(j + 1, K - 1)] + d + self.CL @ z)
        return np.array(out) * self.ys + self.y0

    def _solve_quantized(self, du_relax, lo, hi, res, status):
        """离散档执行器：第一步动作限制在档上（优化约束，不是事后取整）。
        对每个离散档执行器取松弛解上下相邻两档（且在速率/范围可行区间内），所有组合各固定第一步再解 QP，取目标函数最小的。
        可行区间里一档都没有（限速比一档还小）时该执行器不固定，按松弛解走（它会被 PLC 取整，观测器吸收）。"""
        import itertools
        cands = []
        for t, q in self.quant.items():
            k = self.in_tags.index(t); qn = q / self.us[k]; off = self.u0[k] / self.us[k]       # 归一化档距、档的原点偏移：工程 n·q ↔ 归一化 (n·q − u0)/us
            u1 = self.u_prev[k] + du_relax[k]
            feas_lo = max(self.u_lo[k], self.u_prev[k] - self.du[k]); feas_hi = min(self.u_hi[k], self.u_prev[k] + self.du[k])
            n_lo = np.floor((u1 + off) / qn + 1e-9); pts = [(n + 0.0) * qn - off for n in (n_lo, n_lo + 1)]
            pts = sorted({round(v, 12) for v in pts if feas_lo - 1e-9 <= v <= feas_hi + 1e-9})
            if pts: cands.append((k, pts))
        if not cands: return du_relax, res, status
        best = None
        for combo in itertools.product(*[pts for _, pts in cands]):
            lo2, hi2 = lo.copy(), hi.copy()
            for (k, _), v in zip(cands, combo): lo2[k] = hi2[k] = v - self.u_prev[k]                # 第一步 Δu 固定 = 档位 − 当前
            self.prob.update(l=lo2, u=hi2); r2 = self.prob.solve()
            if r2.x is None or not np.all(np.isfinite(r2.x[:self.m])) or "solved" not in r2.info.status: continue
            if best is None or r2.info.obj_val < best[0] - 1e-12: best = (r2.info.obj_val, r2, combo)
        self.prob.update(l=lo, u=hi)                                                             # 恢复原边界（下一拍 warm start 用）
        if best is None: return du_relax, res, status + "|quant-infeasible"
        obj, r2, combo = best
        self.last_quant = {self.in_tags[k]: float(v * self.us[k] + self.u0[k]) for (k, _), v in zip(cands, combo)}
        return r2.x[:self.m], r2, r2.info.status + f"|quant{len(list(itertools.product(*[p for _, p in cands])))}"

    def step(self, y_meas: dict[str, float], sp: dict[str, float]) -> dict[str, float]:
        # ② 观测器：先用上一拍 u 预测，再用本拍测量校正
        self._correct(y_meas)
        # 参考轨迹：没给设定值的 CV 用当前估计（权重自然为 0 时无影响）
        r = np.array([((sp[t] - self.y0[k]) / self.ys[k]) if (t in sp and sp[t] is not None) else np.nan for k, t in enumerate(self.out_tags)])
        yhat0 = self.Ca @ self.xa + self.D @ self.u_prev
        r_raw = r; r = np.where(np.isnan(r), yhat0, r)
        if self.ref_traj:
            if self.r_ref is None: self.r_ref = yhat0.copy(); self.r_target = np.full_like(r, np.nan)   # 目标记为"没有"→ 第一拍也按距离算 τ（9/23 修：原来记成当前目标，τ 停在 1 s，启动时轨迹等于没有）
            changed = np.isnan(self.r_target) | (np.abs(r - np.nan_to_num(self.r_target)) > 1e-9)
            for k in np.where(changed)[0]:                                                          # 设定值变了：τ = 距离 ÷ 可达速率
                d_ = abs(r[k] - self.r_ref[k]); self.tau_ref[k] = max(self.Ts, d_ / self.v_max[k]) if self.v_max[k] > 0 else self.Ts
            self.r_target = r.copy()
            a = 1.0 - np.exp(-self.Ts / self.tau_ref)
            self.r_ref = self.r_ref + (r - self.r_ref) * a                                          # 本拍轨迹前进一步
            self.r_ref = np.where(np.isnan(r_raw), yhat0, self.r_ref)                               # 没设定值的 CV 不做轨迹
            ks = np.arange(1, self.Np + 1)[:, None]
            Rmat = r[None, :] - (r[None, :] - self.r_ref[None, :]) * np.exp(-ks * self.Ts / self.tau_ref[None, :])   # 预测域里整条曲线
            Rbar = Rmat.reshape(-1); r_zone = Rmat
        else:
            Rbar = np.tile(r, self.Np); r_zone = np.tile(r, (self.Np, 1))
        free = self.F @ self.xa + self.Gu @ self.u_prev          # ΔU=0 时的预测
        # ③ QP 线性项
        q_hold = self.Th.T @ self.Whbar @ np.tile(self.u_prev - self.u_hold, self.Nc) if np.any(self.Wh) else 0.0
        if np.any(self.u_cost): q_hold = q_hold + self.Th.T @ np.tile(self.u_cost, self.Nc)
        sl = getattr(self, "slack_lin", None)                     # 越线代价的一次项（每个输出每单位越线；默认没有 = 原样，11/07 V3 加：小越线也贵，保护才能严格压过其它目标）
        q_eps = np.tile(sl, self.Np) if sl is not None else np.zeros(self.Np * self.l)
        if getattr(self, "_q_nz", None) is not None and len(self._q_nz):
            q_du = self.Gd[self._q_nz].T @ (self._q_diag[self._q_nz] * (free[self._q_nz] - Rbar[self._q_nz])) + q_hold
        else:
            q_du = self.Gd.T @ self.Qbar @ (free - Rbar) + q_hold
        if self.ddu > 0 and getattr(self, "_Dm", None) is not None and self._u_prevprev is not None:
            d_du = np.zeros(self.Nc * self.m); d_du[:self.m] = self.u_prev - self._u_prevprev   # Δu_{−1}：上一拍实际动作
            q_du = q_du - 2.0 * self.ddu * (self._Dm.T @ d_du)
        q = np.concatenate([q_du, q_eps, np.zeros(self.nzz)])
        # 约束上下界（有拉直曲线的手：限速按当前开度的坡度重算——同样 0.3 %/s，陡的地方新刻度走得多）
        if self.curves: self.du = self._du_at(self.to_eng(self.u_prev))
        du_lo, du_hi = -np.tile(self.du, self.Nc), np.tile(self.du, self.Nc)
        # 执行器当前在范围外（人工拨过去 / 换了范围）：本拍范围先放宽到包含当前值，让它按限速走回来；否则 QP 无解
        ulo_eff = np.minimum(self.u_lo, self.u_prev); uhi_eff = np.maximum(self.u_hi, self.u_prev)
        u_lo = np.tile(ulo_eff - self.u_prev, self.Nc); u_hi = np.tile(uhi_eff - self.u_prev, self.Nc)
        y_hi = np.tile(self.y_hi, self.Np) - free; y_lo = np.tile(self.y_lo, self.Np) - free
        INF = 1e20
        lo = np.concatenate([du_lo, u_lo, np.full(self.Np * self.l, -INF), y_lo, np.zeros(self.Np * self.l)])
        hi = np.concatenate([du_hi, u_hi, y_hi, np.full(self.Np * self.l, INF), np.full(self.Np * self.l, INF)])
        if self.has_zone:                                          # 区间：有设定值且给了带宽的 CV，带 = 目标 ± 半带宽；其余 ±INF（不起作用）
            hw = np.where(np.isfinite(self.zone_hw) & ~np.isnan(r_raw), self.zone_hw, INF)
            z_hi = (r_zone + hw[None, :]).reshape(-1) - free; z_lo = (r_zone - hw[None, :]).reshape(-1) - free
            lo = np.concatenate([lo, np.full(self.Np * self.l, -INF), z_lo, np.zeros(self.Np * self.l)])
            hi = np.concatenate([hi, z_hi, np.full(self.Np * self.l, INF), np.full(self.Np * self.l, INF)])
        lo, hi = np.clip(lo, -INF, INF), np.clip(hi, -INF, INF)
        if self.prob is None:
            self.prob = osqp.OSQP()
            self.prob.setup(self.H, q, self.Acon, lo, hi, verbose=False, warm_starting=True, polishing=False, max_iter=4000)
        else:
            self.prob.update(q=q, l=lo, u=hi)
        res = self.prob.solve()
        status = res.info.status
        if res.x is None or not np.all(np.isfinite(res.x[:self.m])) or "infeasible" in status or "unbounded" in status:   # 无解时 OSQP 仍会返回一个没意义的 x，不能用
            du = np.zeros(self.m); status = f"fallback(hold)|{status}"     # 11/24 18:09：保留 OSQP 原文（infeasible / unbounded …），否则 CSV 里查不到失败原因。
                                                                           #   超时不走这一支（按 11/20 口径直接下发 res.x），它的 status 本身就是 "run time limit reached"
        else:
            du = res.x[:self.m]
            if self.quant: du, res, status = self._solve_quantized(du, lo, hi, res, status)
        u = np.clip(self.u_prev + du, ulo_eff, uhi_eff)
        self._u_prevprev = self.u_prev.copy()
        self.u_prev = u
        self.last_ref = {t: float(self.r_ref[k] * self.ys[k] + self.y0[k]) for k, t in enumerate(self.out_tags)} if self.ref_traj and self.r_ref is not None else {}
        self.last = dict(status=status, pred_y=(free + self.Gd @ (res.x[:self.Nc * self.m] if res.x is not None else 0)).reshape(self.Np, self.l) * self.ys + self.y0)
        self.last.update(self._qp_diag(res, status))                                   # 11/27：求解质量诊断（只读 res.info + 解向量，不改约束 / 权重 / 求解设置）
        u_eng = np.clip(self.to_eng(u), self.u_eng_lo, self.u_eng_hi)
        return {t: float(u_eng[k]) for k, t in enumerate(self.in_tags)}

    def _qp_diag(self, res, status) -> dict:
        """求解质量诊断（11/27 加，**只记录、不改任何行为**）。

        为什么要有：CSV 里原来只有 t_solve，分不清两种情况——
          · 到时被截断、但解是能用的（残差已经很小，只是没到收敛判据）；
          · 病态、解不可信（残差大 / 迭代贴顶 / 目标值突然跳）。
        有了 qp_kkt（相对 KKT 误差）和 qp_obj_ratio，这两类可以分开看。

        字段：
          qp_iter    ADMM 迭代次数（贴到 max_iter=4000 说明还在爬）
          qp_prim/dua 原始 / 对偶残差
          qp_kkt     相对 KKT 误差 —— 单看这一个最省事，1e-3 量级以内基本可信
          qp_obj     本次解的目标值；qp_obj_ratio = 本次 / 上一次 status=solved 的目标值
          qp_stime   求解器自报耗时（t_solve − qp_stime = 组装 + Python 开销）
          eps_max    软约束松弛量（解向量 EPS 段），键 = out_tags，单位 = 被控量工程单位
          u_at       执行器贴边：0 中间 / 1 下限 / 2 上限（用限速后、工程单位的值判）
        """
        def g(name):
            v = getattr(getattr(res, "info", None), name, None)
            try:
                v = float(v)
                return v if np.isfinite(v) else np.nan
            except Exception:  # noqa: BLE001
                return np.nan

        out = dict(qp_iter=g("iter"), qp_prim=g("prim_res"), qp_dual=g("dual_res"),
                   qp_kkt=g("rel_kkt_error"), qp_obj=g("obj_val"), qp_stime=g("solve_time"))
        prev = getattr(self, "_obj_ok", np.nan)
        out["qp_obj_ratio"] = (float(out["qp_obj"] / prev)
                               if (np.isfinite(out["qp_obj"]) and np.isfinite(prev) and prev != 0) else np.nan)
        if status == "solved" and np.isfinite(out["qp_obj"]):
            self._obj_ok = out["qp_obj"]        # 只拿"可信"的那拍当基准，截断拍不更新

        eps = {}
        try:                                    # 解向量 = [ΔU(Nc·m), EPS(Np·l), Z(Np·l)]，Acon 的列顺序（3900 = 60 + 1920 + 1920）
            x = getattr(res, "x", None)
            i0, i1 = self.Nc * self.m, self.Nc * self.m + self.Np * self.l
            if x is not None and x.size >= i1:
                E = np.asarray(x[i0:i1], float).reshape(self.Np, self.l)
                eps = {t: float(np.max(E[:, k])) for k, t in enumerate(self.out_tags)}
        except Exception:  # noqa: BLE001
            eps = {}
        out["eps_max"] = eps

        raw = self.to_eng(self.u_prev)          # 裁剪后必然在界内，只有"贴着界"才看得出来
        out["u_at"] = {t: (1 if raw[k] <= self.u_eng_lo[k] + 1e-6 else (2 if raw[k] >= self.u_eng_hi[k] - 1e-6 else 0))
                       for k, t in enumerate(self.in_tags)}
        return out
