"""
controllers/mpc_v2.py —— V2 控制器（C0 托盘压差 190、C1 回液压力跟 T9）：在 controllers/mpc.py 的 MPC 上只换观测器和冷却水阀换算（V2-控制器 4c，11/04 晚）
=========================================
小白解释：
  QP（优化）部分、限速、区间控制、约束全部沿用 MPC 原样；换的是两块：
  ① 冷却水阀的"按热量换算"（c2）：模型刻度 v =（F4(开度) − F4全开）× s + F4全开，s = 冷却水带走热量（600 s 平均）/ 20。
     每拍 set_heat() 更新 s，开度 ↔ 刻度的换算、上下限、限速跟着变；优化矩阵不用重建（模型在刻度 v 上是线性的）。
  ② 观测器（c4，拍板-16 + 11/04 晚核对可观测性）：测量 5 个（托盘压差、PS5 回液压力、P7 储液罐压力、过冷度、P16 回汽总管压力），
     要猜的扰动也是 5 个，不用泄漏补丁：
       w   负载（托盘压差 kPa 当量，随机游走、不泄漏），经"快 + 慢两个一阶"影响各输出（形状只用传感器定，sim/v2_load_shape_1104.json）；
           托盘压差不单独配偏差——它的长期偏差（含泵模型偏小）都归 w，w 就是托盘压差的积分；
       c   冷凝器换热能力偏差：加在冷却水阀的模型输入上（随机游走、很慢），经模型自己的动态影响 PS5 / P7 / P16（拍板-16 原定）；
       d   过冷度、P7、P16 各一个慢的输出偏差（d_outs 可换：11/05 试 PS5 换掉 P7——观测器少信 PS5 后 PS5 没了积分，加负载后慢漂停在 +2.7 kPa）。
     （原设计给托盘压差配偏差、不给 P16 配：稳态下负载和冷凝器偏差对 PS5 / P16 几乎同比例，三个未知两个方程，分不开，所以改成现在这样。）
  启动时各输出的"工作点常数"= 测量 − 模型稳态值（模型不含常数项），扰动全从 0 起。

    mpc = MPCv2.build()                                    # 读 sim/ctrl_v2_1104.json + sim/v2_load_shape_1104.json
    mpc.reset(u_now, y_now); mpc.set_heat(q600)
    u = mpc.step(y, {"derived_dp_tray": 190, "cdu_s7_p_5": c1_sp(t9)})
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

from controllers.input_curve import InputCurve
from controllers.mpc import MPC

ROOT = Path(__file__).parent.parent
PUMP, EEV2, ETV1, T9, EEV3 = "cdu_s7_pump2_write_0", "cdu_s7_eev_2", "tag_1785493045407", "cdu_s7_t_9", "cdu_s7_eev_3"
DP, PS5, P7, SC, P16 = "derived_dp_tray", "cdu_s7_p_5", "cdu_s7_p_7", "derived_subcool_pump", "cdu_s7_p_16"


# 11/05 假台定下的一组参数（reports/sim_1105/V2_4c_主通道校准_1105.md 第 9 步 + 第 4 节旁通阀重罚）；dispatch/loop.py --ctrl mpcv2 和离线回放都从这里取
V2_DEFAULTS = dict(Np=120, Nc=10, Q={DP: 10.0, PS5: 6.0, P7: 0.0, SC: 0.0, P16: 0.0}, R={PUMP: 1.0, EEV2: 1.0, ETV1: 1.0},
                   zone={DP: 2.0, PS5: 2.0}, zone_q_in=0.1, y_bounds_eng={P7: (-np.inf, 166.0), SC: (3.0, np.inf)}, slack_weight=1e4,
                   r_meas={DP: 0.5, PS5: 5.0, P7: 5.0, SC: 0.02, P16: 5.0}, kf_q=1e-4, hold={EEV2: 50.0}, hold_ref={EEV2: 0.0},
                   q_w=0.5, q_c=3e-5, d_outs=(SC, PS5, P16), q_out={PS5: 1e-5})
V2_MODEL = ROOT / "sim/ctrl_v2_1105.json"   # 11/05 晚你选 A：拍板-12 重拟 E1（冷却水阀刻度 = 冷却水带走热量 / 冷却水流量），没过 R2 冷却水阀逐台阶、暂用
K_ETV = 1.0        # 冷却水阀力度倍数：旧写法（ctrl_v2_1104）时临时 1.5；新写法按热量 / 流量换算，不再凑数
HEAT_WIN = 60      # 冷却水带走热量的平均窗口 s（运行时）：模型拟合用 600 s，但闭环里 600 s 降负载后跟不上、c 被带着慢摆（2.1 的 19.2 kW 段 C1 带内 40–58 %），60 s 时 86–93 %（11/05 晚假台）


def heat_kw(f4: float, t10: float, t9: float) -> float:
    """冷却水带走的热量 kW = F4（m³/h）×（T10 − T9）× 1.161（产品上有这三个传感器）"""
    return float(f4) * (float(t10) - float(t9)) * 1.161


def c1_sp(t9: float) -> float:
    """V2 C1 设定：y = 0.0005x³ + 0.0271x² + 2.3393x + 47.072，x = TS9 + 6 ℃（绝压 kPa）"""
    x = t9 + 6.0; return 0.0005 * x ** 3 + 0.0271 * x ** 2 + 2.3393 * x + 47.072


class SchedCurve(InputCurve):
    """冷却水阀刻度 v =（F4(开度) − F4全开）× s + F4全开；s 每拍由 set_heat 改。F4 = 开度 → 冷却水流量对照表（两头按端点斜率外推）"""

    def __init__(self, tu, tf, f_full: float):
        self.kind, self.p = "sched", {}
        self.tu, self.tf, self.ff, self.s = np.asarray(tu, float), np.asarray(tf, float), float(f_full), 1.0
        self.k_lo = (self.tf[1] - self.tf[0]) / (self.tu[1] - self.tu[0]); self.k_hi = (self.tf[-1] - self.tf[-2]) / (self.tu[-1] - self.tu[-2])

    def _f(self, u):
        u = np.asarray(u, float)
        return np.interp(u, self.tu, self.tf) + np.minimum(u - self.tu[0], 0) * self.k_lo + np.maximum(u - self.tu[-1], 0) * self.k_hi

    def fwd(self, u): return (self._f(u) - self.ff) * self.s + self.ff

    def inv(self, v):
        f = (np.asarray(v, float) - self.ff) / self.s + self.ff
        return np.interp(f, self.tf, self.tu) + np.minimum(f - self.tf[0], 0) / self.k_lo + np.maximum(f - self.tf[-1], 0) / self.k_hi

    def slope(self, u):
        u = np.asarray(u, float); k = np.clip(np.searchsorted(self.tu, u) - 1, 0, len(self.tu) - 2)
        return self.s * np.diff(self.tf)[k] / np.diff(self.tu)[k]

    def to_dict(self): return {"kind": "sched", "s": self.s}


class HeatFlowCurve(InputCurve):
    """冷却水阀刻度 x = 冷却水带走热量 q / F4(开度)（冷却水温升，K 的 1/1.161）；q 每拍由 set_heat 改。阀开大 → F4 大 → x 小（单调递减）。
    物理：冷凝温度 ≈ T9 + 冷却水温升 + 换热温差，温升 = q /（1.161 F4）→ 流量小时阀更灵（作用 ∝ q / F4²），0 kW 时阀几乎没作用"""
    F_MIN = 0.3

    def __init__(self, tu, tf, q: float = 20.0):
        self.kind, self.p = "heatflow", {}
        self.tu, self.tf, self.q = np.asarray(tu, float), np.asarray(tf, float), float(q)
        self.k_lo = (self.tf[1] - self.tf[0]) / (self.tu[1] - self.tu[0]); self.k_hi = (self.tf[-1] - self.tf[-2]) / (self.tu[-1] - self.tu[-2])

    def _f(self, u):
        u = np.asarray(u, float)
        f = np.interp(u, self.tu, self.tf) + np.minimum(u - self.tu[0], 0) * self.k_lo + np.maximum(u - self.tu[-1], 0) * self.k_hi
        return np.maximum(f, self.F_MIN)

    def _df(self, u):
        u = np.asarray(u, float); k = np.clip(np.searchsorted(self.tu, u) - 1, 0, len(self.tu) - 2)
        return np.diff(self.tf)[k] / np.diff(self.tu)[k]

    def fwd(self, u): return self.q / self._f(u)

    def inv(self, v):
        f = np.maximum(self.q / np.maximum(np.asarray(v, float), 1e-6), self.F_MIN)
        return np.interp(f, self.tf, self.tu) + np.minimum(f - self.tf[0], 0) / self.k_lo + np.maximum(f - self.tf[-1], 0) / self.k_hi

    def slope(self, u): return -self.q * self._df(u) / self._f(u) ** 2

    def to_dict(self): return {"kind": "heatflow", "q": self.q}


class MPCv2(MPC):
    def __init__(self, *a, load_shape: dict, q_w: float = 0.5, q_c: float = 1e-5, q_out: dict | None = None,
                 r_meas: dict | None = None, y_bounds_eng: dict | None = None, d_outs: tuple | None = None, **kw):
        self._shape, self._q_w, self._q_c = load_shape, float(q_w), float(q_c)
        self._d_outs = tuple(d_outs) if d_outs else (SC, P7, P16)     # 配慢输出偏差的测量（个数 + 负载 w + 冷凝器 c = 测量个数，拍板-16）
        self._q_out = {SC: 1e-5, P7: 1e-4, P16: 1e-4, PS5: 1e-4, **(q_out or {})}
        self._r = r_meas or {}
        self._yb_eng = dict(y_bounds_eng or {})
        super().__init__(*a, y_bounds=y_bounds_eng, **kw)

    @classmethod
    def build(cls, model=V2_MODEL, shape=ROOT / "sim/v2_load_shape_1104.json", **kw) -> "MPCv2":
        m = json.loads(Path(model).read_text(encoding="utf-8")); sh = json.loads(Path(shape).read_text(encoding="utf-8"))["shape"]
        cur = (HeatFlowCurve(m["etv1_table_u"], m["etv1_table_f"]) if m.get("etv1_form") == "heat_over_flow"
               else SchedCurve(m["etv1_table_u"], m["etv1_table_f"], m["f4_full"]))
        kw.setdefault("input_curves", {ETV1: cur})
        kw.setdefault("mvs", [PUMP, EEV2, ETV1])
        return cls.from_plant_json(model, load_shape=sh, **kw)

    # ---------- 扰动块（替换原 A4 负载块 / 额外测量）----------
    def _build_load(self, lm):
        l, n = self.l, self.A.shape[0]; tags = self.out_tags
        terms = [(tags.index(o), float(g), float(tau)) for o, s in self._shape.items() if o in tags for g, tau in s["terms"]]
        dout = [o for o in self._d_outs if o in tags]
        nd = 1 + len(terms) + 1 + len(dout)                                  # [w, 各一阶项, c, 输出偏差…]
        Ad, Cd, Bdx = np.zeros((nd, nd)), np.zeros((l, nd)), np.zeros((n, nd))
        Ad[0, 0] = 1.0
        for j, (k, g, tau) in enumerate(terms, start=1):
            a = np.exp(-self.Ts / tau); Ad[j, j], Ad[j, 0] = a, 1 - a; Cd[k, j] = g
        ic = 1 + len(terms); Ad[ic, ic] = 1.0; Bdx[:, ic] = self.B[:, self.in_tags.index(ETV1)]   # c 加在冷却水阀的模型输入上
        for j, o in enumerate(dout, start=ic + 1): Ad[j, j] = 1.0; Cd[tags.index(o), j] = 1.0
        self.nd, self.Ad, self.Cd, self.Bdx, self.ic = nd, Ad, Cd, Bdx, ic
        self.qdist = [self._q_w] + [1e-10] * len(terms) + [self._q_c] + [self._q_out.get(o, 1e-4) for o in dout]
        self.nz = 0; self.AL = np.zeros((0, 0)); self.AL_pred = self.AL; self.CL = np.zeros((l, 0)); self.q_load = 0.0   # 原 A4 块不用

    def _build_aux(self, am):
        super()._build_aux(None)

    def _build_observer(self, q, r, qd):
        n, l, nd = self.A.shape[0], self.l, self.nd
        Aa = np.zeros((n + nd, n + nd)); Aa[:n, :n] = self.A; Aa[:n, n:] = self.Bdx; Aa[n:, n:] = self.Ad
        Ca = np.hstack([self.C, self.Cd])
        Qa = np.diag([q] * n + self.qdist); Ra = np.diag([float(self._r.get(t, r)) for t in self.out_tags])
        P = solve_discrete_are(Aa.T, Ca.T, Qa, Ra)
        self.L = P @ Ca.T @ np.linalg.inv(Ca @ P @ Ca.T + Ra)
        self.Aa, self.Ca, self.Cm = Aa, Ca, Ca
        self.Ba = np.vstack([self.B, np.zeros((nd, self.m))]); self.Dm = self.D.copy()

    def _build_prediction(self):
        super()._build_prediction()
        F = np.zeros((self.Np * self.l, self.Aa.shape[0])); Ak = np.eye(self.Aa.shape[0])
        for k in range(self.Np):
            Ak = Ak @ self.Aa; F[k * self.l:(k + 1) * self.l] = self.Ca @ Ak                   # 扰动按自身动态往后走（w 不泄、c 保持）
        self.F = F

    # ---------- 运行 ----------
    @property
    def d_est(self) -> np.ndarray:
        return self.xa[self.A.shape[0]:]

    @property
    def load_est(self) -> float:
        """负载变化估计（托盘压差 kPa 当量，从 reset 起算）"""
        return float(self.xa[self.A.shape[0]])

    @property
    def cond_est(self) -> float:
        return float(self.xa[self.A.shape[0] + self.ic])

    def reset(self, u_now: dict | None = None, y_now: dict | None = None):
        n = self.A.shape[0]
        self.xa = np.zeros(n + self.nd)
        self.u_prev = np.zeros(self.m) if u_now is None else self.to_model(np.array([u_now[t] for t in self.in_tags]))
        self.xa[:n] = np.linalg.solve(np.eye(n) - self.A, self.B @ self.u_prev)
        if y_now is not None:                                                                     # 工作点常数 = 测量 − 模型稳态（模型不含常数项）
            self.y0 = np.array([y_now[t] for t in self.out_tags], float) - (self.C @ self.xa[:n] + self.D @ self.u_prev) * self.ys
            yb = self._yb_eng
            self.y_lo = np.array([(yb.get(t, (-np.inf, np.inf))[0] - self.y0[k]) / self.ys[k] for k, t in enumerate(self.out_tags)])
            self.y_hi = np.array([(yb.get(t, (-np.inf, np.inf))[1] - self.y0[k]) / self.ys[k] for k, t in enumerate(self.out_tags)])
        self.last = {}; self.last_quant = {}; self.r_ref = None; self.r_target = None
        self.last_innov = np.zeros(self.l); self.last_innov_aux = np.zeros(0)

    def set_heat(self, q_kw: float):
        """冷却水带走的热量（kW，HEAT_WIN 平均）→ 冷却水阀刻度换算：旧写法 s = q / 20，新写法 x = q / F4；上下限按新刻度重算。
        换算变了以后调用方要 sync_u（实际开度按新刻度重算模型输入）"""
        c = self.curves[ETV1]; q = max(float(q_kw), 0.5)
        if isinstance(c, HeatFlowCurve): c.q = q
        else: c.s = q / 20.0
        k = self.in_tags.index(ETV1); self.set_eng_bounds(ETV1, self.u_eng_lo[k], self.u_eng_hi[k])

    def predict(self, u_future: np.ndarray) -> np.ndarray:
        xa = self.xa.copy(); out = []; K = len(u_future)
        for j in range(K):
            xa = self.Aa @ xa + self.Ba @ u_future[j]
            out.append(self.Ca @ xa + self.D @ u_future[min(j + 1, K - 1)])
        return np.array(out) * self.ys + self.y0
