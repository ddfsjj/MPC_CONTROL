"""
controllers/input_curve.py —— 执行器"拉直换算"（输入非线性补偿）
=========================================
小白解释：
  有的执行器是"弯"的：ETV1 从全开往回关，前半段几乎没作用，关到一半以后一点点就很猛（9/22 实测坡度差 7 倍）。
  线性模型只会画直线，套弯曲线就会在某一段低估力气 → 控制器用力过猛 → 振荡。
  办法：给执行器重新标一套"新刻度" v = f(u)，让新刻度每走一格对被控量的效果都一样。
  建模时把开度记录换成 v 再辨识（模型在 v 上是直的）；控制时 MPC 在 v 上算，写网关前再换回开度 u = f⁻¹(v)。
  全程只有查表 / 公式，没有 if。执行器本来就是直的 → 拟合出来是直线 → 换算等于没换（默认打开也无害）。

两种曲线：
  exp    v = a·(e^(b·(ref − u)) − 1)          等百分比阀的形状，2 个参数，点少也能拟合（ETV1 用）
  table  折线对照表 (u₁,v₁)…(uₙ,vₙ)，相邻点之间直线插值，两头按端点斜率外推（平台通用版，不假设形状）
  两种都要求单调（阀越关效果越大），否则反算会有两个解——建曲线时检查一次，不进控制回路。

v 的单位 = 被控量的单位（ETV1：开到 u 时 T8 比全开高多少 K，在阶跃那天的工况下）。

用法：
  c = InputCurve.exp(a=0.0743, b=0.0602, ref=100)
  c.fwd(60) → 0.75      c.inv(0.45) → 67.5      c.slope(60) → −0.0496（每 % 的 v 变化）
  c = InputCurve.from_dict(json_dict); c.to_dict()
  fit_exp(u, v) / fit_table(u, v) / plateaus(df, u_tag, y_tag) 从阶跃数据拟合
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class InputCurve:
    def __init__(self, kind: str, **p):
        self.kind, self.p = kind, p
        if kind == "table":
            u, v = np.asarray(p["u"], float), np.asarray(p["v"], float)
            o = np.argsort(u); self.u, self.v = u[o], v[o]
            dv = np.diff(self.v)
            if not (np.all(dv > 0) or np.all(dv < 0)): raise ValueError(f"对照表不单调，反算会有多个解：u={self.u.tolist()} v={self.v.tolist()}")
            self.s_lo, self.s_hi = dv[0] / np.diff(self.u)[0], dv[-1] / np.diff(self.u)[-1]      # 两头外推用的端点斜率
        elif kind != "exp": raise ValueError(f"未知曲线类型 {kind}")

    # ---------- 构造 ----------
    @classmethod
    def exp(cls, a: float, b: float, ref: float = 100.0) -> "InputCurve": return cls("exp", a=float(a), b=float(b), ref=float(ref))

    @classmethod
    def table(cls, u, v) -> "InputCurve": return cls("table", u=[float(x) for x in u], v=[float(x) for x in v])

    @classmethod
    def from_dict(cls, d: dict) -> "InputCurve": return cls(d["kind"], **{k: v for k, v in d.items() if k not in ("kind", "note")})

    def to_dict(self) -> dict: return {"kind": self.kind, **({"u": self.u.tolist(), "v": self.v.tolist()} if self.kind == "table" else self.p)}

    # ---------- 换算 ----------
    def fwd(self, u):
        """开度 u → 新刻度 v"""
        u = np.asarray(u, float)
        if self.kind == "exp":
            a, b, r = self.p["a"], self.p["b"], self.p["ref"]; return a * (np.exp(b * (r - u)) - 1.0)
        v = np.interp(u, self.u, self.v)
        return v + np.minimum(u - self.u[0], 0) * self.s_lo + np.maximum(u - self.u[-1], 0) * self.s_hi   # 两头线性外推（interp 本身会钳住）

    def inv(self, v):
        """新刻度 v → 开度 u"""
        v = np.asarray(v, float)
        if self.kind == "exp":
            a, b, r = self.p["a"], self.p["b"], self.p["ref"]; return r - np.log(np.maximum(1.0 + v / a, 1e-12)) / b
        up = self.v[-1] > self.v[0]                                            # interp 要求 x 递增：递减表先翻过来
        vv, uu = (self.v, self.u) if up else (self.v[::-1], self.u[::-1])
        u = np.interp(v, vv, uu)
        s_lo, s_hi = (self.s_lo, self.s_hi) if up else (self.s_hi, self.s_lo)
        return u + np.minimum(v - vv[0], 0) / s_lo + np.maximum(v - vv[-1], 0) / s_hi

    def slope(self, u):
        """dv/du：这个开度上每动 1 % 新刻度变多少（换算限速用）"""
        u = np.asarray(u, float)
        if self.kind == "exp":
            a, b, r = self.p["a"], self.p["b"], self.p["ref"]; return -a * b * np.exp(b * (r - u))
        k = np.clip(np.searchsorted(self.u, u) - 1, 0, len(self.u) - 2)
        return np.diff(self.v)[k] / np.diff(self.u)[k]

    def describe(self, pts=(100, 90, 75, 65, 55, 45)) -> str:
        head = f"exp: v = {self.p['a']:.4g}·(e^({self.p['b']:.4g}·({self.p['ref']:g}−u)) − 1)" if self.kind == "exp" else f"table: {len(self.u)} 点"
        return head + "\n" + "\n".join(f"  u={u:5.1f}  v={float(self.fwd(u)):+.3f}  坡度 {float(self.slope(u)):+.4f}/%" for u in pts)


# ---------- 拟合 ----------
def fit_exp(u, v, ref: float = 100.0) -> InputCurve:
    """最小二乘拟合 v = a·(e^(b·(ref−u)) − 1)。v 应以 ref 处为 0（v(ref)=0 由公式本身保证）"""
    from scipy.optimize import curve_fit
    u, v = np.asarray(u, float), np.asarray(v, float)
    f = lambda x, a, b: a * (np.exp(b * (ref - x)) - 1.0)                      # noqa: E731
    (a, b), _ = curve_fit(f, u, v, p0=[0.1, 0.05], bounds=([1e-6, 1e-4], [100, 1.0]), maxfev=20000)
    return InputCurve.exp(a, b, ref)


def fit_table(u, v) -> InputCurve:
    """折线对照表：同一开度多次测量取平均"""
    s = pd.Series(np.asarray(v, float), index=np.round(np.asarray(u, float), 1)).groupby(level=0).mean()
    return InputCurve.table(s.index.to_numpy(), s.to_numpy())


def plateaus(df: pd.DataFrame, u_tag: str, y_tag: str, tail_s: float = 180, min_s: float = 240,
             comp: dict[str, float] | None = None, ref_u: float | None = None) -> pd.DataFrame:
    """从阶跃数据里找每一档"稳住后"的点：u 保持不变的段（≥ min_s 秒），取最后 tail_s 秒的 y 均值。
    comp：已知扰动的补偿 {tag: 增益}（如 T9 → T8 0.74），把各档期间扰动的变化从 y 里扣掉。
    返回 DataFrame[u, y, v, n, drift]：v = y − y(ref_u)（ref_u 默认取 u 最大的那档）；drift = 该档最后 5 min 的 y 变化（判稳用）。"""
    s = df[[u_tag, y_tag, *(comp or {})]].dropna()
    lvl = s[u_tag].round(0); seg = (lvl != lvl.shift()).cumsum()
    rows = []
    for _, g in s.groupby(seg):
        dur = (g.index[-1] - g.index[0]).total_seconds()
        if dur < min_s: continue
        tail = g[g.index >= g.index[-1] - pd.Timedelta(seconds=tail_s)]
        y = tail[y_tag].mean() - sum(k * tail[t].mean() for t, k in (comp or {}).items())
        last5 = g[g.index >= g.index[-1] - pd.Timedelta(seconds=300)]
        rows.append(dict(u=float(lvl.loc[g.index[0]]), y=float(y), n=len(g), dur_min=dur / 60,
                         drift=float(last5[y_tag].iloc[-30:].mean() - last5[y_tag].iloc[:30].mean())))
    P = pd.DataFrame(rows)
    if P.empty: return P
    r = P.loc[P["u"].idxmax(), "y"] if ref_u is None else P.loc[(P["u"] - ref_u).abs().idxmin(), "y"]
    P["v"] = P["y"] - r
    return P


def step_timing(df: pd.DataFrame, u_tag: str, y_tag: str, min_dy: float = 0.1, pre_s: float = 60) -> pd.DataFrame:
    """每一次阶跃的"纯滞后 L + 一阶时间常数 τ"（两点法：15 % 与 63 % 到达时刻）。
    一阶加纯滞后：t_x = L − τ·ln(1 − x) → t15 = L + 0.1625τ、t63 = L + τ → τ = (t63 − t15) / 0.8375，L = t63 − τ。
    只算变化量 ≥ min_dy 的档；返回 DataFrame[t, u_from, u_to, dy, t15, t63, L, tau]（秒）"""
    s = df[[u_tag, y_tag]].dropna()
    lvl = s[u_tag].round(0); seg = (lvl != lvl.shift()).cumsum()
    groups = [g for _, g in s.groupby(seg)]
    rows = []
    for prev, g in zip(groups[:-1], groups[1:]):
        t0 = g.index[0]; pre = prev[y_tag][prev.index >= t0 - pd.Timedelta(seconds=pre_s)].mean()
        fin = g[y_tag][g.index >= g.index[-1] - pd.Timedelta(seconds=pre_s)].mean(); dy = fin - pre
        if abs(dy) < min_dy: continue
        el = (g.index - t0).total_seconds().to_numpy(); frac = ((g[y_tag] - pre) / dy).rolling(5, center=True, min_periods=1).mean().to_numpy()
        t15 = el[np.argmax(frac >= 0.15)] if np.any(frac >= 0.15) else np.nan; t63 = el[np.argmax(frac >= 0.63)] if np.any(frac >= 0.63) else np.nan
        tau = (t63 - t15) / 0.8375; rows.append(dict(t=t0, u_from=float(prev[u_tag].iloc[-1]), u_to=float(g[u_tag].iloc[0]), dy=float(dy), t15=t15, t63=t63, L=t63 - tau, tau=tau))
    return pd.DataFrame(rows)
