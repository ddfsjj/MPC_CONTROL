"""
dispatch/feasible.py —— 可达范围提示（闭环控制台用）
=========================================
小白解释：
  把一组设定值当成"稳态时被控量要到的地方"，用模型的稳态增益 K 反算执行器要停在哪：
    y_稳态 = y0 + K·(u − u0) + d        （d = 观测器估的模型偏差，闭环在跑时用它，更准）
  执行器有范围（safety.yaml ∩ mpc_bounds），浮动量有允许范围（cv_range），目标有建模数据覆盖过的区域。
  三样里任何一样够不着就提前说：只能到哪、差多少、哪只手顶到了限位、E-FS 要多少。
  只看稳态，是提前预警，不是最终裁决（动态 / 非线性都不在里面）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).parent.parent


def _bounds(cfg: dict, plant, mvs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([plant.act[t].lo for t in plant.in_tags], float); hi = np.array([plant.act[t].hi for t in plant.in_tags], float)
    sy = ROOT / "safety/safety.yaml"
    if sy.exists():
        W = (yaml.safe_load(sy.read_text(encoding="utf-8")).get("safety") or {}).get("writable") or {}
        for k, t in enumerate(plant.in_tags):
            s = W.get(t) or {}
            if s.get("min") is not None: lo[k] = max(lo[k], float(s["min"]))
            if s.get("max") is not None: hi[k] = min(hi[k], float(s["max"]))
    for t, b in ((cfg["analysis"].get("mpc_bounds") or {}).items()):
        if t in plant.in_tags: k = plant.in_tags.index(t); lo[k] = max(lo[k], float(b[0])); hi[k] = min(hi[k], float(b[1]))
    return lo, hi


def check(plant, sp: dict, cfg: dict, u_now: dict | None = None, d: dict | None = None) -> dict:
    """返回 {ok, level('ok'|'warn'|'bad'), msg, u_needed, y_pred, gap}。sp 里 None = 浮动。"""
    from scipy.optimize import lsq_linear
    A = cfg["analysis"]; mvs = [t for t in (A.get("mpc_mvs") or plant.in_tags) if t in plant.in_tags]
    rng = {t: (float(v[0]), float(v[1])) for t, v in (A.get("cv_range") or {}).items() if t in plant.out_tags}
    nm = lambda t: plant.names.get(t, t)
    K = plant.dc_gain(); u0 = np.array(plant.u0, float); y0 = np.array(plant.y0, float); ys = np.array(plant.ys, float)
    dv = np.array([float((d or {}).get(t, 0.0) or 0.0) for t in plant.out_tags])
    # 有拉直曲线的执行器（如 ETV1）：模型 / 增益 K / u0 用的是新刻度，限位和现在位置是开度 → 先全换到新刻度再算，结果再换回开度
    # （10/8 D1：原来开度直接代进新刻度，ETV1 下限 37 % 被当成新刻度 37，提示成"T8 只能到 62.8"）
    cv = getattr(plant, "curves", {}) or {}
    fwd = lambda k, v: float(cv[plant.in_tags[k]].fwd(v)) if plant.in_tags[k] in cv else float(v)   # noqa: E731
    inv = lambda k, v: float(cv[plant.in_tags[k]].inv(v)) if plant.in_tags[k] in cv else float(v)   # noqa: E731
    lo_e, hi_e = _bounds(cfg, plant, mvs)
    lo = np.array([min(fwd(k, a), fwd(k, b)) for k, (a, b) in enumerate(zip(lo_e, hi_e))]); hi = np.array([max(fwd(k, a), fwd(k, b)) for k, (a, b) in enumerate(zip(lo_e, hi_e))])
    idx = [k for k, t in enumerate(plant.in_tags) if t in mvs]
    u0_eng = getattr(plant, "u0_eng", u0)
    fixed = np.array([fwd(k, (u_now or {}).get(t, u0_eng[k])) for k, t in enumerate(plant.in_tags)], float)   # 不动的手停在现在的位置
    cvs = [k for k, t in enumerate(plant.out_tags) if sp.get(t) is not None]
    if not cvs: return dict(ok=True, level="ok", msg="没有控制目标")
    r = np.array([float(sp[plant.out_tags[k]]) for k in cvs])
    fixed_idx = [k for k in range(len(plant.in_tags)) if k not in idx]
    base = y0 + dv + K[:, fixed_idx] @ (fixed[fixed_idx] - u0[fixed_idx])              # 固定手的贡献
    Km = K[np.ix_(cvs, idx)]; w = 1.0 / np.maximum(ys[cvs], 1e-9)

    def solve(extra_rows=(), extra_rhs=(), extra_w=()):
        Aeq = np.vstack([Km * w[:, None]] + [np.atleast_2d(er) * ew for er, ew in zip(extra_rows, extra_w)]) if extra_rows else Km * w[:, None]
        b = np.concatenate([(r - base[cvs]) * w] + [np.atleast_1d(eb) * ew for eb, ew in zip(extra_rhs, extra_w)]) if extra_rows else (r - base[cvs]) * w
        res = lsq_linear(Aeq, b, bounds=(lo[idx] - u0[idx], hi[idx] - u0[idx]))
        du = res.x; u = u0.copy(); u[idx] = u0[idx] + du; u[fixed_idx] = fixed[fixed_idx]
        y = base + K[:, idx] @ du
        return u, y

    u, y = solve()
    notes = []; level = "ok"
    # 备用手（挂了回基准权重的）先按"待在家里"算；主手够不着时才放开它们
    hold_tags = set((A.get("mpc_hold") or {}).keys()) | ({t for t in mvs if t not in set((A.get("control_pairing") or {}).values())} if float(A.get("mpc_hold_default") or 0) > 0 else set())
    hold_ref = {t: fwd(plant.in_tags.index(t), (A.get("mpc_hold_ref") or {})[t]) if t in (A.get("mpc_hold_ref") or {}) else float(u0[plant.in_tags.index(t)])
                for t in hold_tags if t in plant.in_tags}
    if hold_ref and any(t in mvs for t in hold_ref):
        idx_all, fixed_all = list(idx), fixed.copy()
        idx = [k for k in idx_all if plant.in_tags[k] not in hold_ref]; fixed_idx = [k for k in range(len(plant.in_tags)) if k not in idx]
        for t, v in hold_ref.items(): fixed_all[plant.in_tags.index(t)] = v
        fixed = fixed_all; base = y0 + dv + K[:, fixed_idx] @ (fixed[fixed_idx] - u0[fixed_idx]); Km = K[np.ix_(cvs, idx)]
        u, y = solve()
        if any(abs(r[j] - y[k]) > max(2 * float(plant.sen[plant.out_tags[k]].noise_std), 0.01 * abs(r[j])) for j, k in enumerate(cvs)):
            idx = idx_all; fixed_idx = [k for k in range(len(plant.in_tags)) if k not in idx]
            base = y0 + dv + K[:, fixed_idx] @ (fixed[fixed_idx] - u0[fixed_idx]); Km = K[np.ix_(cvs, idx)]
            u, y = solve(); notes.append("主手不够，备用手也要出动")
    # ① 浮动量范围：稳态要跑出去 → 按范围边界再解一次，看目标要牺牲多少
    viol = {t: (y[plant.out_tags.index(t)], lo_, hi_) for t, (lo_, hi_) in rng.items() if not (lo_ - 1e-9 <= y[plant.out_tags.index(t)] <= hi_ + 1e-9)}
    if viol:
        rows, rhs, ws = [], [], []
        for t, (yv, lo_, hi_) in viol.items():
            k = plant.out_tags.index(t); edge = hi_ if yv > hi_ else lo_
            rows.append(K[k, idx]); rhs.append(edge - base[k]); ws.append(3.0 / max(ys[k], 1e-9))
            notes.append(f"{nm(t)} 稳态要到 {yv:.1f}，超出允许范围 [{lo_:g}, {hi_:g}]")
        u, y = solve(rows, rhs, ws); level = "warn"
    # ② 执行器顶限位 / 目标够不着
    gap = {plant.out_tags[k]: float(r[j] - y[k]) for j, k in enumerate(cvs)}
    try:
        from controllers.zone import resolve_zone
        zn = resolve_zone(cfg, ROOT / "sim/plant_n4sid.json")[0]
    except Exception: zn = {}  # noqa: BLE001
    tol = {plant.out_tags[k]: max(2 * float(plant.sen[plant.out_tags[k]].noise_std), 0.01 * abs(r[j]), float(zn.get(plant.out_tags[k]) or 0)) for j, k in enumerate(cvs)}
    bad = [t for t, g in gap.items() if abs(g) > tol[t]]
    at_lim = [nm(plant.in_tags[i]) + ("↑" if abs(inv(i, u[i]) - hi_e[i]) < abs(inv(i, u[i]) - lo_e[i]) else "↓") for i in idx   # 箭头按开度（曲线可能是反的）
              if abs(u[i] - hi[i]) < 1e-6 or abs(u[i] - lo[i]) < 1e-6]
    if bad:
        level = "bad"
        notes.append("目标够不着：" + "、".join(f"{nm(t)} 只能到 {y[plant.out_tags.index(t)]:.3g}（差 {gap[t]:+.3g}）" for t in bad) + (f"；顶到限位 {'、'.join(at_lim)}" if at_lim else ""))
    elif at_lim: notes.append(f"能到，但 {'、'.join(at_lim)} 顶在限位上，没有余量"); level = "warn" if level == "ok" else level
    else:
        near = [f"{nm(plant.in_tags[i])}≈{inv(i, u[i]):.0f}" for i in idx if min(hi[i] - u[i], u[i] - lo[i]) < 0.1 * (hi[i] - lo[i])]
        if near: notes.append(f"能到，但 {'、'.join(near)} 离限位不到 10%（按对过程的效果算，阀门开大后效果变小也算在内），余量小"); level = "warn" if level == "ok" else level
    # ③ 建模区域：目标离建模数据中心超过 2σ
    far = [f"{nm(plant.out_tags[k])} {r[j]:g}（建模数据 {y0[k]:.2f}±{2 * ys[k]:.2f}）" for j, k in enumerate(cvs) if abs(r[j] - y0[k]) > 2 * ys[k]]
    if far: notes.append("目标在建模数据覆盖区之外：" + "、".join(far) + "——模型在这里是外推的"); level = "warn" if level == "ok" else level
    need = "，".join(f"{nm(plant.in_tags[i])}≈{inv(i, u[i]):.0f}" for i in idx)
    err = model_error(plant)                                                       # 线性模型稳态误差（用稳态点数据库量出来的）
    err_s = "、".join(f"{nm(t)} ±{v:.2g}" for t, v in err.items() if t in {plant.out_tags[k] for k in cvs}) if err else ""
    model_msg = ("模型估计可达" if level == "ok" else "模型估计：" + ("；".join(notes) if notes else "")) + f"（执行器大约 {need}" + "".join(f"，{nm(t)}≈{y[plant.out_tags.index(t)]:.1f}" for t in rng) + "）" + (f"｜模型稳态误差约 {err_s}，仅供参考" if err_s else "")
    # 稳态点数据库："真机到过哪"比线性模型外推可信；它的结论优先
    db = None
    try:
        from dispatch import steady_db
        db = steady_db.query({plant.out_tags[k]: float(r[j]) for j, k in enumerate(cvs)})
    except Exception: db = None  # noqa: BLE001
    if db and db.get("level") in ("到过", "插值", "没去过"):
        lvl_db = {"到过": "ok", "插值": "warn", "没去过": "warn"}[db["level"]]
        level = lvl_db if db["level"] != "没去过" else ("bad" if level == "bad" else "warn")   # 没去过 + 模型说够不着 → bad；否则 warn
        msg = ("✓ " if level == "ok" else "⚠ ") + db["msg"] + "　｜　" + model_msg
    else:
        level = "warn" if level == "bad" else level                                      # 没有数据库时模型单方面不判"够不着"（它离建模中心就不准）
        msg = ("✓ " if level == "ok" else "⚠ ") + model_msg
    return dict(ok=level != "bad", level=level, msg=msg, u_needed={plant.in_tags[i]: inv(i, u[i]) for i in idx},
                y_pred={t: float(y[k]) for k, t in enumerate(plant.out_tags)}, gap=gap, at_limit=at_lim, db=db)


_err_cache = {}
def model_error(plant) -> dict:
    """线性模型稳态误差：把稳态点数据库里每条的执行器代进模型算稳态，和实测比，RMSE（工程单位）。按库文件 mtime 缓存"""
    try:
        from dispatch import steady_db
        if not steady_db.DB.exists(): return {}
        key = steady_db.DB.stat().st_mtime
        if _err_cache.get("key") == key: return _err_cache["err"]
        df = steady_db.load(); K = plant.dc_gain(); u0 = np.array(plant.u0, float); y0 = np.array(plant.y0, float)
        U = df[plant.in_tags].to_numpy(float); Y = df[plant.out_tags].to_numpy(float)
        pred = y0[None, :] + (U - u0[None, :]) @ K.T; ok = np.all(np.isfinite(U), 1) & np.all(np.isfinite(Y), 1)
        err = {t: float(np.sqrt(np.mean((pred[ok, k] - Y[ok, k]) ** 2))) for k, t in enumerate(plant.out_tags)}
        _err_cache.update(key=key, err=err); return err
    except Exception: return {}  # noqa: BLE001


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    from sim.plant import Plant
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")); pl = Plant.load(ROOT / "sim/plant_n4sid.json")
    sp = json.loads((ROOT / "dispatch/setpoints.json").read_text(encoding="utf-8"))
    print(check(pl, sp, cfg)["msg"])
