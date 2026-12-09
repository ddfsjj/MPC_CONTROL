"""
dispatch/steady_db.py —— 稳态点数据库：系统"到过哪"的记录，给可达范围提示用
=========================================================
小白解释：
  线性模型的稳态增益离开建模中心就不准（9/17 真机：B 工况模型算 2.58，实际 3.23）。
  这里不算，只查：把系统每次稳住时的"执行器在哪 → 被控量在哪"记成一条，来源有三：
    ① 激励实验（APRBS）每个保持段的后半段（执行器不动 ≥ min_hold_s 秒）
    ② 闭环日志里目标不变、末尾稳住的段
    ③ 每天的运行数据（data/health_pool/日期.parquet，health/accumulate.py 每 6 h 自动拉）里的所有稳态段——不管是谁在控（泰极 / 人工 / 平台）
    ④ 每次闭环结束立即追加（loop.py 调 add_from_log）
  坏点不进库：稳态段落在设备健康红灯 ±10 min 内的不收（health/alerts.csv）。
  新点优先：查询时按时间加权（30 天衰减一半），设备变了以新为准。
  问"要 FS-1 3.2 / 干度 0.15 够不够得着"时：在数据库里找被控量最接近的几个点——
    离得近 = 到过（直接给那次的执行器位置）；中等 = 邻近点插值（说明是估的）；很远 = 明说"没去过这一带"。
  只用于提示，不进 MPC。文件：data/steady_points.csv
  说明：自动采集只是"读"网关历史库（网关本来就 24 h 记录，谁操作都记），不启动、不写任何东西。
用法：python -X utf8 dispatch/steady_db.py build                                   # 从已有数据重建
      python -X utf8 dispatch/steady_db.py add "2026-09-17 19:00" "2026-09-17 23:20" 备注   # 手动：把这段测试的数据筛选进库（从网关拉）
      python -X utf8 dispatch/steady_db.py query 28 165          # 目标按 config analysis.cv_zone 的顺序（相变台：T8、ΔP）
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
try:                                     # 11/16：有线优先 → 无线回退（结果进程内缓存）
    import gateway_url; CFG["gateway"]["base_url"] = gateway_url.resolve(CFG)
except Exception:                        # noqa: BLE001  解析不了就按 config 原值
    pass
DB = ROOT / "data/steady_points.csv"
INS = list(CFG["sim"]["inputs"]); OUTS = list(CFG["sim"]["outputs"]); NAMES = {**CFG["sim"]["inputs"], **CFG["sim"]["outputs"]}
MIN_HOLD_S = 20          # 执行器不动多久算一个保持段
TAIL = 0.4               # 取保持段后 40% 当稳态
CV_STEADY_TOL = {t: float(v) for t, v in (CFG["analysis"].get("cv_zone") or {}).items() if t in OUTS}   # 闭环段末尾 |y − sp| 在区间带内才算稳住（评"到过"用）；10/8 D3：原来写死北京干度台的 FS-1 / 干度点位，换台就 KeyError，改成读 config analysis.cv_zone
TZ = "Asia/Shanghai"
RED_PAD_MIN = 10         # 红灯前后各 10 min 的稳态不收（和 health/accumulate 一致）
HALF_LIFE_DAYS = 30      # 查询时新点优先：每 30 天权重减半


def _tz(idx):
    idx = pd.DatetimeIndex(idx)
    return idx.tz_localize(TZ) if idx.tz is None else idx.tz_convert(TZ)


def _red_windows() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """设备健康红灯时段（±RED_PAD_MIN）——这段时间的"稳态"是假的（加热器关了、仪表冻结…），不收"""
    f = ROOT / "health/alerts.csv"
    if not f.exists(): return []
    al = pd.read_csv(f, encoding="utf-8-sig"); al = al[al["light"] == 2]
    ts = _tz(pd.to_datetime(al["ts"])); pad = pd.Timedelta(minutes=RED_PAD_MIN)
    return [(t - pad, t + pad) for t in ts]


def _drop_red(pts: list[dict]) -> tuple[list[dict], int]:
    reds = _red_windows()
    if not reds or not pts: return pts, 0
    keep = []
    for p in pts:
        t = _tz(pd.DatetimeIndex([p["ts"]]))[0]
        if any(a <= t <= b for a, b in reds): continue
        keep.append(p)
    return keep, len(pts) - len(keep)


def _steady_from_wide(wide: pd.DataFrame, source: str) -> list[dict]:
    """执行器全部不动 ≥ MIN_HOLD_S 的窗口 → 后 40% 的均值"""
    wide = wide.copy(); wide.index = _tz(wide.index)
    w = wide[[c for c in INS + OUTS if c in wide.columns]].resample("1s").mean().ffill(limit=3)
    ins = [c for c in INS if c in w.columns]; outs = [c for c in OUTS if c in w.columns]
    if not ins or not outs: return []
    U = w[ins].round(2); moved = (U.diff().abs().sum(axis=1) > 0.05).values
    pts = []; start = 0
    for i in range(1, len(w) + 1):
        if i == len(w) or moved[i]:
            n = i - start
            if n >= MIN_HOLD_S:
                seg = w.iloc[start + int(n * (1 - TAIL)):i]
                if seg[outs].notna().all().all():
                    pts.append(dict(ts=str(seg.index[-1]), source=source, n=len(seg), **{c: float(seg[c].mean()) for c in ins + outs}))
            start = i
    return pts


def _steady_from_log(path: Path) -> list[dict]:
    """闭环日志：sp 不变的段，末尾 120 s 且被控量在容差内 → 一条"""
    d = pd.read_csv(path); pts = []
    if not all(f"y_{t}" in d.columns for t in OUTS): return pts
    spc = [f"sp_{t}" for t in OUTS]; key = d[spc].fillna("none").astype(str).apply(lambda r: "|".join(r.values), axis=1)
    for _, g in d.groupby((key != key.shift()).cumsum()):
        if len(g) < 180: continue
        tail = g.tail(120); ok = True
        for t, tol in CV_STEADY_TOL.items():
            sp = tail[f"sp_{t}"].iloc[0]
            if pd.notna(sp) and abs(tail[f"y_{t}"].mean() - float(sp)) > tol: ok = False
        if not ok: continue
        row = dict(ts=str(_tz(pd.DatetimeIndex([pd.Timestamp(tail["ts"].iloc[-1])]))[0]), source=f"loop:{path.stem}", n=len(tail))
        row.update({t: float(tail[f"act_{t}"].mean()) for t in INS if f"act_{t}" in tail})
        row.update({t: float(tail[f"y_{t}"].mean()) for t in OUTS}); pts.append(row)
    return pts


def _loop_spans() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    spans = []
    for f in glob.glob(str(ROOT / "dispatch/logs/arm_*.csv")):
        try:
            ts = pd.to_datetime(pd.read_csv(f, usecols=["ts"])["ts"], utc=True).dt.tz_convert(TZ)
            if len(ts): spans.append((ts.min(), ts.max()))
        except Exception: pass  # noqa: BLE001
    return spans


def build(verbose: bool = True) -> pd.DataFrame:
    """从头重建：建模数据 + 每日运行数据池（谁控的都算）+ 闭环日志；剔红灯；去重（闭环时段以闭环日志为准）"""
    pts = []
    for f, src in [(ROOT / "data/backup_0914/wide_200ms.parquet", "aprbs_0914"), (ROOT / "data/wide_200ms.parquet", "aprbs_0915")]:
        if f.exists(): pts += _steady_from_wide(pd.read_parquet(f), src)
    loops = _loop_spans()
    for f in sorted(glob.glob(str(ROOT / "data/health_pool/*.parquet"))):
        day = Path(f).stem
        for p in _steady_from_wide(pd.read_parquet(f), f"pool:{day}"):
            t = _tz(pd.DatetimeIndex([p["ts"]]))[0]
            if not any(a <= t <= b for a, b in loops): pts.append(p)                 # 闭环时段的点由闭环日志给（更准，带目标）
    for f in sorted(glob.glob(str(ROOT / "dispatch/logs/arm_*.csv"))): pts += _steady_from_log(Path(f))
    pts, n_red = _drop_red(pts)
    df = pd.DataFrame(pts).drop_duplicates(subset=["ts", "source"]); df.to_csv(DB, index=False, encoding="utf-8-sig")
    if verbose: print(f"稳态点 {len(df)} 条（剔红灯 {n_red}）：" + "，".join(f"{s} {n}" for s, n in df.source.str.split(":").str[0].value_counts().items()))
    return df


def add_from_log(path: Path) -> int:
    """闭环结束时追加（loop.py 调用）"""
    pts, _ = _drop_red(_steady_from_log(Path(path)))
    if not pts: return 0
    df = pd.read_csv(DB) if DB.exists() else pd.DataFrame()
    df = pd.concat([df, pd.DataFrame(pts)], ignore_index=True); df.to_csv(DB, index=False, encoding="utf-8-sig"); return len(pts)


def add_range(frm: str, to: str, note: str = "manual") -> int:
    """手动把一段测试时间的数据筛选进库：从网关历史拉 1 s 数据 → 稳态段 → 剔红灯 → 追加（同一时刻已有的点不重复）"""
    import requests
    base = CFG["gateway"]["base_url"]; tags = INS + OUTS
    a = pd.Timestamp(frm, tz=TZ); b = pd.Timestamp(to, tz=TZ); cols = {}
    for t in tags:
        j = requests.get(f"{base}/api/history/query", params=dict(tag_ids=t, from_ts=int(a.timestamp() * 1000), to_ts=int(b.timestamp() * 1000), interval_ms=0), timeout=180).json()
        if not j.get("success"): raise RuntimeError(j.get("message"))
        for d in j["data"]:
            pts = [p for p in d["points"] if p.get("val") is not None]
            if pts: cols[d["tag_id"]] = pd.Series([p["val"] for p in pts], index=pd.to_datetime([p["ts"] for p in pts], unit="ms", utc=True).tz_convert(TZ))
    wide = pd.DataFrame(cols)
    if wide.empty: print("网关没返回数据"); return 0
    pts, n_red = _drop_red(_steady_from_wide(wide, f"manual:{note}"))
    df = load() if DB.exists() else pd.DataFrame()
    if len(df):                                                          # 同一分钟已有点（比如闭环日志/每日池已收）就不重复
        have = set(pd.to_datetime(df["ts"], utc=True, format="ISO8601").dt.floor("min"))
        pts = [p for p in pts if pd.Timestamp(p["ts"]).tz_convert("UTC").floor("min") not in have]
    df = pd.concat([df, pd.DataFrame(pts)], ignore_index=True); df.to_csv(DB, index=False, encoding="utf-8-sig")
    print(f"{frm} → {to}：稳态段 {len(pts)} 条入库（剔红灯 {n_red}），库共 {len(df)} 点"); return len(pts)


def load() -> pd.DataFrame | None:
    return pd.read_csv(DB) if DB.exists() else None


def query(sp: dict, k: int = 5) -> dict:
    """sp: {out_tag: 目标} 只含有目标的量。返回 {level: '到过'|'插值'|'没去过', dist, u_est, y_est, nearest}
    距离 = 各目标量的 |差| 除以它的稳态容差（CV_STEADY_TOL，没定义的用 ys 的 10%），取最大——1 以内 = 到过；3 以内 = 插值；再远 = 没去过"""
    df = load()
    if df is None or not len(df): return dict(level="无库", msg="还没有稳态点数据库（python dispatch/steady_db.py build）")
    tags = [t for t, v in sp.items() if v is not None and t in df.columns]
    if not tags: return dict(level="无目标")
    pj = json.loads((ROOT / "sim/plant_n4sid.json").read_text(encoding="utf-8")); ys = dict(zip(pj["out_tags"], pj["ys"]))
    tol = {t: CV_STEADY_TOL.get(t, 0.1 * float(ys.get(t, 1.0))) for t in tags}
    D = np.max(np.stack([(df[t] - float(sp[t])).abs().values / tol[t] for t in tags]), 0)
    age = (pd.Timestamp.now(tz=TZ) - _tz(pd.to_datetime(df["ts"], utc=True, format="ISO8601"))).days.values.astype(float)
    recency = 0.5 ** (np.clip(age, 0, None) / HALF_LIFE_DAYS)                        # 新点优先：30 天权重减半（设备会变，以新为准）
    score = D / np.maximum(recency, 1e-3)                                             # 老点等效"更远"
    idx = np.argsort(score)[:k]; d0 = float(D[idx[0]]); near = df.iloc[idx]
    wts = recency[idx] / (D[idx] + 0.3); wts /= wts.sum()
    u_est = {t: float((near[t] * wts).sum()) for t in INS if t in near}; y_est = {t: float((near[t] * wts).sum()) for t in OUTS if t in near}
    level = "到过" if d0 <= 1 else ("插值" if d0 <= 3 else "没去过")
    n0 = df.iloc[idx[0]]
    head = {"到过": "真机到过这一带", "插值": "附近有实测点，按邻近点估", "没去过": "真机没到过这一带（最近的点也离得远），下面是外推"}[level]
    msg = (f"{head}：执行器大约 " + "，".join(f"{NAMES.get(t, t)}≈{v:.0f}" for t, v in u_est.items() if t in (CFG['analysis'].get('mpc_mvs') or INS))
           + "，" + "，".join(f"{NAMES.get(t, t)}≈{v:.2f}" for t, v in y_est.items() if t not in tags)
           + f"（最近实测点：{n0['source'].split(':')[0]} {str(n0['ts'])[:10]} " + "/".join(f"{NAMES.get(t, t)} {n0[t]:.2f}" for t in tags) + f"，距离 {d0:.1f} 个容差；库 {len(df)} 点）")
    return dict(level=level, dist=d0, u_est=u_est, y_est=y_est, nearest=n0.to_dict(), msg=msg)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build": build()
    elif len(sys.argv) > 3 and sys.argv[1] == "add": add_range(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "manual")
    elif len(sys.argv) > 2 and sys.argv[1] == "query":
        r = query(dict(zip(CV_STEADY_TOL, map(float, sys.argv[2:])))); print(r["level"], "|", r.get("msg"))   # 目标按 cv_zone 的顺序给（相变台：T8 ΔP）
    else: print(__doc__)
