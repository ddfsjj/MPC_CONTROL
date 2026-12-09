"""
health/refrig.py —— 工质物性（饱和压力–温度关系）+ 自动识别工质

小白解释：
  两相区里压力和温度是被工质"锁死"的：知道温度就知道压力（饱和曲线）。每种工质一条曲线。
  设备健康里的「P–T 饱和关系」体检项用它：压力表读数 ≈ Psat(温度表读数)，偏离 = 传感器漂 / 不凝气 / 工质变质。

  曲线从 CoolProp 生成一次，存成 health/refrigerants.json（温度 → 饱和压力 / 汽化潜热表）。
  运行时只查表插值，**不需要装 CoolProp**；换台子只要在 config.yaml rig.refrigerant 里选一个名字。

  自动识别：拿一段两相区数据（如蒸发器出口 PS-4 / TS-4），把库里每种工质的曲线都试一遍，
  看谁最贴（同时试"绝对压力"和"表压 = 绝对 − 101.3"两种口径）。

用法：
  python health/refrig.py --build                       # （装了 CoolProp 的机器上）重新生成 refrigerants.json
  python health/refrig.py --identify [--data data/wide_200ms.parquet] [--p econtrol_ps_4 --t econtrol_ts_4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
TABLE = ROOT / "health/refrigerants.json"

# 市面常用工质（名字 = CoolProp 名）：分组只是给界面下拉框看的
FLUIDS = {
    "低压工质（ORC / 泵驱两相冷却常用）": ["R1233zd(E)", "R245fa", "R1234ze(Z)", "R1336mzz(Z)", "R123", "R141b", "R365mfc", "Novec649"],
    "中压工质（家用 / 商用制冷）":           ["R134a", "R1234yf", "R1234ze(E)", "R152a", "R600a", "R22", "R407C"],
    "高压工质":                             ["R410A", "R32", "R404A", "R507A", "R125", "R290", "R717", "R744"],
    "混合工质（ASHRAE 编号；有温度滑移的取泡点压力）": ["R515B", "R515A", "R513A", "R450A", "R516A", "R454B", "R454C", "R452B", "R448A", "R449A"],
    "其他":                                 ["Water"],
}
# 混合工质：组分 + 质量分数（ASHRAE 34 标称配比）。CoolProp 没预置这些，用 HEOS 混合模型算；共沸 / 近共沸的很准，有滑移的按泡点（Q=0）存
MIX = {"R515B": (["R1234ze(E)", "R227ea"], [0.911, 0.089]), "R515A": (["R1234ze(E)", "R227ea"], [0.88, 0.12]), "R513A": (["R1234yf", "R134a"], [0.56, 0.44]),
       "R450A": (["R134a", "R1234ze(E)"], [0.42, 0.58]), "R516A": (["R1234yf", "R134a", "R152a"], [0.775, 0.085, 0.14]),
       "R454B": (["R32", "R1234yf"], [0.689, 0.311]), "R454C": (["R32", "R1234yf"], [0.215, 0.785]), "R452B": (["R32", "R1234yf", "R125"], [0.67, 0.26, 0.07]),
       "R448A": (["R32", "R125", "R1234yf", "R134a", "R1234ze(E)"], [0.26, 0.26, 0.20, 0.21, 0.07]), "R449A": (["R32", "R125", "R1234yf", "R134a"], [0.243, 0.247, 0.253, 0.257])}
ALL = [f for fs in FLUIDS.values() for f in fs]
NOTE = {"R515B": "R1234ze(E)+R227ea 共沸，曲线与 R1234ze(E) 几乎重合（自动识别分不开，请手选）", "R515A": "同 R515B 配比略不同", "R513A": "R134a 替代（共沸）", "R450A": "R134a 替代（滑移 0.6 K）", "R516A": "R134a 替代（共沸）",
        "R454B": "R410A 替代（滑移 1.5 K）", "R454C": "R404A 替代（滑移 6 K）", "R452B": "R410A 替代", "R448A": "R404A 替代（滑移 6 K）", "R449A": "R404A 替代（滑移 6 K）",
        "R1233zd(E)": "低压、不可燃、GWP≈1（新型泵驱两相冷却常用）", "R245fa": "低压、不可燃、GWP 高（老 ORC / 两相冷却常用）", "R134a": "中压、最常见", "R1234yf": "R134a 替代", "R1234ze(E)": "R134a 替代", "R410A": "空调常用", "R32": "空调常用", "R290": "丙烷（可燃）", "R600a": "异丁烷（可燃）", "R717": "氨", "R744": "CO₂（超高压）", "Water": "水", "Novec649": "3M 电子氟化液", "R1234ze(Z)": "低压 HFO", "R1336mzz(Z)": "低压 HFO"}
P_ATM = 101.325     # kPa


def build() -> dict:
    import CoolProp.CoolProp as CP
    out = {}
    for f in ALL:
        try:
            if f in MIX:                                                                        # 混合工质：逐点算泡点 / 露点，算不出（超临界）就停
                comps, w = MIX[f]; st = CP.AbstractState("HEOS", "&".join(comps)); st.set_mass_fractions(w)
                T, P, Pd, H = [], [], [], []
                for t in np.arange(173.15, 400, 1.0):
                    try:
                        st.update(CP.QT_INPUTS, 0, t); pb, hl = st.p(), st.hmass(); st.update(CP.QT_INPUTS, 1, t); pd_, hv = st.p(), st.hmass()
                        if not (np.isfinite(pb) and pb > 0): raise ValueError
                        T.append(t); P.append(pb / 1000); Pd.append(pd_ / 1000); H.append((hv - hl) / 1000)
                    except Exception:  # noqa: BLE001
                        if T: break
                T, P, Pd, H = map(np.array, (T, P, Pd, H)); tc = T[-1] + 1
                out[f] = dict(T_c=np.round(T - 273.15, 2).tolist(), P_kPa=np.round(P, 3).tolist(), P_dew_kPa=np.round(Pd, 3).tolist(), hfg_kJkg=np.round(H, 2).tolist(), T_crit_c=round(tc - 273.15, 1),
                              note=NOTE.get(f, ""), mix="+".join(f"{c} {int(round(x * 100))}%" for c, x in zip(comps, w)), bubble_dew_pct=round(float(np.max(np.abs(P - Pd) / P) * 100), 1))
                print(f"  {f:12s} {out[f]['T_c'][0]:6.0f}~{out[f]['T_c'][-1]:5.0f} ℃  Psat(20℃)={np.interp(20, out[f]['T_c'], P):.1f} kPa  {out[f]['mix']}  泡露点压差最大 {out[f]['bubble_dew_pct']}%"); continue
            tt, tc = CP.PropsSI("Ttriple", f), CP.PropsSI("Tcrit", f)
            T = np.arange(np.ceil(max(tt, 173.15)), np.floor(tc) - 1, 1.0)                     # 1 K 一格，从三相点（最低 −100 ℃）到临界点
            P = np.array([CP.PropsSI("P", "T", t, "Q", 0, f) for t in T]) / 1000.0            # kPa
            H = np.array([(CP.PropsSI("H", "T", t, "Q", 1, f) - CP.PropsSI("H", "T", t, "Q", 0, f)) for t in T]) / 1000.0   # 汽化潜热 kJ/kg
            out[f] = dict(T_c=np.round(T - 273.15, 2).tolist(), P_kPa=np.round(P, 3).tolist(), hfg_kJkg=np.round(H, 2).tolist(), T_crit_c=round(tc - 273.15, 1), note=NOTE.get(f, ""))
            print(f"  {f:12s} {out[f]['T_c'][0]:6.0f}~{out[f]['T_c'][-1]:5.0f} ℃  Psat(20℃)={np.interp(20, out[f]['T_c'], P):.1f} kPa")
        except Exception as e:  # noqa: BLE001
            print(f"  {f}: 跳过（{e}）")
    TABLE.write_text(json.dumps(dict(groups=FLUIDS, fluids=out), ensure_ascii=False), encoding="utf-8")
    return out


_TAB: dict | None = None; _TAB_MT = 0.0


def table() -> dict:
    """工质表（文件改了自动重读，重建库不用重启服务）"""
    global _TAB, _TAB_MT
    mt = TABLE.stat().st_mtime if TABLE.exists() else 0.0
    if _TAB is None or mt != _TAB_MT: _TAB = json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else dict(groups={}, fluids={}); _TAB_MT = mt
    return _TAB


def fluids() -> list[dict]:
    """给界面的列表：[{name, group, note, T_crit_c}]"""
    t = table(); return [dict(name=f, group=g, note=t["fluids"].get(f, {}).get("note", ""), T_crit_c=t["fluids"].get(f, {}).get("T_crit_c")) for g, fs in t["groups"].items() for f in fs if f in t["fluids"]]


def psat(T_c, fluid: str, gauge: bool = False):
    """饱和压力 kPa（T 单位 ℃；gauge=True 给表压）。曲线外 → NaN。log P 对 T 插值（更准）"""
    f = table()["fluids"].get(fluid)
    if not f: raise KeyError(f"工质库里没有 {fluid}（可选：{', '.join(table()['fluids'])}）")
    T = np.asarray(T_c, float); Tt, Pt = np.array(f["T_c"]), np.log(np.array(f["P_kPa"]))
    p = np.exp(np.interp(T, Tt, Pt, left=np.nan, right=np.nan))
    return p - (P_ATM if gauge else 0.0)


def tsat(P_kPa, fluid: str, gauge: bool = False):
    f = table()["fluids"][fluid]; Tt, Pt = np.array(f["T_c"]), np.log(np.array(f["P_kPa"]))
    return np.interp(np.log(np.asarray(P_kPa, float) + (P_ATM if gauge else 0.0)), Pt, Tt, left=np.nan, right=np.nan)


def hfg(T_c, fluid: str):
    f = table()["fluids"][fluid]; return np.interp(np.asarray(T_c, float), f["T_c"], f["hfg_kJkg"], left=np.nan, right=np.nan)


_CFG: tuple[str, bool] | None = None


def from_config(cfg_path=None) -> tuple[str, bool]:
    """(工质名, 是否表压) ← config.yaml 的 rig.refrigerant / rig.pressure_gauge

    离线重放 / 假台统一从这里取，**别再各自硬编码 FLUID**。硬编码不会报错，只会在换工质或换
    表压/绝压口径之后静默算错饱和温度：例如拿 R22 的表去查 R1233zd 的压力，tsat(118 kPa) 会返
    −32 ℃ 而不是 22.2 ℃ → 温升上限被夹到地板、ETV1 那一列在 QP 里趋近 0 → 表现成"阀怎么都不动"，
    日志上完全看不出来（11/18 踩过）。
    """
    global _CFG
    if cfg_path is None and _CFG is not None:
        return _CFG
    p = Path(cfg_path) if cfg_path else ROOT / "config.yaml"
    import yaml
    rig = ((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("rig") or {}) if p.exists() else {}
    fluid, gauge = str(rig.get("refrigerant") or ""), bool(rig.get("pressure_gauge", False))
    if not fluid:
        raise ValueError(f"{p} 里没有 rig.refrigerant —— 离线脚本不从默认值猜工质")
    if fluid not in table()["fluids"]:
        raise KeyError(f"config 指定的工质 {fluid} 不在 {TABLE.name} 里（缺表先跑 health/refrig.py --build）")
    if cfg_path is None:
        _CFG = (fluid, gauge)
    return fluid, gauge


def identify(P: np.ndarray, T: np.ndarray, top: int = 6) -> list[dict]:
    """给两相区的 (压力 kPa, 温度 ℃) 样本，按贴合程度给工质排名。
    每种工质、每种压力口径（绝对 / 表压）算：中位绝对误差 (kPa) 和相对误差 (%)；按相对误差排。"""
    P, T = np.asarray(P, float), np.asarray(T, float); m = np.isfinite(P) & np.isfinite(T); P, T = P[m], T[m]
    rows = []
    for f in table()["fluids"]:
        for gauge in (False, True):
            pp = psat(T, f, gauge); ok = np.isfinite(pp)
            if ok.sum() < 20: continue
            err = P[ok] - pp[ok]; rel = np.median(np.abs(err) / np.maximum(np.abs(P[ok]), 1)) * 100
            rows.append(dict(fluid=f, gauge=gauge, mae_kPa=float(np.median(np.abs(err))), bias_kPa=float(np.median(err)), rel_pct=float(rel), n=int(ok.sum())))
    rows.sort(key=lambda r: r["rel_pct"])
    best = {}
    for r in rows:                                                  # 每种工质只留最好的口径
        if r["fluid"] not in best: best[r["fluid"]] = r
    return list(best.values())[:top]


def identify_df(df: pd.DataFrame, p_tag: str, t_tag: str, dry_tag: str | None = None, top: int = 6) -> dict:
    """从一张宽表里挑两相区样本（干度 0.02~1 若有干度点位）做识别"""
    m = df[p_tag].notna() & df[t_tag].notna()
    if dry_tag and dry_tag in df.columns: m &= (df[dry_tag] > 0.02) & (df[dry_tag] < 1)
    if m.sum() < 20: return dict(ok=False, msg=f"两相区样本只有 {int(m.sum())} 个，不够识别（要泵开着、真在蒸发的数据）")
    rk = identify(df.loc[m, p_tag].to_numpy(), df.loc[m, t_tag].to_numpy(), top)
    return dict(ok=True, n=int(m.sum()), p_tag=p_tag, t_tag=t_tag, ranking=rk,
                msg=(f"最贴的是 {rk[0]['fluid']}（{'表压' if rk[0]['gauge'] else '绝对压力'}口径，中位误差 {rk[0]['mae_kPa']:.1f} kPa / {rk[0]['rel_pct']:.1f}%）"
                     + ("" if len(rk) < 2 or rk[1]["rel_pct"] > 2 * rk[0]["rel_pct"] + 1 else f"；但 {rk[1]['fluid']} 也接近（{rk[1]['rel_pct']:.1f}%），请人工确认")) if rk else "识别失败")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--identify", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data/wide_200ms.parquet")); ap.add_argument("--p", default=""); ap.add_argument("--t", default="")
    a = ap.parse_args()
    if a.build: build(); print(f"已写 {TABLE}")
    if a.identify:
        import yaml
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")); rig = cfg.get("rig") or {}; pt = rig.get("pt_check") or {}
        p, t = a.p or pt.get("p", "econtrol_ps_4"), a.t or pt.get("t", "econtrol_ts_4")
        df = pd.read_parquet(a.data); r = identify_df(df, p, t, (rig.get("dryness") or {}).get("value"))
        print(r["msg"])
        for x in r.get("ranking", []): print(f"  {x['fluid']:12s} {'表压' if x['gauge'] else '绝压'}  中位误差 {x['mae_kPa']:6.1f} kPa ({x['rel_pct']:.2f}%)  偏置 {x['bias_kPa']:+.1f} kPa")
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
