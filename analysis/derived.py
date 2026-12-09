"""
analysis/derived.py —— 派生点位：用公式从网关原始点位算出来的信号
=========================================
小白解释：
  网关里只有传感器直接量到的东西（压力、温度、流量……）。但控制目标常常是"算出来"的量，比如
    Tray 压差      = P12 − P16
    泵前过冷度     = 饱和温度(P8) − T8
    铜板过热度     = 铜板温度 − 饱和温度(P16)
  这个文件让你在 config.yaml 的 derived: 段用一行公式定义这些量，起一个虚拟点位 id（建议 derived_ 开头）。
  定义好之后，平台各处（采集宽表、闭环每拍读值、影子、体检、界面点位表）都把它当普通点位用：
  可以做被控量、可以做监视点、可以进模型。它们不可写（不是执行器）。

config.yaml 写法：
  derived:
    - id: derived_dp_tray            # 虚拟点位 id（字母数字下划线，别和网关点位重名）
      name: Tray压差                  # 显示名
      unit: kPa
      expr: cdu_s7_p_12 - cdu_s7_p_16     # 公式：直接写点位 id 当变量
      range: [-50, 1000]              # 可选：物理量程，算出来超出就当坏值（NaN）
    - id: derived_subcool_pump
      name: 泵前过冷度
      unit: K
      expr: tsat(cdu_s7_p_8) - cdu_s7_t_8

公式里能用的东西：
  运算      + - * / ** ( )   比较 < > <= >= == !=（配合 where 用）
  工质      tsat(P_kPa) 饱和温度℃   psat(T_c) 饱和压力kPa   hfg(T_c) 汽化潜热kJ/kg
            ——工质和表压/绝压取 config rig.refrigerant / rig.pressure_gauge
  数学      abs sqrt exp log clip(x,lo,hi) where(条件, a, b)
  多点聚合  max(a,b,c…) min(…) mean(…) sum(…)：逐时刻取几个点位的最大/最小/平均/和，坏值（NaN）自动忽略
  通配聚合  pmax("power_s7_g1_c[1-8]_t_temperature_*") pmin(…) pmean(…) psum(…)：按通配符一次选一批点位再聚合
  引用别的派生点：按 derived 列表顺序，后面的可以用前面的。

用法（代码）：
  from analysis.derived import DerivedSet
  ds = DerivedSet.from_config(cfg)             # 读 config derived 段
  wide = ds.apply_df(wide)                     # 离线：给宽表加派生列
  d = ds.apply_row(d)                          # 在线：给一拍的 {tag: value} 加派生值
  ds.expand_tags(tags)                         # 在线读值前：把要读的派生点换成它依赖的原始点
命令行：
  python -X utf8 analysis/derived.py            # 用网关实时值试算 config 里所有派生点
  python -X utf8 analysis/derived.py --df data/wide_200ms.parquet   # 用宽表试算，打印统计
本文件不写任何点位。
"""
from __future__ import annotations

import ast
import fnmatch
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Compare, ast.Load,
                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Mod,
                  ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq, ast.BoolOp, ast.And, ast.Or)
_FUNCS_MULTI = ("max", "min", "mean", "sum")
_FUNCS_PAT = ("pmax", "pmin", "pmean", "psum")
_FUNCS_OTHER = ("tsat", "psat", "hfg", "abs", "sqrt", "exp", "log", "clip", "where")
FUNCS = _FUNCS_MULTI + _FUNCS_PAT + _FUNCS_OTHER


def _nan_agg(kind: str, arrs: list):
    """逐元素聚合，忽略 NaN；输入可以是标量 / Series / ndarray 混合"""
    if not arrs: return np.nan
    if any(isinstance(a, pd.Series) for a in arrs):
        idx = next(a.index for a in arrs if isinstance(a, pd.Series))
        M = pd.concat([a if isinstance(a, pd.Series) else pd.Series(float(a), index=idx) for a in arrs], axis=1)
        return getattr(M, kind)(axis=1, skipna=True)
    v = np.array([float(a) for a in arrs], float)
    if np.all(np.isnan(v)): return np.nan
    return {"max": np.nanmax, "min": np.nanmin, "mean": np.nanmean, "sum": np.nansum}[kind](v)


def _where(cond, a, b):
    if isinstance(cond, pd.Series): return pd.Series(np.where(cond.fillna(False).astype(bool), a, b), index=cond.index)
    return a if bool(cond) else b


def _clip(x, lo, hi):
    return x.clip(lo, hi) if isinstance(x, pd.Series) else float(np.clip(x, lo, hi))


def _f1(fn):
    """标量 / Series 通吃的一元数学函数"""
    def g(x):
        return pd.Series(fn(x.values.astype(float)), index=x.index) if isinstance(x, pd.Series) else float(fn(float(x)))
    return g


@dataclass
class Derived:
    id: str
    expr: str
    name: str = ""
    unit: str = ""
    range: tuple[float, float] | None = None
    tree: ast.Expression = field(default=None, repr=False)
    names: set[str] = field(default_factory=set, repr=False)      # 公式里直接写的变量名
    patterns: list[str] = field(default_factory=list, repr=False)  # 通配聚合里的模式


class DerivedSet:
    def __init__(self, items: list[dict], fluid: str = "", gauge: bool = False, ranges: dict | None = None):
        self.fluid, self.gauge = fluid or "", bool(gauge)
        self.ranges = list((ranges or {}).items())          # collect.physical_range：在线读值也按它把垃圾值（−200 断线、400、238857939）变 NaN
        self._range_cache: dict[str, tuple | None] = {}
        self.items: list[Derived] = []
        seen = set()
        for it in items or []:
            d = Derived(id=str(it.get("id") or "").strip(), expr=str(it.get("expr") or "").strip(), name=str(it.get("name") or ""), unit=str(it.get("unit") or ""),
                        range=tuple(it["range"]) if it.get("range") else None)
            err = self.check(d.id, d.expr, seen)
            if err: raise ValueError(f"派生点 {d.id or '(无 id)'}：{err}")
            d.tree = ast.parse(d.expr, mode="eval")
            for n in ast.walk(d.tree):
                if isinstance(n, ast.Name) and n.id not in FUNCS: d.names.add(n.id)
                if isinstance(n, ast.Call) and n.func.id in _FUNCS_PAT: d.patterns.append(n.args[0].value)
            self.items.append(d); seen.add(d.id)
        self.by_id = {d.id: d for d in self.items}

    @classmethod
    def from_config(cls, cfg: dict) -> "DerivedSet":
        rig = cfg.get("rig") or {}
        return cls(cfg.get("derived") or [], rig.get("refrigerant") or "", rig.get("pressure_gauge", False), (cfg.get("collect") or {}).get("physical_range"))

    def _range_of(self, tag: str):
        if tag not in self._range_cache:
            self._range_cache[tag] = next((tuple(v) for pat, v in self.ranges if fnmatch.fnmatch(tag, pat)), None)
        return self._range_cache[tag]

    def clean_row(self, d: dict[str, float]) -> dict[str, float]:
        """按 collect.physical_range 把一拍里超量程的原始值去掉（和采集宽表同一套规则）"""
        if not self.ranges: return d
        out = {}
        for k, v in d.items():
            r = self._range_of(k)
            if r is None or (v is not None and r[0] <= v <= r[1]): out[k] = v
        return out

    @classmethod
    def load(cls, cfg_path: Path = ROOT / "config.yaml") -> "DerivedSet":
        import yaml
        return cls.from_config(yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")))

    # ---------- 校验 ----------
    @staticmethod
    def check(id_: str, expr: str, known_derived: set[str] | None = None) -> str | None:
        """返回错误说明；None = 合法。只做语法/白名单检查，不看点位存不存在"""
        if not id_ or not _ID_RE.match(id_): return "id 只能用字母、数字、下划线，且不能以数字开头"
        if not expr: return "公式为空"
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as e:
            return f"公式语法错误：{e.msg}（第 {e.offset} 个字符附近）"
        for n in ast.walk(tree):
            if not isinstance(n, _ALLOWED_NODES): return f"不允许的写法：{type(n).__name__}"
            if isinstance(n, ast.Call):
                if not isinstance(n.func, ast.Name) or n.func.id not in FUNCS: return f"不认识的函数：{ast.unparse(n.func)}（可用：{', '.join(FUNCS)}）"
                if n.keywords: return "函数不接受关键字参数"
                if n.func.id in _FUNCS_PAT:
                    if len(n.args) != 1 or not isinstance(n.args[0], ast.Constant) or not isinstance(n.args[0].value, str): return f'{n.func.id} 要写成 {n.func.id}("通配模式")'
                elif n.func.id in ("tsat", "psat", "hfg", "abs", "sqrt", "exp", "log") and len(n.args) != 1: return f"{n.func.id} 只接受 1 个参数"
                elif n.func.id == "clip" and len(n.args) != 3: return "clip(x, 下限, 上限)"
                elif n.func.id == "where" and len(n.args) != 3: return "where(条件, 成立时的值, 不成立时的值)"
            if isinstance(n, ast.Constant) and not isinstance(n.value, (int, float, str)): return f"不允许的常量：{n.value!r}"
        calls = {id(c.func) for c in ast.walk(tree) if isinstance(c, ast.Call)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id in FUNCS and id(n) not in calls: return f"{n.id} 是函数，要加括号"
        if known_derived is not None and id_ in known_derived: return "id 重复"
        return None

    # ---------- 依赖 ----------
    def deps(self, ids: list[str] | None = None, available: list[str] | None = None) -> list[str]:
        """这些派生点需要哪些原始点位（递归展开派生引用；通配用 available 列表展开）"""
        want = [d for d in self.items if ids is None or d.id in ids]
        out: list[str] = []; stack = list(want); seen = set()
        while stack:
            d = stack.pop()
            if d.id in seen: continue
            seen.add(d.id)
            for n in sorted(d.names):
                if n in self.by_id: stack.append(self.by_id[n])
                else: out.append(n)
            for pat in d.patterns:
                out += [t for t in (available or []) if fnmatch.fnmatch(t, pat)]
        return list(dict.fromkeys(out))

    def expand_tags(self, tags: list[str], available: list[str] | None = None) -> list[str]:
        """在线读值前用：把列表里的派生点换成它依赖的原始点，其余原样保留，去重"""
        ids = [t for t in tags if t in self.by_id]
        raw = [t for t in tags if t not in self.by_id]
        return list(dict.fromkeys(raw + self.deps(ids, available)))

    # ---------- 计算 ----------
    def _env(self, get, keys: list[str]) -> dict:
        from health import refrig
        fl, gauge = self.fluid, self.gauge
        def need_fluid(fn, with_gauge=True):
            def g(x):
                if not fl: raise ValueError("公式用了工质函数，但 config rig.refrigerant 没选工质")
                args = (fl, gauge) if with_gauge else (fl,)
                r = fn(x.values.astype(float), *args) if isinstance(x, pd.Series) else float(fn(float(x), *args))
                return pd.Series(r, index=x.index) if isinstance(x, pd.Series) else r
            return g
        def pat(kind):
            def g(p): return _nan_agg(kind, [get(k) for k in keys if fnmatch.fnmatch(k, p)])
            return g
        return {"__builtins__": {},
                "tsat": need_fluid(refrig.tsat), "psat": need_fluid(refrig.psat), "hfg": need_fluid(refrig.hfg, False),
                "abs": _f1(np.abs), "sqrt": _f1(np.sqrt), "exp": _f1(np.exp), "log": _f1(np.log), "clip": _clip, "where": _where,
                "max": lambda *a: _nan_agg("max", list(a)), "min": lambda *a: _nan_agg("min", list(a)),
                "mean": lambda *a: _nan_agg("mean", list(a)), "sum": lambda *a: _nan_agg("sum", list(a)),
                "pmax": pat("max"), "pmin": pat("min"), "pmean": pat("mean"), "psum": pat("sum")}

    def _eval_one(self, d: Derived, env: dict, get, nan):
        loc = {}
        for n in d.names:
            v = get(n)
            loc[n] = nan if v is None else v
        try:
            r = eval(compile(d.tree, f"<derived {d.id}>", "eval"), env, loc)  # noqa: S307 —— 语法树已白名单校验，__builtins__ 为空
        except ZeroDivisionError:
            r = nan
        if d.range is not None:
            lo, hi = d.range
            if isinstance(r, pd.Series): r = r.where((r >= lo) & (r <= hi))
            elif not (lo <= r <= hi): r = np.nan
        return r

    def apply_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """离线：给宽表加派生列（缺的原始列当 NaN）"""
        if not self.items: return df
        df = df.copy()
        nan = pd.Series(np.nan, index=df.index)
        get = lambda k: df[k].astype(float) if k in df.columns else None  # noqa: E731
        env = self._env(get, list(df.columns))
        for d in self.items:
            r = self._eval_one(d, env, get, nan)
            df[d.id] = r if isinstance(r, pd.Series) else pd.Series(float(r), index=df.index)
        return df

    def apply_row(self, d: dict[str, float], ids: list[str] | None = None) -> dict[str, float]:
        """在线：先按物理量程剔坏值，再给一拍的 {tag: value} 加派生值（只加算得出有限值的；算不出的不加，调用方按缺数据处理）"""
        out = self.clean_row(dict(d))
        if not self.items: return out
        get = lambda k: out.get(k)  # noqa: E731
        env = self._env(get, list(out.keys()))
        for it in self.items:
            if ids is not None and it.id not in ids: continue
            try:
                r = self._eval_one(it, env, get, np.nan)
                r = float(r)
            except Exception:  # noqa: BLE001
                r = np.nan
            if np.isfinite(r): out[it.id] = r
        return out

    def names(self) -> dict[str, str]:
        return {d.id: d.name or d.id for d in self.items}

    def as_tags(self) -> list[dict]:
        """给界面点位表用：长得像网关点位，多一个 derived: true"""
        return [dict(id=d.id, name=d.name or d.id, unit=d.unit, writable=False, derived=True, expr=d.expr) for d in self.items]


def _main():
    import argparse, yaml, requests
    ap = argparse.ArgumentParser(description="试算 config.yaml derived 段")
    ap.add_argument("--df", help="用这个宽表 parquet 试算（默认用网关实时值）")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    try:                                 # 11/16：有线优先 → 无线回退
        import gateway_url; cfg["gateway"]["base_url"] = gateway_url.resolve(cfg)
    except Exception:                    # noqa: BLE001
        pass
    ds = DerivedSet.from_config(cfg)
    if not ds.items: print("config.yaml 没有 derived 段"); return
    print(f"{len(ds.items)} 个派生点（工质 {ds.fluid or '未选'}，{'表压' if ds.gauge else '绝压'}）")
    if a.df:
        df = ds.apply_df(pd.read_parquet(a.df))
        for d in ds.items:
            s = df[d.id]
            print(f"  {d.id:28s} {d.name:12s} 有效 {s.notna().mean()*100:5.1f}%  均值 {s.mean():.3f}  min {s.min():.3f}  max {s.max():.3f} {d.unit}")
        return
    base = cfg["gateway"]["base_url"]
    tags = [t["id"] for t in requests.get(f"{base}/api/tags", timeout=10).json()["data"]]
    need = ds.deps(available=tags)
    vals = requests.get(f"{base}/api/tags/values", params=dict(tag_ids=",".join(need)), timeout=10).json()
    d = {x["id"]: float(x["value"]) for x in vals.get("data", []) if x.get("value") is not None and x.get("quality", 192) == 192}
    miss = [t for t in need if t not in d]
    if miss: print(f"  网关没给这些原始点（{len(miss)}）：{', '.join(miss[:8])}{' …' if len(miss) > 8 else ''}")
    out = ds.apply_row(d)
    for it in ds.items:
        v = out.get(it.id)
        print(f"  {it.id:28s} {it.name:12s} = {v:.3f} {it.unit}" if v is not None else f"  {it.id:28s} {it.name:12s} = 算不出（缺原始点或工质）")


if __name__ == "__main__":
    _main()
