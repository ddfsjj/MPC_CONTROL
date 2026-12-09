"""
analysis/despike.py —— 去尖峰（Hampel 滤波，只删不平滑）
=========================================
小白解释：
  实验台数据的随机噪声很小（<1% 信号幅度），**不需要**低通滤波——低通会把动态"抹平"、引入相位滞后，辨识出来的
  模型反而不准。真正要处理的是**偶发的坏点**：比如 E-FS 在 9/10 数据里有一次 2.27 → 16.86 → 4.4 的 0.8 s 跳变，
  泵根本没动，纯粹是仪表/通信抽风。这种点不删，N4SID 会把它当成真实响应去拟合。

  规则（Hampel）：每个点和前后 2 s 的中位数比，偏得超过 k 倍稳健标准差就是可疑点；
  但**可疑点连续超过 1 s 就不算尖峰**（那是真实阶跃，比如泵启动），保留。
  被判定为尖峰的点置 NaN，后面 ffill(limit=5) 自然补上。

  只对测量量做（流量 / 压力 / 温度 / 干度），执行器指令本来就是阶跃，不碰。
"""
from __future__ import annotations

import fnmatch

import numpy as np
import pandas as pd

DEFAULT = dict(window_s=2.0, k=5.0, max_len_s=1.0, grid_ms=200,
               cols=["econtrol_fs_*", "econtrol_em_*", "econtrol_ps_*", "econtrol_ts_*", "econtrol_ls_*", "tag_1785738730448"])


def hampel_mask(v: pd.Series, window: int, k: float, max_len: int) -> pd.Series:
    """返回布尔掩码：True = 尖峰。window / max_len 都是样本数。"""
    med = v.rolling(window, center=True, min_periods=3).median()
    mad = (v - med).abs().rolling(window, center=True, min_periods=3).median()
    # 量化信号 MAD 可能是 0 → 用整段 |Δ| 的 99% 分位做下限，别把正常变化当尖峰
    floor = float(v.diff().abs().quantile(0.99)) if v.notna().sum() > 50 else 0.0
    thr = np.maximum(k * 1.4826 * mad, max(floor, 1e-9))
    out = ((v - med).abs() > thr) & v.notna()
    if not out.any():
        return out
    # 连续可疑段超过 max_len 的不算尖峰（真实阶跃）；而且尖峰必须"回得来"：段后的值要回到段前附近
    grp = (out != out.shift()).cumsum()
    run_len = out.groupby(grp).transform("size")
    out = out & (run_len <= max_len)
    vals = v.to_numpy(); idx = np.flatnonzero(out.to_numpy()); keep = np.zeros(len(v), bool)
    if len(idx):
        breaks = np.flatnonzero(np.diff(idx) > 1) + 1
        for run in np.split(idx, breaks):
            i, j = run[0], run[-1]
            if i == 0 or j >= len(vals) - 1: continue
            pre, post, mid = vals[i - 1], vals[j + 1], np.nanmean(vals[i:j + 1])
            if np.isnan(pre) or np.isnan(post): continue
            if abs(post - pre) < 0.5 * abs(mid - pre):          # 回来了 → 是尖峰
                keep[i:j + 1] = True
    return pd.Series(keep, index=v.index)


def despike(wide: pd.DataFrame, cfg: dict | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    c = {**DEFAULT, **(cfg or {})}
    window = max(3, int(round(c["window_s"] * 1000 / c["grid_ms"])))
    max_len = max(1, int(round(c["max_len_s"] * 1000 / c["grid_ms"])))
    wide = wide.copy(); counts = {}
    for col in wide.columns:
        if not any(fnmatch.fnmatch(str(col), p) for p in c["cols"]):
            continue
        m = hampel_mask(wide[col], window, c["k"], max_len)
        n = int(m.sum())
        if n:
            wide.loc[m, col] = np.nan; counts[str(col)] = n
    return wide, counts
