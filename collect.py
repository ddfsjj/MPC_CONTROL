"""
collect.py —— A-1 采集层
=========================================
做三件事：
  1. 从网关拉指定时间段、指定点位的【原始】历史数据（只读，不写任何东西）
  2. 把带抖动的时间戳对齐到 200 ms 的均匀网格（零阶保持）
  3. 存成文件：
       data/raw_long.parquet   原始长表（保留原始时间戳 + 质量码，用于追溯）
       data/wide_200ms.parquet 宽表（一行一个时刻，一列一个点位）← 后面所有分析都用它
       data/wide_200ms.csv     同上，中文表头，可直接用 Excel 打开
       data/tags.json          点位表快照
       data/meta.json          这次采集的元信息（时间段、点位数、行数）

用法：  python collect.py            （按 config.yaml 的设置跑）
        python collect.py --from "2026-09-20 10:30" --to "2026-09-20 17:20" --interval-ms 1000 --grid-ms 1000 --out first_look
            --interval-ms  让网关在服务端先按这个周期平均（0 = 原始 50/200 ms）：看长时段、先摸情况时用，量小很多
            --grid-ms      宽表网格（默认 config collect.grid_ms；用了 --interval-ms 就至少等于它）
            --out          输出文件名前缀（默认 wide_200ms；给一次性分析用别的名字，不覆盖建模用的宽表）
            --tags         只采这些点位（通配，如 "cdu_s7_*" "power_s7_g[1-3]_c[1-8]_*"），默认按 config collect.tags
注意：网关历史接口的质量码是有符号字节（192 会返回成 −64），这里统一 +256 还原。
"""
import fnmatch
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

HERE = Path(__file__).parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_config() -> dict:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    # 11/16：网关地址解析（有线优先 → 无线回退 → 都不通退回主地址；环境变量最高优先）。
    # 用 base_url 的脚本大多从这里拿配置，所以只改这一处；探活结果进程内缓存，不会每个请求都探。
    try:
        from gateway_url import resolve
        cfg["gateway"]["base_url"] = resolve(cfg)
    except ImportError:            # 单独拷走 collect.py 用时也能跑（保持旧行为）
        pass
    return cfg


# ------------------------------------------------------------
# 1. 时间窗口
# ------------------------------------------------------------
def resolve_window(cfg: dict):
    """把 config 里的时间设置换算成毫秒时间戳 (from_ms, to_ms)"""
    w = cfg["window"]
    tz = w.get("timezone", "Asia/Shanghai")
    if w["mode"] == "last":
        to = pd.Timestamp.now(tz=tz)
        frm = to - pd.Timedelta(minutes=w["last_minutes"])
    else:
        frm = pd.Timestamp(w["from"], tz=tz)
        to = pd.Timestamp(w["to"], tz=tz)
    return int(frm.timestamp() * 1000), int(to.timestamp() * 1000), tz


# ------------------------------------------------------------
# 2. 网关接口（只有 GET，没有写操作）
# ------------------------------------------------------------
def fetch_tags(base: str, timeout: float) -> list[dict]:
    r = requests.get(f"{base}/api/tags", timeout=timeout)
    r.raise_for_status()
    j = r.json()
    if not j.get("success"):
        raise RuntimeError(f"/api/tags 返回失败: {j}")
    return j["data"]


def fetch_history(base: str, tag_ids: list[str], frm: int, to: int, timeout: float, interval_ms: int = 0) -> list[dict]:
    params = {"tag_ids": ",".join(tag_ids), "from_ts": frm, "to_ts": to, "interval_ms": int(interval_ms)}   # interval_ms>0：网关服务端按周期平均
    r = requests.get(f"{base}/api/history/query", params=params, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    if not j.get("success"):
        raise RuntimeError(f"/api/history/query 返回失败: {j.get('message')}")
    return j["data"]


def collect_raw(base: str, tag_ids: list[str], frm: int, to: int, c: dict, timeout: float, interval_ms: int = 0) -> pd.DataFrame:
    """分批(点位)、分段(时间)拉取；被截断的段自动对半再拉。返回长表。"""
    chunk_ms = c["chunk_minutes"] * 60_000 * (max(1, interval_ms // 50) if interval_ms else 1)   # 服务端降采样后每段可以拉长一些
    nb = c["batch_tags"]
    starts = list(range(frm, to, chunk_ms))
    total = len(starts) * math.ceil(len(tag_ids) / nb)
    done = 0
    frames: list[pd.DataFrame] = []

    for s in starts:
        e = min(s + chunk_ms, to)
        for i in range(0, len(tag_ids), nb):
            batch = tag_ids[i : i + nb]
            stack = [(s, e)]
            while stack:
                a, b = stack.pop()
                for attempt in range(3):  # 网络抖动重试 3 次
                    try:
                        data = fetch_history(base, batch, a, b, timeout, interval_ms)
                        break
                    except Exception as ex:  # noqa: BLE001
                        log(f"    请求失败({attempt+1}/3): {ex}")
                        time.sleep(2)
                else:
                    raise SystemExit("连续 3 次请求失败，停止。")

                truncated = [d["tag_id"] for d in data if d.get("truncated")]
                if truncated and (b - a) > 10_000:
                    m = (a + b) // 2
                    stack += [(a, m), (m, b)]  # 太长被截断 → 对半切
                    continue
                for d in data:
                    pts = d.get("points") or []
                    if pts:
                        df = pd.DataFrame(pts)
                        if "qual" not in df.columns:
                            df["qual"] = 192
                        df["tag_id"] = d["tag_id"]
                        frames.append(df[["tag_id", "ts", "val", "qual"]])
            done += 1
            log(f"  拉取进度 {done}/{total}")

    if not frames:
        raise SystemExit("这个时间段里一条数据都没有，换个时间段试试。")

    raw = pd.concat(frames, ignore_index=True)
    raw["ts"] = raw["ts"].astype("int64")
    raw["val"] = pd.to_numeric(raw["val"], errors="coerce")
    raw["qual"] = pd.to_numeric(raw["qual"], errors="coerce").fillna(192).astype("int64")
    raw.loc[raw["qual"] < 0, "qual"] += 256                           # 相变原型机网关历史接口的质量码是有符号字节：−64 = 192
    raw = raw.drop_duplicates(["tag_id", "ts"]).sort_values(["tag_id", "ts"]).reset_index(drop=True)
    return raw


QUAL_OUT_OF_RANGE = 1  # 自定义质量码：超出物理量程（不在 good_quality 里，后面会当坏数据）


def apply_physical_range(raw: pd.DataFrame, ranges: dict) -> pd.DataFrame:
    """
    PLC 偶尔会读出 238857939 这种垃圾值。按 config 里的物理量程把它们标成坏质量码，
    这样后面对齐网格时会自动当成空值，不会污染训练数据。
    """
    if not ranges:
        return raw
    n_bad = 0
    for tag, g in raw.groupby("tag_id", sort=False).groups.items():
        lo_hi = next((v for pat, v in ranges.items() if fnmatch.fnmatch(tag, pat)), None)
        if lo_hi is None:
            continue
        lo, hi = lo_hi
        v = raw.loc[g, "val"]
        bad = g[(v < lo) | (v > hi)]
        if len(bad):
            raw.loc[bad, "qual"] = QUAL_OUT_OF_RANGE
            n_bad += len(bad)
            log(f"  [量程] {tag}: {len(bad)} 个值超出 [{lo}, {hi}]，已标为坏数据")
    if n_bad == 0:
        log("  [量程] 没有发现超出物理量程的值")
    return raw


# ------------------------------------------------------------
# 3. 对齐到均匀网格
# ------------------------------------------------------------
def to_grid(raw: pd.DataFrame, grid_ms: int, tol_ms: int, good_q: list[int], tz: str) -> pd.DataFrame:
    """
    原始时间戳有 ±30% 抖动（实测 161~266 ms）。
    这里造一条严格每 200 ms 一格的时间轴，每格取"这一刻之前最近的一个好数据"（零阶保持）。
    如果之前 tol_ms 内都没有好数据，就填空值 NaN，绝不用过期的旧值冒充。
    """
    t0 = (raw["ts"].min() // grid_ms) * grid_ms
    t1 = raw["ts"].max()
    grid = pd.DataFrame({"ts": np.arange(t0, t1 + grid_ms, grid_ms, dtype="int64")})

    cols: dict[str, np.ndarray] = {}
    for tag, g in raw.groupby("tag_id", sort=False):
        g = g[["ts", "val", "qual"]].copy()
        g.loc[~g["qual"].isin(good_q), "val"] = np.nan  # 坏质量码 → 空
        g = g.dropna(subset=["val"]).sort_values("ts")
        if g.empty:
            continue
        m = pd.merge_asof(grid, g[["ts", "val"]], on="ts", direction="backward", tolerance=tol_ms)
        cols[tag] = m["val"].to_numpy()

    idx = pd.to_datetime(grid["ts"], unit="ms", utc=True).dt.tz_convert(tz)
    wide = pd.DataFrame(cols, index=idx)
    wide.index.name = "time"
    return wide


# ------------------------------------------------------------
# 主流程
# ------------------------------------------------------------
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="从网关拉历史数据 → 宽表（只读）")
    ap.add_argument("--from", dest="frm"); ap.add_argument("--to")
    ap.add_argument("--interval-ms", type=int, default=0, help="网关服务端先按这个周期平均；0 = 原始")
    ap.add_argument("--grid-ms", type=int, default=0, help="宽表网格 ms；0 = config collect.grid_ms")
    ap.add_argument("--out", default="wide_200ms", help="输出文件名前缀")
    ap.add_argument("--tags", nargs="*", default=None, help="只采这些点位（通配）")
    a = ap.parse_args()
    cfg = load_config()
    base = __import__("os").environ.get("RIG_GW") or cfg["gateway"]["base_url"]   # 只读；直连不通可 set RIG_GW=http://172.16.21.97:15173/gateway
    timeout = cfg["gateway"]["timeout_s"]
    c = dict(cfg["collect"])
    if a.frm and a.to: cfg["window"] = {**cfg["window"], "mode": "range", "from": a.frm, "to": a.to}
    if a.grid_ms: c["grid_ms"] = a.grid_ms
    if a.interval_ms: c["grid_ms"] = max(c["grid_ms"], a.interval_ms); c["hold_tolerance_ms"] = max(c["hold_tolerance_ms"], 2 * a.interval_ms)
    frm, to, tz = resolve_window(cfg)

    log(f"时间窗口: {pd.Timestamp(frm, unit='ms', tz=tz)}  →  {pd.Timestamp(to, unit='ms', tz=tz)}"
        f"  （{(to - frm) / 60000:.1f} 分钟）")

    tags = fetch_tags(base, timeout)
    (DATA / "tags.json").write_text(json.dumps(tags, ensure_ascii=False, indent=1), encoding="utf-8")
    from analysis.derived import DerivedSet
    ds = DerivedSet.from_config(cfg)                                    # 派生点位（config derived 段）
    all_ids = [t["id"] for t in tags]
    want = a.tags if a.tags else c["tags"]
    if want == "all": tag_ids = all_ids
    else:
        want = ds.expand_tags(list(want), all_ids)                       # 派生点 → 它依赖的原始点
        tag_ids = [t for t in all_ids if any(fnmatch.fnmatch(t, w) for w in want)]   # 通配展开
    log(f"点位: {len(tag_ids)} 个")

    raw = collect_raw(base, tag_ids, frm, to, c, timeout, a.interval_ms)
    log(f"原始点数: {len(raw):,}")
    raw = apply_physical_range(raw, c.get("physical_range", {}))
    raw.to_parquet(DATA / ("raw_long.parquet" if a.out == "wide_200ms" else f"{a.out}_raw_long.parquet"), index=False)

    wide = to_grid(raw, c["grid_ms"], c["hold_tolerance_ms"], c["good_quality"], tz)
    if c.get("despike", {}).get("enabled", True):                       # 去尖峰（只删坏点，不平滑）
        from analysis.despike import despike
        wide, spikes = despike(wide, {**c.get("despike", {}), "grid_ms": c["grid_ms"]})
        log(f"去尖峰: 共 {sum(spikes.values())} 个点，涉及 {len(spikes)} 个点位" + (f"，最多的是 {max(spikes, key=spikes.get)}({max(spikes.values())})" if spikes else ""))
    if ds.items:
        wide = ds.apply_df(wide)                                          # 派生列（压差、过冷度、功率和……）和原始列并排存进宽表
        log(f"派生点位: {len(ds.items)} 个（{', '.join(d.id for d in ds.items[:6])}{' …' if len(ds.items) > 6 else ''}）")
    wide.to_parquet(DATA / f"{a.out}.parquet")

    names = {t["id"]: t["name"] for t in tags}; names.update(ds.names())
    wide.rename(columns=lambda k: f"{names.get(k, k)} [{k}]").to_csv(
        DATA / f"{a.out}.csv", encoding="utf-8-sig"  # BOM 让 Excel 直接打开不乱码
    )

    meta = {
        "from": str(pd.Timestamp(frm, unit="ms", tz=tz)),
        "to": str(pd.Timestamp(to, unit="ms", tz=tz)),
        "grid_ms": c["grid_ms"],
        "n_tags_requested": len(tag_ids),
        "n_tags_with_data": int(wide.shape[1]),
        "n_rows": int(wide.shape[0]),
        "raw_points": int(len(raw)),
        "missing_pct_overall": float(wide.isna().mean().mean() * 100),
    }
    (DATA / ("meta.json" if a.out == "wide_200ms" else f"{a.out}_meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"宽表: {wide.shape[0]:,} 行 × {wide.shape[1]} 列，整体缺失率 {meta['missing_pct_overall']:.2f}%")
    log(f"已保存到 {DATA}")


if __name__ == "__main__":
    main()
