"""
dispatch/resume.py —— 闭环停了再起，控制器接着上次的"记忆"往下跑（D2 ①，10/15）
=========================================
小白解释：
  控制器里有一个"观测器"，它一直在估：模型和真台差多少、负载变了多少、过冷度往哪走。以前每次重起闭环它都从零开始，
  要几分钟才重新摸清台子（10/12 重起后头 12 min T8 带内只有 22 %）。现在：
    停闭环时（不管怎么停的）→ 把观测器的状态存进 dispatch/ctrl_state.json；
    重起闭环时 → 从网关历史库把"停着的这段"（执行器、T9、被控量每秒一点）拉回来，让观测器从存盘那一刻接着把这段补看一遍，
               再接手。停着的时候有人动过阀门 / 泵（比如做台阶）也照样看得到。
  存盘的模型和这次不一样（换了 M2 / A7 / A4 等）、或停得太久（config analysis.resume.max_gap_s），存盘就不用，
  改成"拉最近 warmup_s 秒的历史预热"——和运行中切换（D2 ②）的后台预热同一个办法，只是不用等。
  历史库拉不到（网关历史断过，见 P6）→ 和以前一样从当前值起步，并打印原因。
  这是启动步骤（像秤开机归零），不进控制律；只读网关，不写任何点位。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "dispatch/ctrl_state.json"


def fingerprint(mpc, files: list) -> str:
    """模型指纹：控制器用的模型文件内容 + 执行器 / 被控量 + 状态维数。一样才能接着用存盘"""
    h = hashlib.sha1()
    for f in files:
        p = Path(f) if f else None
        h.update((p.read_bytes() if p and p.is_file() else str(f).encode()))
    h.update(json.dumps([list(mpc.in_tags), list(mpc.out_tags), list(mpc.aux_tags), int(len(mpc.xa))]).encode())
    return h.hexdigest()[:16]


def save(mpc, files: list, extra: dict | None = None, path: Path = STATE_FILE) -> None:
    """停闭环时调用：存观测器状态（增广状态 xa、上一拍执行器、参考轨迹）"""
    rr = lambda a: None if a is None else [float(x) for x in np.asarray(a, float)]   # noqa: E731
    path.write_text(json.dumps(dict(t=time.time(), fp=fingerprint(mpc, files), xa=rr(mpc.xa), u_prev=rr(mpc.u_prev),
                                    r_ref=rr(getattr(mpc, "r_ref", None)), r_target=rr(getattr(mpc, "r_target", None)),
                                    tau_ref=rr(getattr(mpc, "tau_ref", None)), **(extra or {})), ensure_ascii=False), encoding="utf-8")


def gateway_shift(base: str, tag: str) -> float:
    """网关时钟 − 电脑时钟（s）：读一拍实时值带回的时间戳现量（10/13 量过约 24 s，10/15 约 23 s）"""
    t_pc = time.time()
    d = requests.get(f"{base}/api/tags/values", params=dict(tag_ids=tag), timeout=3).json()["data"][0]
    ts = d.get("timestamp")
    t_gw = ts / 1000 if isinstance(ts, (int, float)) else pd.Timestamp(ts).timestamp()
    return t_gw - (t_pc + time.time()) / 2


def history(base: str, tags: list[str], t0: float, t1: float, shift: float, step_s: float, derived, all_tags: list[str]) -> pd.DataFrame:
    """[t0, t1]（电脑时钟，s）这段每 step_s 一行；派生点（ΔP、过冷度）按 config derived 算；缺的点往前填"""
    raw = derived.expand_tags(list(tags), all_tags)
    frm, to = int((t0 + shift) * 1000), int((t1 + shift) * 1000)
    j = requests.get(f"{base}/api/history/query", params=dict(tag_ids=",".join(raw), from_ts=frm, to_ts=to, interval_ms=int(step_s * 1000)), timeout=30)
    j.raise_for_status(); j = j.json()
    if not j.get("success"): raise RuntimeError(j.get("message") or "history 返回失败")
    cols = {}
    for d in j["data"]:
        pts = [p for p in (d.get("points") or []) if p.get("val") is not None and (p.get("qual") is None or int(p["qual"]) % 256 == 192)]
        if pts: cols[d["tag_id"]] = pd.Series([float(p["val"]) for p in pts], index=[p["ts"] for p in pts])
    if not cols: raise RuntimeError("这段一条历史都没有")
    df = pd.DataFrame(cols).sort_index()
    grid = np.arange(frm, to + 1, int(step_s * 1000))
    df = df.groupby(((df.index - frm) // int(step_s * 1000)) * int(step_s * 1000) + frm).mean().reindex(grid).ffill()
    df = pd.DataFrame([derived.apply_row({k: v for k, v in r.items() if np.isfinite(v)}) for r in df.to_dict("records")], index=grid)
    df.index = df.index / 1000 - shift                                                    # 换回电脑时钟
    return df


def warm_start(mpc, files: list, base: str, y_tags: list[str], u_tags: list[str], step_s: float, derived, all_tags: list[str],
               max_gap_s: float, warmup_s: float, ts_scale: float = 1.0, now: float | None = None, path: Path = STATE_FILE,
               extra_tags: tuple = (), pre_row=None) -> str:
    """11/09 晚：extra_tags = 另外要拉的历史点（V3 的 F4 / T10 / T9 算热量）；pre_row(行) = 每拍补看前先调用（V3 喂热量、温升上限）"""
    """make_controller 之后调用（mpc 已按当前值 reset 过）。返回一句给人看的说明；拉不到历史就保持 reset 的状态"""
    now = time.time() if now is None else now
    saved = None
    if path.exists():
        try: saved = json.loads(path.read_text(encoding="utf-8"))
        except Exception: saved = None  # noqa: BLE001
    fp = fingerprint(mpc, files)
    gap = (now - float(saved["t"])) * ts_scale if saved else np.inf                         # 假台倍速时按假台秒算
    use_saved = bool(saved) and saved.get("fp") == fp and gap <= max_gap_s
    why_not = ("" if use_saved else "没有存盘" if not saved else "存盘的模型和这次不一样" if saved.get("fp") != fp else f"停了 {gap / 60:.0f} min，超过 {max_gap_s / 60:.0f} min")
    t0 = float(saved["t"]) if use_saved else now - warmup_s / ts_scale
    try:
        shift = gateway_shift(base, (list(extra_tags) or list(y_tags))[0]) if ts_scale == 1 else 0.0   # 11/09 晚：对时钟要用网关真有的点（V3 第一个被控量 dp34 是派生的，网关没有 → 原来会报 list index out of range）
        df = history(base, list(dict.fromkeys(list(y_tags) + list(u_tags) + list(extra_tags))), t0, now, shift, step_s / ts_scale, derived, all_tags)
    except Exception as e:  # noqa: BLE001
        return f"从当前值起步（{why_not + '；' if why_not else ''}历史库没拉到：{e}）"
    need = [t for t in y_tags + u_tags if t in df]
    df = df[list(dict.fromkeys(need + [t for t in extra_tags if t in df]))].dropna(subset=need)
    if use_saved: df = df[df.index > t0 + 0.5 * step_s / ts_scale]                          # 存盘那一拍已经看过
    if len(df) < 2 or len(need) < len(set(y_tags + u_tags)):
        return f"从当前值起步（{why_not + '；' if why_not else ''}历史缺点位或太少：{len(df)} 行，缺 {sorted(set(y_tags + u_tags) - set(need))}）"
    rows = df.to_dict("records")
    if use_saved:
        mpc.xa = np.asarray(saved["xa"], float)
        if saved.get("r_ref") is not None: mpc.r_ref, mpc.r_target, mpc.tau_ref = (np.asarray(saved[k], float) for k in ("r_ref", "r_target", "tau_ref"))
    else:
        if pre_row: pre_row(rows[0])
        mpc.reset({t: rows[0][t] for t in u_tags}, {t: rows[0][t] for t in y_tags}); rows = rows[1:]
    for r in rows:                                                                           # 观测器把这段补看一遍（只看不算 QP，同运行中切换的预热）
        if pre_row: pre_row(r)
        mpc.sync_u({t: r[t] for t in u_tags}); mpc._correct({t: r[t] for t in y_tags})
    return (f"接着上次（停了 {gap:.0f} s，历史补看 {len(rows)} 拍）" if use_saved else f"历史预热 {len(rows)} 拍（{why_not}）") + f"，网关时钟差 {shift:+.0f} s"
