"""
gateway_url.py —— 网关地址解析：有线优先、无线回退、防误连
==============================================================
背景（11/16）：config 里 `gateway.base_url` 只有一个地址（11/10 起是有线直连
192.168.5.2）。网线不在时所有脚本一启动就连不上，只能手设 RIG_GW / PLATFORM_GATEWAY，
而且经常跑到一半才发现没数据。

这里把地址改成「一组候选 + 启动时探活挑第一个通的」：

  1. 环境变量 PLATFORM_GATEWAY / RIG_GW 指定 → 直接用它，**不探活**
     （离线假台 sim/sim_gateway_v3.py、界面测试走这条，行为与以前完全一致）
  2. 否则按 config `gateway.base_url` + `gateway.fallback_urls` 顺序，逐个
     GET /api/tags 探活，超时 `gateway.probe_timeout_s`（默认 1.5 s），并且必须
     含 `gateway.probe_must_tags` 里的特征点位 —— 防止误连到别的台子（北京干度台 .253）
  3. 全都不通 → 返回主地址（保持旧行为，脚本该报的错照报），打一行警告

**只在启动时解析，不做运行中自动热切。** 闭环跑着掉线必须报警、不能悄悄换到另一个
地址，否则写指令可能发到别的网关上去。运行中重连由上层决定（重起 / switch.json）。

用法：
    import gateway_url
    BASE = gateway_url.resolve(cfg)          # 有 env 用 env，没有就探活
    url, note = gateway_url.info(cfg)         # 给日志表头用：("http://…", "候选2/2, 92ms")
"""
from __future__ import annotations

import os
import time

__all__ = ["candidates", "resolve", "info", "reset_cache"]

_CACHE: dict = {}          # (候选元组, 特征点位元组) -> url；进程内只探一次


def _clean(u) -> str:
    return (u or "").strip().rstrip("/")


def candidates(cfg: dict) -> list[str]:
    """按优先级排好的候选地址（去重、去空）"""
    gw = (cfg or {}).get("gateway") or {}
    out: list[str] = []
    for u in [_clean(gw.get("base_url"))] + [_clean(x) for x in (gw.get("fallback_urls") or [])]:
        if u and u not in out:
            out.append(u)
    return out


def _probe(url: str, timeout: float, must: list[str]) -> dict:
    """GET /api/tags 探活；顺带校验是不是这台（特征点位存在）"""
    import requests

    t0 = time.perf_counter()
    try:
        j = requests.get(f"{url}/api/tags", timeout=timeout).json()
        rows = j.get("data") if isinstance(j, dict) else j
        ids = {t.get("id") for t in (rows or []) if isinstance(t, dict)}
        missing = [m for m in must if m not in ids]
        ms = (time.perf_counter() - t0) * 1000
        if missing:
            return dict(ok=False, url=url, ms=ms, why=f"缺特征点位 {','.join(missing[:3])}")
        return dict(ok=True, url=url, ms=ms, why=f"{len(ids)} 点位")
    except Exception as e:                                   # noqa: BLE001
        return dict(ok=False, url=url, ms=(time.perf_counter() - t0) * 1000, why=type(e).__name__)


def resolve(cfg: dict, verbose: bool = True) -> str:
    """返回可用的网关基地址（不带尾斜杠）"""
    env = _clean(os.environ.get("PLATFORM_GATEWAY") or os.environ.get("RIG_GW"))
    if env:
        return env

    cands = candidates(cfg)
    if not cands:
        raise ValueError("config.yaml 的 gateway.base_url 是空的，也没有 fallback_urls")

    gw = (cfg or {}).get("gateway") or {}
    must = list(gw.get("probe_must_tags") or [])
    key = (tuple(cands), tuple(must))
    if key in _CACHE:
        return _CACHE[key]

    timeout = float(gw.get("probe_timeout_s") or 1.5)
    tried = []
    for i, url in enumerate(cands):
        r = _probe(url, timeout, must)
        tried.append(r)
        if r["ok"]:
            if verbose:
                tag = "主地址" if i == 0 else f"第 {i + 1} 候选"
                print(f"[网关] {url}  ← {tag}，探测 {r['ms']:.0f} ms，{r['why']}", flush=True)
            _CACHE[key] = url
            return url

    if verbose:
        detail = "；".join(f"{t['url']} → {t['why']}" for t in tried)
        print(f"[网关] 候选全不通，退回主地址 {cands[0]}（{detail}）", flush=True)
    _CACHE[key] = cands[0]
    return cands[0]


def info(cfg: dict, verbose: bool = False) -> tuple[str, str]:
    """(地址, 一句说明)，写进日志表头用；不额外探活（命中缓存或复用 resolve 结果）"""
    env = _clean(os.environ.get("PLATFORM_GATEWAY") or os.environ.get("RIG_GW"))
    if env:
        return env, "env 指定"
    cands = candidates(cfg)
    url = resolve(cfg, verbose=verbose)
    idx = cands.index(url) if url in cands else -1
    note = "主地址" if idx == 0 else (f"回退候选 {idx + 1}/{len(cands)}" if idx > 0 else "主地址")
    return url, note


def reset_cache() -> None:
    _CACHE.clear()
