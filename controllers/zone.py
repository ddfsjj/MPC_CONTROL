"""
controllers/zone.py —— 区间控制的带宽从数据算，不用人填
=========================================
小白解释：
  "目标 ± 带宽 以内不追"的带宽，以前是人估的两个数（FS-1 0.05、干度 0.01），换台设备就得重猜。
  这里改成从系统已经知道的三样东西算出来，取最大：
    ① 传感器分辨率            读数最小刻度以内的差别本来就看不见（干度仪 0.01）
    ② 测量噪声的 2σ           带宽比噪声窄，控制器就在追噪声
    ③ 离散档执行器一档效应的一半   Pump1 只认整数 Hz，一档 = 档距 × 稳态增益；目标落在两档中间时误差最好也有半档
  换台子这三样都会自动变（来自 sim/plant_n4sid.json 的 sensors / dc_gain 和 config analysis.mpc_quant）。
  config：analysis.cv_zone: auto（全部自动）；或按 CV 写 auto / 数字 / 不写（点控制）。

用法：from controllers.zone import resolve_zone; zone, why = resolve_zone(cfg, plant_json_path)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))


def auto_zone(cfg: dict, plant_json: str | Path) -> tuple[dict[str, float], dict[str, str]]:
    """返回 ({cv: 半带宽}, {cv: 怎么算的})"""
    d = json.loads(Path(plant_json).read_text(encoding="utf-8"))
    from sim.plant import Plant
    pl = Plant.load(plant_json); K = pl.dc_gain()                                  # 工程单位稳态增益 (out × in)
    quant = {t: float(q) for t, q in ((cfg.get("analysis") or {}).get("mpc_quant") or {}).items() if q}
    zone, why = {}, {}
    for j, cv in enumerate(pl.out_tags):
        s = d["sensors"].get(cv, {})
        res = float(s.get("quant") or 0.0); noise = 2.0 * float(s.get("noise_std") or 0.0)
        half = 0.0; src = ""
        for t, q in quant.items():
            if t in pl.in_tags:
                eff = 0.5 * q * abs(float(K[j, pl.in_tags.index(t)]))
                if eff > half: half, src = eff, t
        z = max(res, noise, half)
        zone[cv] = float(z)
        why[cv] = f"max(分辨率 {res:g}, 2σ噪声 {noise:.3g}, 半档 {half:.3g}{'←' + pl.names.get(src, src) if src else ''}) = {z:.3g}"
    return zone, why


def resolve_zone(cfg: dict, plant_json: str | Path) -> tuple[dict[str, float], dict[str, str]]:
    """按 config analysis.cv_zone 的写法解析：auto / {cv: auto|数字} / 空。返回 ({cv: 半带宽}, 说明)"""
    spec = (cfg.get("analysis") or {}).get("cv_zone")
    if not spec: return {}, {}
    az, why = auto_zone(cfg, plant_json)
    if isinstance(spec, str):
        return (az, why) if spec.strip().lower() == "auto" else ({}, {})
    out, w = {}, {}
    for cv, v in spec.items():
        if v is None: continue
        if isinstance(v, str) and v.strip().lower() == "auto": out[cv] = az.get(cv, 0.0); w[cv] = why.get(cv, "")
        else: out[cv] = float(v); w[cv] = f"人填 {float(v):g}"
    return out, w


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    z, why = auto_zone(cfg, ROOT / "sim/plant_n4sid.json")
    for cv in z: print(f"{cv:22s} ±{z[cv]:.4f}   {why[cv]}")
