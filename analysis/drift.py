"""
analysis/drift.py —— 模型漂移监测：假台和真台"对不对得上"的体检指标
=========================================
小白解释：
  模型拿真实的执行器位置算一步预测，和真实测量一比，差值叫"新息"（innovation）。
  模型准 → 新息是白噪声，标准差 ≈ 验收时的水平（基线）；
  真台变了（泵老化、阀卡、传感器漂移）→ 新息变大、变得有规律。
  所以只盯一个数：最近 5 分钟新息 σ ÷ 基线 σ。 <1.5 🟢  1.5~2 🟡  ≥2 🔴 → 该重辨识了。
  另外还看"偏置"（观测器估出来的输出扰动）：稳步单向走 = 慢漂移（增益或零点变了）。

  观测器就是 MPC 那个：稳态 Kalman + 输出扰动积分。基线在 sim/build.py 建模时从验收段算好写进 plant_n4sid.json。

用法：
  python analysis/drift.py --replay --minutes 30 [--start "2026-09-10 10:30"]   # 回放数据体检
  python analysis/drift.py --replay --calibrate                                  # 重算基线（改了模型后 build.py 会自动做）
  影子模式（shadow/shadow.py）里自动跑，报告最后一节就是它。
输出 reports/drift_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import solve_discrete_are

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from sim.plant import Plant                             # noqa: E402

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
DRC = CFG["sim"].get("drift", {})
PLANT_JSON = ROOT / "sim/plant_n4sid.json"


class DriftMonitor:
    def __init__(self, plant: Plant, baseline: dict | None = None, window_s: float | None = None,
                 warn: float | None = None, alarm: float | None = None, q=1e-3, r=1e-2, qd=1e-2):
        self.p = plant; n, l = plant.A.shape[0], len(plant.out_tags)
        self.n, self.l = n, l
        Aa = np.block([[plant.A, np.zeros((n, l))], [np.zeros((l, n)), np.eye(l)]])
        Ca = np.hstack([plant.C, np.eye(l)])
        P = solve_discrete_are(Aa.T, Ca.T, np.diag([q] * n + [qd] * l), np.eye(l) * r)
        self.L = P @ Ca.T @ np.linalg.inv(Ca @ P @ Ca.T + np.eye(l) * r)
        self.Aa, self.Ca = Aa, Ca
        self.Ba = np.vstack([plant.B, np.zeros((l, plant.B.shape[1]))])
        self.window = int((window_s or DRC.get("window_s", 300)) / plant.Ts)
        self.warn = warn or DRC.get("warn_ratio", 1.5); self.alarm = alarm or DRC.get("alarm_ratio", 2.0)
        self.bias_warn = DRC.get("bias_warn_sigma", 1.0)      # 偏置首尾变化 ≥1σ 🟡，≥2σ 🔴
        self.baseline = baseline or {}
        self.reset()

    def reset(self, u_now: dict | None = None, y_now: dict | None = None):
        self.xa = np.zeros(self.n + self.l)
        self.u_prev = np.zeros(self.p.B.shape[1]) if u_now is None else self._un(u_now)
        if y_now is not None:
            self.xa[self.n:] = self._yn(y_now) - (self.p.C @ self.xa[:self.n] + self.p.D @ self.u_prev)
        self.buf = deque(maxlen=self.window)
        self.hist = []                       # (新息, 偏置) 每拍，都按 σ 归一化
        self.k = 0

    def _un(self, u): return self.p.to_model(np.array([u[t] for t in self.p.in_tags]))    # 有拉直曲线的执行器先换新刻度
    def _yn(self, y): return (np.array([y[t] for t in self.p.out_tags]) - self.p.y0) / self.p.ys

    def step(self, u_actual: dict, y_meas: dict) -> dict:
        """喂一拍：实际执行器位置 + 实际测量 → 返回本拍新息 / 偏置（都是按 σ 归一化的）"""
        yn = self._yn(y_meas)
        self.xa = self.Aa @ self.xa + self.Ba @ self.u_prev
        innov = yn - self.Ca @ self.xa - self.p.D @ self.u_prev
        self.xa = self.xa + self.L @ innov
        self.u_prev = self._un(u_actual)
        self.k += 1
        if self.k > 5:                         # 头几拍观测器还没收敛，不计
            self.buf.append(innov); self.hist.append((innov.copy(), self.xa[self.n:].copy()))
        return dict(innov=innov, bias=self.xa[self.n:])

    # ---------- 统计 ----------
    def window_std(self) -> np.ndarray:
        return np.std(np.array(self.buf), 0) if len(self.buf) > 10 else np.full(self.l, np.nan)

    def calibrate(self) -> dict:
        """把当前累计的新息 σ 当基线（在验收段上调用）"""
        inn = np.array([h[0] for h in self.hist]); bias = np.array([h[1] for h in self.hist])
        self.baseline = {t: dict(innov_std=float(inn[:, k].std()), bias_std=float(bias[:, k].std())) for k, t in enumerate(self.p.out_tags)}
        return self.baseline

    def summary(self) -> list[dict]:
        """每个输出：基线 σ、本段 σ（整段 / 最近窗口的最大值）、比值、灯、偏置走势"""
        inn = np.array([h[0] for h in self.hist]); bias = np.array([h[1] for h in self.hist])
        out = []
        for k, t in enumerate(self.p.out_tags):
            b = self.baseline.get(t, {}).get("innov_std", np.nan)
            if len(inn) < 10:
                out.append(dict(tag=t, baseline=b, sigma=np.nan, sigma_win_max=np.nan, ratio=np.nan, light="⚪", bias_drift=np.nan)); continue
            s_all = float(inn[:, k].std())
            w = min(self.window, len(inn))
            roll = pd.Series(inn[:, k]).rolling(w).std().dropna()
            s_win = float(roll.max()) if len(roll) else s_all
            ratio = s_all / b if b and np.isfinite(b) and b > 0 else np.nan
            m = max(1, len(bias) // 10)                       # 偏置走势：首尾 10% 均值之差（σ 单位）
            drift = float(bias[-m:, k].mean() - bias[:m, k].mean())
            lv = 0 if not np.isfinite(ratio) else (2 if ratio >= self.alarm else 1 if ratio >= self.warn else 0)
            lv = max(lv, 2 if abs(drift) >= 2 * self.bias_warn else 1 if abs(drift) >= self.bias_warn else 0)
            light = "⚪" if not np.isfinite(ratio) and lv == 0 else ("🟢", "🟡", "🔴")[lv]
            out.append(dict(tag=t, baseline=b, sigma=s_all, sigma_win_max=s_win, ratio=ratio, light=light, bias_drift=drift, level=lv))
        return out

    def report_md(self) -> list[str]:
        rows = self.summary(); nm = self.p.names
        L = ["## 模型漂移体检（新息 σ ÷ 验收基线）\n",
             "| 被控量 | 基线 σ | 本段 σ | 最近窗口最大 σ | 比值 | 灯 | 偏置走势(σ) |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {nm.get(r['tag'], r['tag'])} | {r['baseline']:.3f} | {r['sigma']:.3f} | {r['sigma_win_max']:.3f} | {r['ratio']:.2f} | {r['light']} | {r['bias_drift']:+.2f} |")
        worst = max((r["ratio"] for r in rows if np.isfinite(r["ratio"])), default=np.nan)
        wdrift = max((abs(r["bias_drift"]) for r in rows if np.isfinite(r["bias_drift"])), default=0.0)
        lv = max((r.get("level", 0) for r in rows), default=0)
        if not np.isfinite(worst) and lv == 0:
            verdict = "⚪ 没有基线（先 `python sim/build.py` 重建模型，会自动算基线）"
        elif lv == 2:
            verdict = f"🔴 模型和真台对不上（新息最差 {worst:.1f}×，偏置最大走了 {wdrift:.1f}σ）→ 建议重辨识：跑一段 APRBS，`python sim/build.py`"
        elif lv == 1:
            verdict = f"🟡 有变化迹象（新息最差 {worst:.1f}×，偏置最大走了 {wdrift:.1f}σ）→ 继续观察；偏置单向走说明增益 / 零点在漂"
        else:
            verdict = f"🟢 模型仍然可信（新息最差 {worst:.1f}×，偏置最大走了 {wdrift:.1f}σ）"
        L += ["", f"**结论：{verdict}**", "",
              "- 比值 = 本段新息标准差 ÷ 模型验收时的新息标准差。1 左右 = 和验收时一样准；越大越不像。",
              "- 偏置走势 = 观测器估出的输出扰动首尾变化（σ 单位）。持续单向走 = 慢漂移（老化 / 结垢 / 传感器零点），观测器能兜住一阵，但要安排重辨识。",
              "- 单位都是「标准差」：σ 是该被控量在建模数据里的波动幅度，所以三个量可以横向比。"]
        return L


def load_monitor(plant: Plant | None = None) -> DriftMonitor:
    plant = plant or Plant.load(PLANT_JSON)
    d = json.loads(PLANT_JSON.read_text(encoding="utf-8"))
    return DriftMonitor(plant, baseline=d.get("drift_baseline"))


def save_baseline(baseline: dict, path: Path = PLANT_JSON):
    d = json.loads(path.read_text(encoding="utf-8")); d["drift_baseline"] = baseline
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def replay_frames(plant: Plant, start: str | None, minutes: float):
    wide = pd.read_parquet(ROOT / "data/wide_200ms.parquet")
    tags = plant.in_tags + plant.out_tags
    df = wide[[t for t in tags if t in wide]].resample(f"{int(plant.Ts*1000)}ms").mean().ffill(limit=5).dropna()
    if start: df = df.loc[start:]
    return df.iloc[:int(minutes * 60 / plant.Ts)]


def run_on_frame(mon: DriftMonitor, df: pd.DataFrame):
    p = mon.p; r0 = df.iloc[0]
    mon.reset({t: r0[t] for t in p.in_tags}, {t: r0[t] for t in p.out_tags})
    for _, row in df.iterrows():
        mon.step({t: row[t] for t in p.in_tags}, {t: row[t] for t in p.out_tags})
    return mon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true", required=True)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--start", default=None)
    ap.add_argument("--calibrate", action="store_true", help="把这段的新息 σ 写成基线")
    a = ap.parse_args()
    plant = Plant.load(PLANT_JSON)
    mon = load_monitor(plant)
    df = replay_frames(plant, a.start, a.minutes)
    if len(df) < 20: raise SystemExit("数据太少")
    run_on_frame(mon, df)
    if a.calibrate:
        b = mon.calibrate(); save_baseline(b)
        print("基线已写入 plant_n4sid.json：", {plant.names.get(t, t): round(v["innov_std"], 4) for t, v in b.items()})
    L = [f"# 模型漂移报告（回放 {df.index[0]:%m-%d %H:%M} → {df.index[-1]:%H:%M}，{len(df)} 拍）\n"] + mon.report_md()
    (ROOT / "reports/drift_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
