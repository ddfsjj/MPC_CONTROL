"""
safety/envelope.py —— 安全壳（夹在所有写入路径之前）
=========================================
控制器 / 激励序列想下发什么，先过这里：

    env = SafetyEnvelope("safety/safety.yaml")
    u_safe, events = env.check(u_desired, y_measured, dt=0.2)

  ① 静态限幅     每个可写点位裁到 [min, max]
  ② 速率限幅     |Δu| / dt ≤ max_rate
  ③ 联锁         "当 A 成立时，B 必须成立 / 不得成立"
  ④ 越限监视     只读测点超出 [min, max] → warn / hold / fallback / estop
  ⑤ 看门狗       heartbeat() 多久没被调用 → 回退

返回的 u_safe 是【可以下发】的指令；events 是审计记录（谁被裁了、触发了哪条规则）。
dry_run=True 时 u_safe 照算，但 events 里会标 DRY_RUN，调用方不应真下发。

本文件**不包含任何网络写入代码**。真正的下发要在别处、且要你明确确认后才会写。

自测：  python safety/envelope.py
"""
from __future__ import annotations

import operator
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq, "!=": operator.ne, ">": operator.gt, "<": operator.lt}
_EXPR = re.compile(r"^\s*([A-Za-z_][\w.-]*)\s*(>=|<=|==|!=|>|<)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
LEVEL = {"warn": 0, "hold": 1, "fallback": 2, "estop": 3}


@dataclass
class Event:
    t: float
    kind: str          # clip | rate | interlock | monitor | watchdog | dry_run
    tag: str
    msg: str
    action: str = ""   # warn | hold | fallback | estop

    def __str__(self):
        return f"[{time.strftime('%H:%M:%S', time.localtime(self.t))}] {self.kind:9s} {self.tag:28s} {self.msg}" + (f"  → {self.action}" if self.action else "")


def _parse(expr: str):
    m = _EXPR.match(expr or "")
    if not m:
        raise ValueError(f"联锁表达式格式不对：'{expr}'，应为 '点位id 比较符 数值'")
    return m.group(1), _OPS[m.group(2)], float(m.group(3))


def _expand(d: dict) -> dict:
    """键里带 * ? [] 的按 data/tags.json 展开成多个点位（同一个值）：power_s7_g[1-3]_c[1-8]_manual_voltage: 0 → 24 个点"""
    pat = [k for k in d if any(c in k for c in "*?[")]
    if not pat: return dict(d)
    import fnmatch, json
    p = Path(__file__).resolve().parents[1] / "data/tags.json"
    tags = []
    if p.exists():
        t = json.loads(p.read_text(encoding="utf-8")); tags = [x["id"] for x in (t["data"] if isinstance(t, dict) else t)]
    out = {}
    for k, v in d.items():
        if k in pat:
            hits = fnmatch.filter(tags, k)
            out.update({h: (dict(v) if isinstance(v, dict) else v) for h in hits})
        else: out[k] = v
    return out


class SafetyEnvelope:
    def __init__(self, path: str | Path = None, config: dict = None):
        cfg = config or yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        s = cfg["safety"]
        self.watchdog_s = float(s.get("watchdog_timeout_s", 2.0))
        self.default_action = s.get("on_violation", "hold")
        self.dry_run = bool(s.get("dry_run", True))
        self.estop_pumps = list(s.get("estop_pumps", []))
        self.estop_first = {k: float(v) for k, v in _expand(s.get("estop_first") or {}).items()}   # 急停时先写这些。9/21 实测 PLC onekey_shutdown=1 不触发关机时序 → 改成直接把电源柜 24 路电压/电流写 0（键可用通配符）
        self.fallback_action = dict(s.get("fallback_action") or {})             # 11/25：回退 = 切热 + 停泵（泵值见 safety.yaml，任何功率都执行）
        self.writable = {k: v for k, v in _expand(s.get("writable") or {}).items()}
        self.monitored = {k: v for k, v in (s.get("monitored") or {}).items()}
        self._viol: dict[str, float] = {}                                       # 11/11：各监视点开始越线的时刻（persist_s 用）
        self._blind: set[str] = set()                                           # 11/25：上一拍缺数的保护点（只在进入/恢复时各记一次 warn）
        self.interlocks = []
        for il in s.get("interlocks") or []:
            kind = "require" if "require" in il else "forbid"
            self.interlocks.append(dict(name=il.get("name", ""), when=_parse(il["when"]), kind=kind, cond=_parse(il[kind]),
                                       action=il.get("action", self.default_action)))   # 11/08 你同意：联锁可带自己的动作（托盘流量 = 急停），没写 = 默认动作
        self.last_u: dict[str, float] = {}
        self.last_beat = time.time()
        self.log: list[Event] = []
        self.latched: str = ""     # 一旦 estop/fallback 触发就锁存，直到 reset()
        self.warnings = self._validate()
        for w in self.warnings:
            print("  [配置警告]", w)

    def _validate(self) -> list[str]:
        """配置合法性检查：负速率、min>max、回退值出界、监视为空。只警告不报错。"""
        w = []
        for tag, lim in self.writable.items():
            lo, hi, r, fb = lim.get("min"), lim.get("max"), lim.get("max_rate"), lim.get("fallback")
            if lo is not None and hi is not None and lo > hi:
                w.append(f"{tag}: min({lo}) > max({hi})")
            if r is not None and r <= 0:
                w.append(f"{tag}: max_rate={r} 无效（须为正数），已按不限速率处理")
                lim["max_rate"] = None
            if fb is not None and lo is not None and hi is not None and not (lo <= fb <= hi):
                w.append(f"{tag}: fallback={fb} 不在 [{lo}, {hi}] 内，回退时会先被裁剪")
        if not self.monitored:
            w.append("monitored 为空：没有任何传感器越限保护，压力冲高 / 液位抽空都不会触发回退或急停")
        for p in list(self.estop_pumps) + list(self.estop_first):
            if p not in self.writable:
                w.append(f"estop_pumps 里的 {p} 不在可写白名单，急停时无法写它")
        ll = getattr(self, "fallback_action", {}) or {}
        if ll:
            p = ll.get("pump_tag", "cdu_s7_pump2_write_0")
            if p not in self.writable:
                w.append(f"fallback_action.pump_tag={p} 不在可写白名单，回退时无法停泵")
        return w

    # ---------- 对外接口 ----------
    def heartbeat(self):
        self.last_beat = time.time()

    def reset(self):
        self.latched = ""
        self.log.append(Event(time.time(), "reset", "-", "锁存已清除"))

    def check(self, u: dict[str, float], y: dict[str, float], dt: float, now: float | None = None):
        """
        u   控制器想下发的 {tag: value}
        y   当前测量 {tag: value}（要包含 monitored 和 interlocks 里用到的点）
        dt  距上一次下发的秒数
        返回 (u_safe, events)
        """
        now = now or time.time()
        ev: list[Event] = []
        out: dict[str, float] = {}
        worst = "warn"

        def esc(a):
            nonlocal worst
            if LEVEL.get(a, 0) > LEVEL[worst]:
                worst = a

        # ⑤ 看门狗
        if now - self.last_beat > self.watchdog_s:
            ev.append(Event(now, "watchdog", "-", f"{now - self.last_beat:.1f}s 无心跳（阈值 {self.watchdog_s}s）", "fallback"))
            esc("fallback")

        # ④ 越限监视
        allv = {**y, **u}

        # ⑥ 缺数盲区（11/25）：有阈值的监视点 / 联锁点这一拍没读到 → 这一条判据被直接跳过（fail-open），
        #    以前是完全静默的"保护消失"。这里只记一条 warn（进入缺数记一次、恢复记一次），不动作：
        #    停台交给看门狗那一层（它是 fail-closed，缺数 2 拍就切）。两层方向不同是有意的，见 MEMORY 第〇节。
        prot = [t for t, l in self.monitored.items() if (l.get("min") is not None or l.get("max") is not None)]
        prot += [t for il in self.interlocks for t in (il["when"][0], il["cond"][0])]
        blind = {t for t in prot if t and t not in allv}
        if blind - self._blind:
            ev.append(Event(now, "monitor", ",".join(sorted(blind - self._blind)),
                            "这些保护点读不到，对应判据本拍跳过（fail-open）", "warn"))
        if self._blind - blind:
            ev.append(Event(now, "monitor", ",".join(sorted(self._blind - blind)), "保护点已恢复", "warn"))
        self._blind = blind

        for tag, lim in self.monitored.items():
            if tag not in y:
                continue
            v = y[tag]
            lo, hi = lim.get("min"), lim.get("max")
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                a = lim.get("action", self.default_action)
                ps = float(lim.get("persist_s") or 0.0)                       # 11/11 用户同意：允许短时越线（如过冷度 < 2 K 几秒），连续超过 persist_s 秒才动作；没写 = 原来一越线就动作
                t1 = self._viol.setdefault(tag, now)
                if ps > 0 and now - t1 < ps:
                    ev.append(Event(now, "monitor", tag, f"测量值 {v:g} 超出 [{lo}, {hi}]（已 {now - t1:.0f} s，连续 {ps:g} s 才{a}）", "warn"))
                    continue
                ev.append(Event(now, "monitor", tag, f"测量值 {v:g} 超出 [{lo}, {hi}]" + (f"（连续 {now - t1:.0f} s）" if ps > 0 else ""), a))
                esc(a)
            else:
                self._viol.pop(tag, None)

        # ③ 联锁
        for il in self.interlocks:
            wt, wop, wv = il["when"]
            ct, cop, cv = il["cond"]
            if wt in allv and wop(allv[wt], wv):
                cond_ok = (ct in allv) and cop(allv[ct], cv)
                bad = (not cond_ok) if il["kind"] == "require" else cond_ok
                if bad:
                    ev.append(Event(now, "interlock", ct, f"联锁「{il['name']}」触发", il["action"]))
                    esc(il["action"])

        # ①② 逐点位限幅 + 速率限幅
        for tag, want in u.items():
            lim = self.writable.get(tag)
            if lim is None:
                ev.append(Event(now, "reject", tag, "不在可写白名单里，拒绝下发", "warn"))
                continue
            v = float(want)
            lo, hi = lim.get("min"), lim.get("max")
            EPS = 1e-9                                   # 浮点噪声（-7e-15 这种）不算越界，静默归到边界
            if lo is not None and v < lo:
                if lo - v > EPS: ev.append(Event(now, "clip", tag, f"{v:g} → {lo:g}（低于下限）"))
                v = lo
            if hi is not None and v > hi:
                if v - hi > EPS: ev.append(Event(now, "clip", tag, f"{v:g} → {hi:g}（高于上限）"))
                v = hi
            rate = lim.get("max_rate")
            if rate is not None and tag in self.last_u and dt > 0:
                step = rate * dt
                prev = self.last_u[tag]
                if abs(v - prev) > step:
                    v2 = prev + step * (1 if v > prev else -1)
                    ev.append(Event(now, "rate", tag, f"{prev:g}→{v:g} 超速率 {rate}/s，本拍只到 {v2:g}")); v = v2
            out[tag] = v

        # 升级动作
        if self.latched:
            worst = self.latched if LEVEL[self.latched] > LEVEL[worst] else worst
        if worst == "hold":
            out = {t: self.last_u.get(t, v) for t, v in out.items()}
            ev.append(Event(now, "action", "-", "保持：所有指令冻结在上一拍", "hold"))
        elif worst in ("fallback", "estop"):
            out = {t: (self.writable[t]["fallback"] if self.writable[t].get("fallback") is not None else self.last_u.get(t, v)) for t, v in out.items()}   # fallback 不写 / null = 保持当前值（10/12：ETV1 回退不再全开）
            out = {t: min(max(v, (self.writable[t].get("fallback_range") or [-1e9, 1e9])[0]), (self.writable[t].get("fallback_range") or [-1e9, 1e9])[1]) for t, v in out.items()}   # 11/10 用户同意：回退值再夹进 fallback_range（ETV1 保持当前但夹在 30–60 %，昨天停在 100 %）；只管回退，平时控制不受影响
            if worst == "estop":
                for p in self.estop_pumps:
                    if p in self.writable:
                        out[p] = 0
                for t, v in self.estop_first.items():                    # 急停先写的点（PLC 关机序列等）
                    if t in self.writable: out[t] = v
            self.latched = worst
            ev.append(Event(now, "action", "-", f"{'急停' if worst == 'estop' else '回退'}：全部执行器下发回退值" + ((("并停泵" if self.estop_pumps else "") + (f"并写 {self.estop_first}" if self.estop_first else "")) if worst == "estop" else ""), worst))

        if self.dry_run:
            ev.append(Event(now, "dry_run", "-", "演练模式：以上结果未下发"))
        else:
            self.last_u.update(out)
        self.log.extend(ev)
        return out, ev


# ------------------------------------------------------------
# 自测
# ------------------------------------------------------------
if __name__ == "__main__":
    env = SafetyEnvelope(Path(__file__).with_name("safety.yaml"))
    env.dry_run = False   # 自测时假装真下发，才能测速率限幅
    print(f"载入：可写 {len(env.writable)}，监视 {len(env.monitored)}，联锁 {len(env.interlocks)}，看门狗 {env.watchdog_s}s\n")

    y_ok = {"econtrol_ps_1": 150, "econtrol_ps_2": 200, "econtrol_ps_5": 150, "econtrol_ls_1": 95,
            "tag_1786418808550": 1, "tag_1788778718096": 0}

    def run(title, u, y, dt=0.2, beat=True):
        if beat:
            env.heartbeat()
        out, ev = env.check(u, y, dt)
        print(f"── {title}")
        print(f"   想发: {u}")
        print(f"   实发: {out}")
        for e in ev:
            print("   " + str(e))
        print()

    run("① 正常指令，全部放行", {"econtrol_pump_1": 20, "econtrol_eev_1": 50}, y_ok)
    run("② 越界裁剪：Pump1 要 90（上限 71.5），EEV-1 要 -5", {"econtrol_pump_1": 90, "econtrol_eev_1": -5}, y_ok)
    run("③ 速率限幅：Pump1 从 71.5 一拍跳到 0（限 5 Hz/s，0.2 s 只能走 1）", {"econtrol_pump_1": 0, "econtrol_eev_1": 50}, y_ok)
    run("④ 不在白名单的点位", {"econtrol_ts_3": 25}, y_ok)
    run("⑤ 联锁：泵在跑但 EEV-1 想关到 5（要求 ≥10）→ 默认动作 hold", {"econtrol_pump_1": 20, "econtrol_eev_1": 5}, y_ok)
    run("⑥ 监视：PS1 掉到 30（下限 53）→ fallback", {"econtrol_pump_1": 20, "econtrol_eev_1": 50}, {**y_ok, "econtrol_ps_1": 30})
    run("⑦ 锁存后即使一切正常也保持回退，直到 reset()", {"econtrol_pump_1": 20, "econtrol_eev_1": 50}, y_ok)
    env.reset()
    run("⑧ reset 后恢复", {"econtrol_pump_1": 20, "econtrol_eev_1": 50}, y_ok)
    run("⑨ 监视：PS2 冲到 700（上限 581）→ estop，停泵", {"econtrol_pump_1": 20}, {**y_ok, "econtrol_ps_2": 700})
    env.reset()
    env.last_beat -= 5
    run("⑩ 看门狗：5 s 没心跳 → fallback", {"econtrol_pump_1": 20, "econtrol_eev_1": 50}, y_ok, beat=False)
    print(f"审计日志共 {len(env.log)} 条")
