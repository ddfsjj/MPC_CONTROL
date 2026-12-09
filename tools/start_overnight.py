"""
tools/start_overnight.py —— Windows 本机独立过夜双进程一键启动器（闭环+一级安全壳 & 随机负载）
================================================================================================
特点：
  1. 以 Windows DETACHED / CREATE_NEW_PROCESS_GROUP 独立分离进程启动，完全脱离终端/IDE/网络依赖；
  2. 强制锁定有线网关 PLATFORM_GATEWAY=http://192.168.5.2:18080；
  3. 闭环使用 66 阶正交无损模型（sim/ctrl_v3_1117_r66.json）+ SSN + q_w=0.05，一级安全壳（safety.yaml）全程生效；
  4. 不启动热看门狗（按用户确认）；
  5. 记录双进程 PID 到 dispatch/overnight_pids.json，方便随时查看或安全停止（建 dispatch/STOP 即可停闭环，随机负载会自动跟着停）。
"""
from __future__ import annotations
raise SystemExit("旧外部网关自动化已停用；请使用独立平台设备页操作，避免绕过控制权限。")


import argparse
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = CODE_DIR / "dispatch" / "logs"
EXCITE_LOGS = CODE_DIR / "excite" / "logs"
STATE_FILE = CODE_DIR / "dispatch" / "state.json"
PID_FILE = CODE_DIR / "dispatch" / "overnight_pids.json"
GW_WIRED = "http://192.168.5.2:18080"


def main() -> int:
    ap = argparse.ArgumentParser(description="启动本机独立过夜长闭环 + 随机负载")
    ap.add_argument("--end-at", required=True, help="闭环自动退出本地时间，如 '2026-12-02 11:15:00'")
    ap.add_argument("--park-at", required=True, help="随机负载结束并停靠的本地时间，如 '2026-12-02 10:40:00'")
    ap.add_argument("--park-kw", type=float, default=12.0, help="结束时停靠功率 kW（默认 12.0）")
    ap.add_argument("--model", default="sim/ctrl_v3_1117_r66.json", help="闭环模型路径")
    ap.add_argument("--warmup-s", type=int, default=600, help="开局 36 kW 热身秒数（默认 600 s）")
    a = ap.parse_args()

    now = dt.datetime.now()
    end_dt = dt.datetime.strptime(a.end_at, "%Y-%m-%d %H:%M:%S")
    total_min = round((end_dt - now).total_seconds() / 60.0, 1)
    if total_min <= 10:
        raise SystemExit(f"结束时间太近或已过期：now={now}, end={end_dt}")

    # 清理可能残留的 STOP / STOP_LOAD 标志
    for f in (CODE_DIR / "dispatch" / "STOP", CODE_DIR / "excite" / "STOP_LOAD"):
        if f.exists():
            f.unlink()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EXCITE_LOGS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    env = os.environ.copy()
    env["PLATFORM_GATEWAY"] = GW_WIRED
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW

    # 1) 启动主闭环 + 一级安全壳（带 Windows 防休眠包装）
    loop_log = LOGS_DIR / f"overnight_loop_{stamp}.log"
    loop_cmd = [
        sys.executable, "-X", "utf8",
        str(CODE_DIR / "tools" / "run_v4_test.py"),
        "--mode", "arm",
        "--minutes", str(total_min),
        "--solver", "ssn",
        "--qw", "0.05",
        "--model", a.model,
        "--gateway", GW_WIRED,
        "--assist-confirm",
    ]
    with open(loop_log, "w", encoding="utf-8") as lfh:
        p_loop = subprocess.Popen(
            loop_cmd, cwd=str(CODE_DIR), env=env,
            stdin=subprocess.DEVNULL, stdout=lfh, stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    print(f"[1/2] 已启动本机独立闭环进程 PID={p_loop.pid}（时长 {total_min} min → {end_dt:%Y-%m-%d %H:%M}）", flush=True)
    print(f"      模型={a.model} | 求解器=ssn | q_w=0.05 | 有线网关={GW_WIRED}", flush=True)
    print(f"      日志={loop_log}", flush=True)

    # 等待闭环真正进入 running=True（最多 25 秒）
    ok_loop = False
    for _ in range(25):
        time.sleep(1.0)
        if p_loop.poll() is not None:
            print(f"❌ 闭环进程提前退出（code={p_loop.returncode}），请查看日志：{loop_log}", flush=True)
            return 1
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if st.get("running") is True and st.get("mode") == "arm":
                ok_loop = True
                break
        except Exception:
            pass
    if not ok_loop:
        print(f"⚠️ 25 秒内未检测到 state.json running=True，暂不启动随机负载，请查日志：{loop_log}", flush=True)
        return 2
    print("      ✅ 确认闭环已进入运行状态（state.json running=True）", flush=True)

    # 2) 启动本机独立随机负载进程
    rp_log = EXCITE_LOGS / f"overnight_rp_{stamp}.log"
    rp_cmd = [
        sys.executable, "-X", "utf8",
        str(CODE_DIR / "tools" / "run_overnight_rp.py"),
        "--park-at", a.park_at,
        "--park-kw", str(a.park_kw),
        "--warmup-s", str(a.warmup_s),
    ]
    with open(rp_log, "w", encoding="utf-8") as rfh:
        p_rp = subprocess.Popen(
            rp_cmd, cwd=str(CODE_DIR), env=env,
            stdin=subprocess.DEVNULL, stdout=rfh, stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    time.sleep(3.0)
    if p_rp.poll() is not None:
        print(f"❌ 随机负载进程提前退出（code={p_rp.returncode}），请查日志：{rp_log}", flush=True)
        return 3

    print(f"[2/2] 已启动本机独立随机负载进程 PID={p_rp.pid}（至 {a.park_at} 后停靠 {a.park_kw:g} kW）", flush=True)
    print(f"      日志={rp_log}", flush=True)

    info = {
        "started_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "end_at": a.end_at,
        "park_at": a.park_at,
        "park_kw": a.park_kw,
        "model": a.model,
        "gateway": GW_WIRED,
        "loop_pid": p_loop.pid,
        "rp_pid": p_rp.pid,
        "loop_log": str(loop_log),
        "rp_log": str(rp_log),
    }
    PID_FILE.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ 过夜双进程已独立驻留本机运行！PID 记录：{PID_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
