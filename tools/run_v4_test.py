"""
tools/run_v4_test.py —— Windows 端 V4 实机测试 + 自动出对比结果一键启动器
======================================================================
功能：
  1. 自动注入与 tools/arm.sh 完全一致的 V4 固化参数（PLATFORM_V3_OVER），
     支持 --solver ssn（新版极速求解器，默认）或 --solver osqp（原版求解器，对照）。
  2. 调用 dispatch/loop.py 执行干跑（--mode dry，只读不下发）或闭环（--mode arm，真实写台）。
  3. 完整保留 dispatch/logs/ 下的原始 CSV 日志文件。
  4. 测试结束后自动调用 tools/compare_rig_logs.py，直接打印统计结果（单份体检，或与
     --baseline 指定的旧版 CSV 做 A/B 对比），并把对比报告保存为 .md 文件。

用法示例（在 V4_优化版/code/ 目录下运行）：
  # 1) 零风险干跑 3 分钟（只读网关，不动机台）并自动输出体检报告：
  python -X utf8 tools/run_v4_test.py --mode dry --minutes 3 --solver ssn

  # 2) 上台闭环 10 分钟（新版 SSN）并与旧版日志自动对比：
  python -X utf8 tools/run_v4_test.py --mode arm --minutes 10 --solver ssn --baseline dispatch/logs/旧版.csv

  # 3) 上台闭环 10 分钟（原版 OSQP 对照组）：
  python -X utf8 tools/run_v4_test.py --mode arm --minutes 10 --solver osqp
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = CODE_DIR / "dispatch" / "logs"

# 与 tools/arm.sh 第 39 行完全一致的 V4 固化参数
ARM_SH_OVER = {
    "ts6_margin": 0.0,
    "y_lim": {"derived_subcool_pump": [-1e9, 1e9]},
    "q_lead": {"tau": 60, "mix": 1.0},
    "R": {
        "cdu_s7_pump2_write_0": 1.0,
        "cdu_s7_eev_2": 1.0,
        "tag_1785493045407": 10.0,
    },
}


def find_new_csv(before: set[Path], mode: str) -> Path | None:
    prefix = f"{mode}_mpcv3_"
    cands = [
        p for p in LOGS_DIR.glob(f"{prefix}*.csv")
        if p not in before
    ]
    if not cands:
        # 兜底：找最新修改的同名模式 CSV
        cands = sorted(LOGS_DIR.glob(f"{prefix}*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        return cands[0] if cands else None
    return max(cands, key=lambda p: p.stat().st_mtime)


def main() -> int:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Windows 端 V4 测试 + 自动对比启动器")
    ap.add_argument("--mode", choices=["dry", "arm"], default="dry",
                    help="运行模式：dry=只读干跑（默认，不下发写台）；arm=闭环写台")
    ap.add_argument("--minutes", type=float, default=3.0, help="运行时长（分钟，默认 3）")
    ap.add_argument("--solver", choices=["ssn", "osqp"], default="ssn",
                    help="求解器：ssn=新版30变量半光滑牛顿（默认），osqp=原版")
    ap.add_argument("--time-limit", type=float, default=None,
                    help="单拍求解限时（秒），不传则用默认 0.6")
    ap.add_argument("--qw", type=float, default=None,
                    help="可选：覆盖负载观测器过程噪声 q_w（默认用 mpc_v3 的 0.05；传 0.5 可一键回退）")
    ap.add_argument("--model", type=str, default=None, help="可选：覆盖模型 JSON 路径")
    ap.add_argument("--gateway", type=str, default=None, help="可选：覆盖网关 URL")
    ap.add_argument("--baseline", type=str, default=None,
                    help="可选：旧版对比基准 CSV 路径；提供后测试完自动做 A/B 对比")
    ap.add_argument("--skip-head", type=int, default=0,
                    help="对比时去掉开头前 N 秒起步段（默认 0，全段统计）")
    ap.add_argument("--dp-sp", type=float, default=206.0, help="压差设定值（默认 206 kPa）")
    ap.add_argument("--assist-confirm", action="store_true",
                    help="仅在用户已明确书面确认闭环时使用：自动传入『我确认闭环』")
    ap.add_argument("--log-file", type=str, default=None, help="可选：把全部输出重定向到 UTF-8 日志文件")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="透传给 dispatch/loop.py 的其他参数")
    args = ap.parse_args()
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lf = open(lp, "w", encoding="utf-8", buffering=1)
        sys.stdout = lf
        sys.stderr = lf

    over = json.loads(json.dumps(ARM_SH_OVER))
    over["solver"] = args.solver
    if args.time_limit is not None:
        over["solve_time_limit"] = float(args.time_limit)
    if args.qw is not None:
        over["q_w"] = float(args.qw)
    if args.model:
        over["model"] = args.model

    env = os.environ.copy()
    env["PLATFORM_V3_OVER"] = json.dumps(over, ensure_ascii=False)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    if args.gateway:
        env["PLATFORM_GATEWAY"] = args.gateway

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    before = set(LOGS_DIR.glob("*.csv"))

    cmd = [
        sys.executable, "-X", "utf8",
        str(CODE_DIR / "dispatch" / "loop.py"),
        "--mode", args.mode,
        "--ctrl", "mpcv3",
        "--heat-floor", "off",
        "--heat-est", "on",
        "--heat-est-win", "10",
        "--minutes", str(args.minutes),
    ]
    if args.extra:
        cmd += args.extra

    print("=" * 72)
    print(f"启动 V4 测试：mode={args.mode} | solver={args.solver} | minutes={args.minutes}")
    print(f"PLATFORM_V3_OVER = {env['PLATFORM_V3_OVER']}")
    print("=" * 72, flush=True)

    t0 = time.time()
    out_kw = {"stdout": sys.stdout, "stderr": sys.stderr} if args.log_file else {}
    if args.mode == "arm" and args.assist_confirm:
        proc = subprocess.run(cmd, cwd=str(CODE_DIR), env=env,
                              input="我确认闭环\n", text=True, encoding="utf-8", **out_kw)
    else:
        proc = subprocess.run(cmd, cwd=str(CODE_DIR), env=env, **out_kw)
    elapsed = time.time() - t0

    new_csv = find_new_csv(before, args.mode)
    print("\n" + "=" * 72)
    print(f"loop.py 结束（退出码={proc.returncode}，用时 {elapsed:.1f}s）")
    if new_csv is None or not new_csv.exists():
        print("⚠️ 未找到新生成的 CSV 日志文件，请检查上方输出。")
        return proc.returncode or 1

    print(f"✅ CSV 日志已保留：{new_csv}")
    print("=" * 72, flush=True)

    save_md = new_csv.with_name(new_csv.stem + "_report.md")
    cmp_cmd = [
        sys.executable, "-X", "utf8",
        str(CODE_DIR / "tools" / "compare_rig_logs.py"),
    ]
    if args.baseline:
        cmp_cmd.append(str(Path(args.baseline).resolve()))
    cmp_cmd.append(str(new_csv))
    if args.skip_head > 0:
        cmp_cmd += ["--skip-head", str(args.skip_head)]
    cmp_cmd += ["--dp-sp", str(args.dp_sp), "--save", str(save_md)]

    cmp_proc = subprocess.run(cmp_cmd, cwd=str(CODE_DIR), env=env, **out_kw)
    return proc.returncode if proc.returncode != 0 else cmp_proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
