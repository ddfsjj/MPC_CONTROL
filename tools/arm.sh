#!/usr/bin/env bash
# 11/17 V4 上台标准启动器 —— 一条命令起闭环，参数全部固化，避免每次手打 env 漏项
#
# 用法：  tools/arm.sh [分钟数] [loop.py 的其他参数...]
#   例：  tools/arm.sh 26                 # 26 min（F 降向 + D 段那种连续段）
#         tools/arm.sh 20 --etv1-min 15  # 后面再给的参数优先，覆盖下面的默认
#
# 固化内容（11/17 实测口径；改之前先看 reports/day_1117/记录_1117.md 第 9 节）：
#   ts6_margin 0.0          TS6 上限 = Tset + 2.5；默认 0.5 会收成 Tset + 2.0
#   SC 放开                  V3 内部软限；SC 不设限（11/16 已撤出 MPC，只在安全壳守 2 K）
#   （11/26：P7 168 从本文件的 y_lim 挪到 config.yaml 的 mpc_y_bounds —— 单一数据源，preflight 的起机门槛也读它）
#   q_lead tau60 mix1       热量前馈（11/09 起）
#   R ETV1 10               默认 30 会让阀明显变懒；11/17 实测 ETV1 稳在 66 %/45 % 是这个权重下的
#
# 模型：controllers/mpc_v3.py 的 V3_MODEL 已指向 sim/ctrl_v3_1117.json
#       （11/17 泵台阶标定 k=1.282，dp34 增益 5.48 → 7.03 kPa/Hz），这里不再重复指定。
#       11/19 加 MODEL 环境变量，给 A/B 换模型用（不再手改 V3_MODEL 常量）：
#         MODEL=sim/<其他模型>.json tools/arm.sh 400
#       ⚠ 11/20 起 ctrl_v3_1119* 已判不采纳、归档到 sim/archive/，不要再写进启动命令。
#       横幅首行会打「模型：xxx（路径，env 覆盖 / V3_MODEL 默认）」——**每次切换都要看这一行**。
#
#       11/24 加 TIME_LIMIT 环境变量（求解限时，秒；默认 V3_DEFAULTS 的 0.6）：
#         TIME_LIMIT=0.70 tools/arm.sh 30
#       实测依据：撞限拍的整拍耗时 P50 0.74–0.84 / P95 0.86–0.96 s（n=5 份日志），
#       提到 0.70 后 P50 仍在 1 s 内，只有尾部少量超周期。建议 A/B 两臂同值，别只给一臂。
#
#       ⚠ 不要在命令行外面直接 export PLATFORM_V3_OVER —— 本脚本第 34 行会用固化的 OVER
#         整个覆盖掉它（含 model / solve_time_limit）。换模型用 MODEL=，改限时用 TIME_LIMIT=。
#
# 启动后 loop.py 会要求输入确认词「我确认闭环」，这是人工确认，不自动填。
#   —— 唯一的例外：ARM_ASSIST=1 时改走 tools/run_loop_assist.py（助手代起，包装脚本把确认词填掉）。
#      助手在本窗口起闭环用这条；人自己起就照上面正常用，别加 ARM_ASSIST。
set -euo pipefail
cd "$(dirname "$0")/.."

MIN="${1:-400}"   # 11/18：默认 20 是陷阱——不写 --minutes 时 10:50 自己停，G1 都跑不完；默认改成覆盖一整天（400 min ≈ 10:30 → 17:10）
shift || true

OVER='{"ts6_margin":0.0,"y_lim":{"derived_subcool_pump":[-1000000000.0,1000000000.0]},"q_lead":{"tau":60,"mix":1.0},"R":{"cdu_s7_pump2_write_0":1.0,"cdu_s7_eev_2":1.0,"tag_1785493045407":10.0}}'
if [[ -n "${MODEL:-}" ]]; then                       # 11/19 A/B 用：把 "model" 并进 JSON 尾部
  OVER="${OVER%\}},\"model\":\"${MODEL}\"}"
fi
if [[ -n "${TIME_LIMIT:-}" ]]; then                  # 11/24：求解限时（秒），两臂 A/B 应同值
  OVER="${OVER%\}},\"solve_time_limit\":${TIME_LIMIT}}"
fi
if [[ -n "${SOLVER:-}" ]]; then                      # 求解器切换：默认 ssn（30 变量精确半光滑牛顿）；SOLVER=osqp 可 1 秒回退原版 OSQP
  OVER="${OVER%\}},\"solver\":\"${SOLVER}\"}"
fi
if [[ -n "${OVER_EXTRA:-}" ]]; then                  # 11/25：任意额外覆盖（JSON 片段，顶层键整体替换）
  #   例：OVER_EXTRA='{"y_bounds":{"cav_margin":[5.0,1000000000.0]}}' tools/arm.sh 60
  #   ⚠ y_bounds 是**整体替换** config 的 analysis.mpc_y_bounds —— 改 cav_margin 时要把 P4 / TS8 一起写全。
  #   ⚠ 不要写 null（JSON null → None，mpc_v3 里 yb.update() 不做规范化）；该侧不设限用 ±1e9。
  OVER=$(OVER="$OVER" EXTRA="$OVER_EXTRA" ../.venv/bin/python -c "
import json, os
a = json.loads(os.environ['OVER']); b = json.loads(os.environ['EXTRA'])
a.update(b); print(json.dumps(a))")
fi
export PLATFORM_V3_OVER="$OVER"

# 18:35 用户定：测试一开始就默认有监控 —— 不在跑就顺手起一份（它自己读网关，闭环停了也不断）。
#   · 已在跑就不动（不重复起、不重复弹浏览器）
#   · 起不来不影响闭环（整段 || true，且 set -e 下也不会退出）
#   · 不想弹浏览器：PLATFORM_NO_BROWSER=1 tools/arm.sh ...
if ! pgrep -f "[t]ools/live_board\.py" >/dev/null 2>&1; then
  echo "监控：起一份 tools/live_board.py（127.0.0.1:8765）"
  ( nohup ../.venv/bin/python -X utf8 tools/live_board.py > reports/day_1119/live_board.out 2>&1 & ) || true
  sleep 1
  if [[ "${PLATFORM_NO_BROWSER:-0}" != "1" ]]; then
    open "http://127.0.0.1:8765" >/dev/null 2>&1 || true
  fi
fi

ARGS=(
  # 11/26 21:56：去掉 --etv1-min 15 —— ETV1 下限只由 config 的 analysis.mpc_bounds 一处决定（现 [15, 85]）。
  #   原来这里写 15、config 写 20，实际生效 15，是"两处各写一套"的典型；要临时 A/B 再加 --etv1-min N 即可（参数默认 None）。
  --mode arm --ctrl mpcv3 --heat-floor off --heat-est on --heat-est-win 10
  --minutes "$MIN" "$@"
)

if [[ "${ARM_ASSIST:-0}" == "1" ]]; then
  echo "⚠️ 助手代确认（ARM_ASSIST=1）：确认词由 tools/run_loop_assist.py 自动填入，不是人工输入" >&2
  exec caffeinate -dimsu ../.venv/bin/python -X utf8 tools/run_loop_assist.py "${ARGS[@]}"
fi

exec caffeinate -dimsu ../.venv/bin/python -X utf8 dispatch/loop.py "${ARGS[@]}"
