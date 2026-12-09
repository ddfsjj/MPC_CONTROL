# 相变原型机控制 V4 精简定稿版（V4_精简版）

本目录是从 V4 优化工程中提炼出的**极简自包含运行包**（仅保留核心控制算法、一级安全壳、66 阶无损模型、离线假台与常用实机工具，总体积 `< 1 MB`，不依赖任何旧版 V1/V2 历史脚本）。

---

## 一、相对原版 V4 的 3 项核心定稿升级（均已通过 16.7 小时 / 60,050 拍实机过夜验收）

1. **求解器升级（`solver="ssn"`）**：在 `controllers/mpc_v3.py` 中精确消去全部 3,840 个松弛变量，改为 **30 变量半光滑牛顿法（SSN）**，并与原版 `osqp` 数学等价、保留异常自动回退原 `osqp` 兜底。实机单拍计算耗时从原版 `292 ms（26% 超时、最慢 3.67 s）` 降至 **`3.0–4.0 ms（0.00% 超时）`**。
2. **抑制真机 1 秒滞后拉锯（`q_w=0.05`）**：将卡尔曼负载观测器过程噪声 `q_w` 从 `0.5` 调稳至 `0.05`，消除 `P4` 触线时的 2 秒执行器拉锯，16.7 小时过夜主泵动作量仅 `1.11 Hz/min`、水阀 `16.6 %/min`。
3. **66 阶正交可观无损模型（`sim/ctrl_v3_1117_r66.json`）**：由 292 阶模型通过正交可观子空间投影去除 226 个不可观冗余状态，240 s 阶跃相对误差 `6.67 × 10⁻¹⁴`、卡尔曼观测器 100% 严格等价、模型体积缩小 `83.8%`（`734 KB → 119 KB`）、未来转 C 静态矩阵内存省 `71%`。
4. **通信与日志流式化**：`dispatch/loop.py` 启用 HTTP 长连接复用（有线读网关降至 `3–5 ms`）与每秒 `csv.DictWriter` 流式落盘，长跑 60,000+ 拍内存恒定不涨。

---

## 二、目录结构（极简 45 文件，总计 < 1 MB）

```text
V4_精简版/
├── config.yaml                  # 平台总配置（网关地址、MPC 边界/权重/软约束）
├── gateway_url.py               # 有线优先网关地址解析
├── controllers/                 # 核心控制算法（mpc_v3.py 默认 66 阶 + SSN + q_w=0.05）
├── dispatch/                    # 主闭环循环（loop.py）、设定值 setpoints_v3.json、日志目录 logs/
├── safety/                      # 一级安全壳（envelope.py + safety.yaml 14 点保护）
├── sim/                         # 66 阶无损模型 ctrl_v3_1117_r66.json + 离线假台 FakePlantV3
├── health/                      # 制冷剂物性查表（refrigerants.json，运行时不依赖 CoolProp）
├── analysis/                    # 派生量计算（过冷度/压差/铜板温）与去毛刺
└── tools/                       # 常用运维/测试/出图工具
    ├── preflight.py             # 上台前全项自检
    ├── run_v4_test.py           # Windows 一键测试启动器（保留 CSV + 自动出对比报告）
    ├── compare_rig_logs.py      # 单份体检 / 两份日志 A/B 对比
    ├── heat_ramp.py             # 加热平滑缓升 / 缓降停热
    ├── step_seq.py / step_36_0.py / run_deep_drops.py   # 阶跃与深降测试
    ├── run_overnight_rp.py / start_overnight.py         # 过夜随机负载（本机独立防休眠）
    ├── plot_overnight_a4.py     # 生成 A4 过夜总览 PDF
    └── reduce_model.py          # 模型正交无损降阶工具
```

---

## 三、常用命令速查（在 `V4_精简版/` 目录下运行）

### 1. 上台前自检（纯只读）
```powershell
$env:PLATFORM_GATEWAY='http://192.168.5.2:18080'
python -X utf8 tools/preflight.py --loop
```

### 2. 只读干跑 3 分钟（不下发写台，验证链路与耗时）
```powershell
python -X utf8 tools/run_v4_test.py --mode dry --minutes 3 --gateway http://192.168.5.2:18080
```

### 3. 正式上台闭环（保留 CSV 并自动出体检报告）
```powershell
python -X utf8 tools/run_v4_test.py --mode arm --minutes 30 --gateway http://192.168.5.2:18080
```
- **中途安全停止**：按 `Ctrl+C` 或在 `dispatch/` 下新建空文件 `STOP`（执行器原地保持）。
- **1 秒回退原版求解器 / 旧参数**：加 `--solver osqp` 或 `--qw 0.5` 即可。

### 4. 单份日志体检 / 两份 CSV 对比
```powershell
python -X utf8 tools/compare_rig_logs.py dispatch/logs/旧版.csv dispatch/logs/新版.csv --save reports/对比报告.md
```

### 5. 加热缓降停机（安全收工顺序：先缓降到 0 V → 停闭环 → 停泵）
```powershell
$env:PLATFORM_GATEWAY='http://192.168.5.2:18080'
python -X utf8 tools/heat_ramp.py --kw 0 --confirm ramp-0 --dwell 45
```

### 6. 依赖环境（Python 3.10+）
仅需标准科学计算包：`numpy`、`scipy`、`osqp`、`pandas`、`pyyaml`、`requests`（画图额外需 `matplotlib`；**运行时无需安装 `CoolProp`**）。
