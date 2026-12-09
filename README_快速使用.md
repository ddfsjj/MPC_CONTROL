# V4 独立平台：本地适配版

本轮仅完成本地适配，默认 `device.mode: sim`、`write_enabled: false`、`commissioned: false`。
没有连接 PLC，没有部署 RK。`controllers/` 及固定模型保持原始字节，测试使用哈希清单验证。

## 本地运行

在本目录创建独立 Python 虚拟环境并安装 `requirements-dev.txt`。本轮实际验证为 Windows / Python 3.12，精确版本见 `requirements-local-lock.txt`。

PowerShell：

```powershell
$env:MPC_OPERATOR_TOKEN = Read-Host '输入本地测试操作口令（至少32字符）' -MaskInput
.\.venv\Scripts\python.exe -X utf8 dispatch/server.py
```

打开 http://127.0.0.1:8767/ 查看设备、登录；打开 `/console` 设置 Tset/压差目标并启动只读计算。
0 分钟表示持续运行；停止 MPC 保持泵阀。模拟设备页显示的是合成读数，不是现场记录。
默认未投运，因此模拟模式也不自动获得泵、加热或闭环操作许可。闭环计算测试使用独立 FakePlantV3，不通过放宽默认门禁实现。

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

测试包含禁用真实 PLC 传输的保护。HTTP 测试只访问本机回环地址。

## 边界

- 默认固定模型 `sim/ctrl_v3_1117_r66.json`，SSN 默认，OSQP 可选；不支持旧 PID/MPC 控制入口或任意替换模型。
- 网页目标沿用 `dispatch/setpoints_v3.json`；运行数据在 `runtime/`，不提交 Git。
- 旧网关加热/过夜/阶跃脚本已停用，设备动作应经设备页与控制权限管理。
- `tools/preflight.py` 仅检查本机设备服务，不再探测旧上位机或冷却塔。
- `tools/run_v4_test.py` 保留只读计算/报告用途；闭环操作从已登录网页发起。
- 分析绘图及 parquet 导出可另装 `requirements-analysis.txt`，不属于核心启动依赖。
- 设备级保护阈值继承旧平台，V4 检测阈值保留；任何一层触发都撤权并交设备保护停热。三路液路限值对齐 V4；现场投运需复核两层保护策略与点位，不得仅凭本轮测试开启写入。

后续 RK 安装准备和准确同步范围见 `deploy/README.md`。
