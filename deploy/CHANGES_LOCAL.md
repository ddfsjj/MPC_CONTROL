# 本地适配变更与验证清单

本轮未连接PLC、未连接RK、未部署、未推送GitHub。原始V4目录及旧项目目录未修改。

## 验证结果

- Windows / Python 3.12：59 passed、31 subtests passed；49 warnings（数值计算依赖警告，未隐藏测试失败）。
- SSN/OSQP各20步FakePlantV3闭环，有限数值及固定66阶模型检查通过；不代表现场性能验收。
- 本机HTTP测试覆盖认证、历史、只读默认、持续dry启动、重复启动拒绝、停止及CSV生成。
- 默认网页模拟是静态合成读数；动态闭环在独立FakePlantV3测试中验证。
- 控制器/固定模型/负载模型原始哈希均通过；Python编译及git diff --check通过。
- ARM64安装、RK性能、真实点位读写与保护动作尚未验证。

## 文件清单

| 文件 | 用途 | 后续部署 |
|---|---|---|
| `.gitattributes` | 固定Linux脚本和代码换行格式 | 验收/开发时同步 |
| `.gitignore` | 排除本机环境、日志和运行状态 | 验收/开发时同步 |
| `README_快速使用.md` | 本地启动、测试及迁移边界 | 未来运行或运维同步；本轮不部署 |
| `collect.py` | 从本机历史服务导出数据 | 未来运行或运维同步；本轮不部署 |
| `config.yaml` | 本机8767入口、模拟设备配置；保留V4算法参数 | 未来运行或运维同步；本轮不部署 |
| `deploy/README.md` | 未来准确同步目录与安装边界 | 未来运行或运维同步；本轮不部署 |
| `deploy/environment.example` | 未来服务账号口令/路径环境示例 | 未来运行或运维同步；本轮不部署 |
| `deploy/install.sh` | 仅安装依赖和编译检查，不启动服务 | 未来运行或运维同步；本轮不部署 |
| `deploy/mpc-control-v4.service` | 未来独立Linux服务模板 | 未来运行或运维同步；本轮不部署 |
| `device/__init__.py` | 设备模块入口 | 未来运行或运维同步；本轮不部署 |
| `device/catalog.py` | 点表加载与XLSX通信地址编译 | 未来运行或运维同步；本轮不部署 |
| `device/client.py` | 本机认证及控制命令客户端 | 未来运行或运维同步；本轮不部署 |
| `device/control.py` | 操作许可、控制权、保护、24路加热时序及锁存 | 未来运行或运维同步；本轮不部署 |
| `device/control_config.json` | 未投运门禁、设备保护参数及对齐V4的三路MV限值 | 未来运行或运维同步；本轮不部署 |
| `device/history.py` | SQLite本地历史及容量管理 | 未来运行或运维同步；本轮不部署 |
| `device/http.py` | 点位、历史、设备动作HTTP适配 | 未来运行或运维同步；本轮不部署 |
| `device/runtime.py` | 模拟/S7采集、数据质量、历史记录及模拟读数 | 未来运行或运维同步；本轮不部署 |
| `device/tags.json` | 旧项目点表候选，保留地址来源及24路安装范围 | 未来运行或运维同步；本轮不部署 |
| `device/transport.py` | 串行S7传输及内存模拟传输 | 未来运行或运维同步；本轮不部署 |
| `device/units.py` | 保留F4已确认单位修正 | 未来运行或运维同步；本轮不部署 |
| `dispatch/auth.py` | 操作口令、会话、内部凭证、审计及同源校验 | 未来运行或运维同步；本轮不部署 |
| `dispatch/device.html` | 设备操作、泵阀、24路加热、历史查询页面 | 未来运行或运维同步；本轮不部署 |
| `dispatch/loop.py` | 接入控制权、心跳、故障停热与释放；支持连续运行及固定模型校验 | 未来运行或运维同步；本轮不部署 |
| `dispatch/resume.py` | 本机历史预热及坏质量/断档处理 | 未来运行或运维同步；本轮不部署 |
| `dispatch/server.py` | V4网页与设备API、认证、目标文件、控制子进程生命周期 | 未来运行或运维同步；本轮不部署 |
| `dispatch/steady_db.py` | 本机历史稳态数据读取 | 未来运行或运维同步；本轮不部署 |
| `dispatch/v4.html` | V4目标、求解器选择、启停及运行状态页面 | 未来运行或运维同步；本轮不部署 |
| `gateway_url.py` | 强制本机设备服务，禁止外部网关探测 | 未来运行或运维同步；本轮不部署 |
| `requirements-analysis.txt` | 可选绘图及parquet工具依赖 | 未来运行或运维同步；本轮不部署 |
| `requirements-dev.txt` | 离线测试依赖 | 验收/开发时同步 |
| `requirements-local-lock.txt` | 本轮Windows/Python3.12精确测试环境 | 验收/开发时同步 |
| `requirements-runtime.txt` | 核心运行依赖范围 | 未来运行或运维同步；本轮不部署 |
| `requirements-s7.txt` | 未来板端S7驱动依赖，本轮未使用 | 未来运行或运维同步；本轮不部署 |
| `safety/safety.yaml` | 保留V4监视及MV限速，移除直接泵/加热故障动作交设备层仲裁 | 未来运行或运维同步；本轮不部署 |
| `tags_export_1794795032444.xlsx` | 旧项目权威点表来源副本，用于编译一致性验证 | 验收/开发时同步 |
| `tests/conftest.py` | 离线测试禁止真实PLC传输 | 验收/开发时同步 |
| `tests/test_control.py` | 移植并适配离线设备/保护/单位/HTTP或服务回归测试 | 验收/开发时同步 |
| `tests/test_control_review.py` | 移植并适配离线设备/保护/单位/HTTP或服务回归测试 | 验收/开发时同步 |
| `tests/test_device.py` | 移植并适配离线设备/保护/单位/HTTP或服务回归测试 | 验收/开发时同步 |
| `tests/test_field_units.py` | 移植并适配离线设备/保护/单位/HTTP或服务回归测试 | 验收/开发时同步 |
| `tests/test_http.py` | 移植并适配离线设备/保护/单位/HTTP或服务回归测试 | 验收/开发时同步 |
| `tests/test_server_smoke.py` | 移植并适配离线设备/保护/单位/HTTP或服务回归测试 | 验收/开发时同步 |
| `tests/test_v4_adapter.py` | 模型保真、模拟闭环、写入范围和配置回归 | 验收/开发时同步 |
| `tests/v4_baseline.json` | 原始算法及固定模型SHA256清单 | 验收/开发时同步 |
| `tools/arm.sh` | 停用绕过网页权限的旧启动方式 | 未来运行或运维同步；本轮不部署 |
| `tools/heat_ramp.py` | 停用旧外部网关自动化入口，设备操作改由网页权限管理 | 未来运行或运维同步；本轮不部署 |
| `tools/preflight.py` | 仅检查本机设备服务 | 未来运行或运维同步；本轮不部署 |
| `tools/run_deep_drops.py` | 停用旧外部网关自动化入口，设备操作改由网页权限管理 | 未来运行或运维同步；本轮不部署 |
| `tools/run_overnight_rp.py` | 停用旧外部网关自动化入口，设备操作改由网页权限管理 | 未来运行或运维同步；本轮不部署 |
| `tools/start_overnight.py` | 停用旧外部网关自动化入口，设备操作改由网页权限管理 | 未来运行或运维同步；本轮不部署 |
| `tools/step_36_0.py` | 停用旧外部网关自动化入口，设备操作改由网页权限管理 | 未来运行或运维同步；本轮不部署 |
| `tools/step_seq.py` | 停用旧外部网关自动化入口，设备操作改由网页权限管理 | 未来运行或运维同步；本轮不部署 |
| `deploy/CHANGES_LOCAL.md` | 本文件，逐文件用途及验证记录 | 运维资料 |

准确Linux同步目录见 [部署说明](README.md)。不得把Windows虚拟环境、口令或runtime历史上传覆盖旧服务。
