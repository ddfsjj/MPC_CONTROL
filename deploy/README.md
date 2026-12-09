# V4 RK3576 部署准备（本轮未部署）

## 本轮范围

本地独立网页与设备层适配。控制器、固定66阶模型、负载模型未改。默认模拟且真实写入关闭，不自动恢复操作许可。没有连接 PLC 或 RK。

## 后续同步范围

目标独立目录 `/opt/mpc-control-v4`，保留 `/opt/2pdlc-mpc` 用于回退。同步本仓库的：

- `analysis/`、`controllers/`、`device/`、`dispatch/`、`health/`、`safety/`、`sim/`、`tools/`、`deploy/`
- `config.yaml`、`gateway_url.py`、`collect.py`、`requirements-runtime.txt`、`requirements-s7.txt`
- 离线验收还需 `tests/`、`requirements-dev.txt`、`tags_export_1794795032444.xlsx`

不要覆盖旧服务配置、旧运行数据库或锁存；不上传 `.venv/`、`runtime/`、缓存、口令。

## 后续安装步骤（当前不要执行到板端）

1. 核实板端 Python/ARM64 环境，在独立目录执行 `bash deploy/install.sh`。只安装，不启动或启用服务。
2. 板端如果需要 S7，单独安装 `requirements-s7.txt`；依赖 ARM64 安装与性能尚未验证。Windows 测试环境锁文件不代表 Linux 已验证。
3. 保持 sim/write_enabled=false，运行离线测试；需要从局域网访问时显式将 config.ui.host 改为板端监听地址，默认只监听127.0.0.1。
4. 使用 `environment.example` 创建独立0600环境文件，配置实际账号及随机口令。审阅 service 模板后再安装，不自动启用闭环。
5. 另行授权现场只读核对，确认点位、单位和两层保护后，才填写投运配置。旧平台点表为迁移候选，不能外推为新现场验收。
6. 确认唯一控制者后才切换真实写入，禁止与旧服务同时控制。正常停止MPC与正常停热/停泵分别操作。

## 迁移说明

V4三路MV：Pump2频率、EEV2、ETV1；启停与加热不属于MPC命令。T9和固定支路阀仍属于模型输入。
F4有效单位维持旧平台已确认的m³/h、scale=1；XLSX原始LPM标记保留为来源，绝不再次乘0.06。
历史读取使用本机数据源，坏质量和缺样本不补造。V4安全壳不再直接执行旧onekey_shutdown或批量电压写入，故障交给设备保护层。
