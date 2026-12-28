# RUA 主库目录与历史资产

[返回主页](../README.md) · [单回合入口](../agent_harness/manipulation/episode.py) · [策略说明](../agent_harness/manipulation/README.md)

## 从哪里开始

| 目的 | 路径 | 责任与边界 |
|---|---|---|
| 开发智能体 | `agent_harness/agent/`、`agent_harness/contracts/`、`agent_harness/runtime/` | 单步决定、可用能力、回执、执行账本与中断。命令发出后仍需核对传感器。 |
| 调试操作 | `agent_harness/manipulation/` | 感知、标定、技能、候选比较及回合内的恢复记忆。反事实使用本地观测模型，夹持证据无法证明任务达成。 |
| 校验克隆 | `training/counterfactual.py` | [恢复模块](../agent_harness/manipulation/recovery.py)直接依赖该文件。轻量检出单独保留它及包初始化文件。 |
| 查技能契约 | `skills/`、`agent_harness/schemas/` | 公开能力与参数定义。每个评测入口仍须明确限制可用工具。 |
| 查外部成绩 | 独立仓库 `rua-crossbench` | 使用冻结的主库提交，管理官方任务、控制步数、费用、日志和判分。自建工业评测仓库单独维护。 |

## 在新目录检出核心代码

将 [checkout_rua_core.py](../scripts/checkout_rua_core.py) 单独保存到本地，或从现有仓库的 `scripts/` 目录运行。需要 Python 3.10+、支持部分克隆及稀疏检出的 Git，以及主库读取权限。下例在 Windows 上运行，目标目录须尚不存在。

```powershell
python checkout_rua_core.py D:/RUA-core --ref codex/rua-reliability
Set-Location D:/RUA-core
git rev-parse HEAD
python -m pytest -q -rs agent_harness/tests/test_rig.py agent_harness/tests/test_sensor_recovery.py
```

`--ref` 可指定已推送的分支或完整提交号。复现实验时，优先提供评测仓库锁定的提交号。记录输出的版本，代码修改前用 `git switch -c codex/my-experiment` 创建自己的分支。脚本只准备代码，不安装依赖，不启动评测。离线测试需要 pytest，视觉部分另需 NumPy、SciPy、OpenCV 和 Pillow。

用脚本实际检出 `ca42ca4` 后，工作目录含 94 个文件，共 450,692 字节，统计时排除 `.git/`。该版本的 18 项操作与恢复离线测试全部通过。后续版本会随核心代码增减而变化。

轻量检出只取开发所需文件。查看主页折叠部分的旧文档与图片时请打开 GitHub。若要在这个新目录恢复完整文件树，运行 `git sparse-checkout disable`。该命令需要下载缺失内容，请先确认磁盘和网络可用。浅克隆仍只包含指定版本的历史。

## 全仓中保留的工程

| 用途 | 保留路径 | 改动时要检查什么 |
|---|---|---|
| 旧版研究和回归 | `agent_env/`、`benchmarks/`、`training/`、`results/` | L1 环境、L2 适配、冻结的 400 回合故障集、实验记录。[能力注册](../agent_harness/contracts/capabilities.py)会读取 L1 能力表，[历史条件实验](../agent_harness/scripts/run_conditions.py)依赖环境和训练包。 |
| ROS 2 接口与应用 | `src/robot_collab_interfaces/` 及 `src/robot_collab_*` 节点 | 接口、导航、感知、手臂、语音和任务调度。保留消息和包路径，供后续机器人接入。 |
| 旧 Gazebo 仿真 | `src/robot_collab_sim/`、`src/robot_collab_gz_bridge/`、`src/robot_collab_bringup/` | 实验室与车间各两份世界、移动底座、CR10 网格、校准模型和桥接节点。`gz_sim_demo.launch.py` 读取仿真包，`setup.py` 按原目录安装网格和世界文件。 |
| 第三方快照 | `third_party/openpose/`、`third_party/ultralytics/`、`third_party/VINS-Mono/` | 可选手势、检测和里程计。原许可及出处保存在 `THIRD_PARTY.md`。旧 `scripts/fetch_third_party.sh` 只检查目录存在性。 |
| 工程与维护 | `docs/`、`scripts/`、`tests/`、`deploy/`、`docker/`、`.github/` | 历史方案、回归测试、工作区构建和 CI。全仓校验使用 `scripts/check_all.sh`，需要完整检出。 |

在 `ca42ca4` 版本，Git 跟踪 3,222 个路径。其中第三方快照共 2,753 个，占 85.4%，按文件数统计。仿真包 `src/robot_collab_sim/` 有 34 个文件。保留原路径可以复现旧实验，轻量检出避免把这些文件带入策略开发目录。统计可用 `git ls-tree -r --name-only HEAD` 复核。
