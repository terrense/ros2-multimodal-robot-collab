# RUA · 多模态机器人协作

这个仓库维护参加评测的 **RUA 智能体**。从[单回合入口](agent_harness/manipulation/episode.py)跟踪一次决策，从[闭环运行时](agent_harness/agent/loop.py)检查动作怎样派发、记录和中断。只想开发策略时，可以跳过 ROS 2 和 Gazebo。

| 想排查什么 | 从这里开始 |
|---|---|
| 认错物体、抓偏 | [双相机观测](agent_harness/manipulation/rgb.py) · [坐标标定](agent_harness/manipulation/rig.py) |
| 末端没到位、没有松爪 | [技能控制器](agent_harness/manipulation/arm.py) · [工具回执](agent_harness/runtime/client.py) |
| 重复失败、没有利用反馈 | [模型决策](agent_harness/manipulation/reason.py) · [反事实比较](agent_harness/manipulation/recovery.py) · [回合内恢复记忆](agent_harness/manipulation/bank.py) |

**先做离线检查**。在仓库根目录运行以下命令，无需密钥，也不会启动仿真或连接机械臂。视觉测试需要 NumPy、SciPy、OpenCV 和 Pillow，缺包时检查跳过项。

```sh
python -m pytest -q -rs agent_harness/tests/test_rig.py agent_harness/tests/test_sensor_recovery.py
```

[目录分层与历史资产](docs/REPOSITORY_MAP.md) · [轻量检出脚本](scripts/checkout_rua_core.py) · [策略边界](agent_harness/manipulation/README.md) · [项目许可证](LICENSE)

外部评测由独立的 `rua-crossbench` 连接第三方环境。策略仅使用公开指令与传感器信息。主库历史实验中的分数只适用于各自的协议。

---

<details>
<summary><strong>历史工程资料</strong> · 展开查阅 ROS 2 部署、Gazebo 车间、旧基准、训练与校准记录</summary>

<div align="center">

# ROS2 Multimodal Robot Collaboration

**Agent Supervisor + Mobile Base + Manipulator + Multimodal Perception**

![ROS2](https://img.shields.io/badge/ROS2-Humble-22314E?style=for-the-badge&logo=ros&logoColor=white)
![Ubuntu](https://img.shields.io/badge/Ubuntu-22.04-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)
![Gazebo](https://img.shields.io/badge/Gazebo-Classic-orange?style=for-the-badge)
![Nav2](https://img.shields.io/badge/Nav2-Mobile%20Base-0A7EA4?style=for-the-badge)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Tool%20Detection-FF6F00?style=for-the-badge)
![OpenPose](https://img.shields.io/badge/OpenPose-Gesture%20Control-8A2BE2?style=for-the-badge)
![VINS-Mono](https://img.shields.io/badge/VINS--Mono-VIO%20SLAM-6A5ACD?style=for-the-badge)

[![CI](https://github.com/terrense/ros2-multimodal-robot-collab/actions/workflows/ci.yml/badge.svg)](https://github.com/terrense/ros2-multimodal-robot-collab/actions/workflows/ci.yml)
[![Container](https://github.com/terrense/ros2-multimodal-robot-collab/actions/workflows/docker.yml/badge.svg)](https://github.com/terrense/ros2-multimodal-robot-collab/actions/workflows/docker.yml)

面向实验室/工业工作站场景的多模态机器人协作与工具递送系统。把移动小车、机械臂、相机、YOLOv8、OpenPose、人脸识别、VINS-Mono、Nav2、ASR/TTS 和任务级 Agent 调度统一到 ROS 2 分布式框架中，实现「识别工具 → 移动取物 → 机械臂抓取 → 递送给操作者」的闭环。

</div>

> **当前全部运行在 Gazebo 仿真上，没有真机验证。** 机械臂执行、人脸识别、语音、手势都是仿真或桩节点；YOLOv8 默认用桩，可切真推理。所有「实测」字样都指仿真或 CPU 上的可复现测量，不指物理机器人。

**这个仓库在回答一个问题**：*哪种监督信号能修好哪种失败模式*。仿真不是为了「看起来像
机器人」，是为了让故障**可控、可重复、可量化** —— 同一批场景里注入导航超时、遮挡、抓取
滑脱、掉件、操作者不在位，然后比较 SFT / DPO / PPO / OPD 训出来的策略各修好了哪一类。

| 层 | 在哪 | 干什么 |
|---|---|---|
| 仿真 | `src/robot_collab_*` | 产生故障、产生证据（Gazebo + 传感器 + Nav2） |
| 运行时 | `agent_harness/` | 从 OpenRUA 吸收的工程纪律：契约、可靠执行、每个副作用都有回执和账本 |
| 训练栈 | `agent_env/` + `training/` | 在仿真里学：SFT → DPO → Step-Level PPO → OPD |

**先读这三页**：[`docs/overview.md`](docs/overview.md)（这是什么、仿真干什么、OpenRUA 融合到哪了） ·
[`docs/status.md`](docs/status.md)（现在测出了什么、还差什么） ·
[`docs/specs/README.md`](docs/specs/README.md)（八条工作线的阶段地图）

## 目录

- [快速开始](#快速开始) · [仿真车间](#仿真车间workshop)
- [**这是什么 / 仿真干什么 / OpenRUA 融合到哪了**](docs/overview.md)
- [项目状态](#项目状态) · [**全项目现状与卡点**](docs/status.md) · [三条工作线](#三条工作线)
- [**图与表：现在到底测出了什么**](#图与表现在到底测出了什么)
- [总体架构](#总体架构) · [分层职责](#分层职责)
- [移动小车](#移动小车负责什么) · [机械臂](#机械臂负责什么) · [感知](#感知系统怎么配合) · [Agent](#agent-和-multi-agent-设计)
- [完整任务流程](#完整任务怎么跑) · [ROS 2 接口速查](#ros2-接口速查)
- [工程结构](#工程结构) · [测试](#测试)
- [后训练](#后训练从规则恢复到可训练策略) · [L1↔L2 校准](#l1l2-校准)
- [第三方源码](#third-party-source) · [Roadmap](#roadmap) · [License](#license)

---

## 快速开始

目标：在 Windows + WSL2 里构建项目，在 Gazebo 看见小车，用 ROS 2 命令让它动起来。

**环境**：Windows 11 + WSL2、Ubuntu 22.04、ROS 2 Humble、Gazebo Classic 11、Nav2、Python 3.10、colcon、rosdep。

### 1. 安装依赖（一次）

```bash
wsl -d Ubuntu-22.04
```

```bash
sudo apt update
sudo apt install -y software-properties-common curl gnupg lsb-release
sudo add-apt-repository universe

sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | \
sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install -y \
  ros-humble-desktop \
  ros-humble-navigation2 ros-humble-nav2-bringup \
  ros-humble-gazebo-ros-pkgs ros-humble-slam-toolbox \
  ros-humble-robot-localization ros-humble-rmw-cyclonedds-cpp \
  python3-colcon-common-extensions python3-rosdep python3-vcstool python3-pip

sudo rosdep init || true   # 只需一次
rosdep update
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
```

> **`ros-humble-rmw-cyclonedds-cpp` 不是可选的。** WSL2 的 `networkingMode=mirrored`
> 会让 Fast DDS 跨进程丢 Topic 数据（发现和服务还能用）。仓库的所有脚本都默认
> `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`，缺这个包会看到节点都在、话题却没数据。

> **换机器 / 新会话接手**：装完依赖后按下面第 2 步构建，再装 gz-sim 那一个包
> （`ros-humble-ros-gz` + `gz-fortress`），然后**先读这三份**：
> [`docs/status.md`](docs/status.md)（现状页）、
> [`docs/plans/CLOSED_LOOP_AGENT_RESEARCH_MASTER_PLAN.md`](docs/plans/CLOSED_LOOP_AGENT_RESEARCH_MASTER_PLAN.md)（下一条主线和验收门）、
> [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)（每个实验的记录，含坑）。
> 本地状态一次性的，跑之前不用清：仿真栈是脚本起的，停了就没了。

### 2. 构建

```bash
cd <你的克隆路径>/ros2-multimodal-robot-collab-main

bash scripts/check_ros2_env.sh        # 检查 ROS2 / Gazebo / Nav2
bash scripts/build_ros2_workspace.sh # 只构建 src/
```

`third_party/` 里是 vendored 源码快照（VINS-Mono / OpenPose / Ultralytics），**不要**让 colcon 编译它们。

> 建在 `/mnt/d` 或 `/mnt/f` 上很方便但更慢。重度使用 Gazebo/Nav2 时把仓库拷进 WSL 的
> ext4 文件系统（`~/work/`）会明显更快。

### 3. 看见机器人并让它动

开三个 WSL 终端，都要先 `cd` 到仓库根目录。

**终端 A** — 起 Gazebo + 节点栈：

```bash
bash scripts/run_gazebo_visible_demo.sh
```

**终端 B** — 让小车动起来：

```bash
bash scripts/send_motion_test.sh 5
```

**终端 C** — 干跑一份 Agent 计划（不派发）：

```bash
bash scripts/run_agent_plan_dry_run.sh
```

终端 A 仍在运行时，把计划真正打到活的 ROS 2 图上：

```bash
bash scripts/execute_agent_plan.sh
```

收工：

```bash
bash scripts/stop_gazebo_demo.sh
```

### 4. 接入真实 Nav2

```bash
# 等价于 start_slam:=true start_nav2:=true nav_backend:=nav2
FULL_NAV=1 bash scripts/run_gazebo_visible_demo.sh
```

另开一个终端：

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 action send_goal /skills/navigate_to_station \
  robot_collab_interfaces/action/NavigateToStation \
  "{station_id: 'station_a', reason: 'visible Nav2 test'}" --feedback
```

站点坐标来自 `src/robot_collab_bringup/config/stations.yaml`，不在上层写死底盘坐标。

### 5. 真实 YOLOv8（可选）

默认工具检测是写死的桩节点（`tool_detector_node`），保证离线可跑。切真推理：

```bash
pip install ultralytics
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && mv yolov8n.pt models/

FULL_NAV=1 bash scripts/run_gazebo_visible_demo.sh use_yolo:=true
ros2 topic echo /perception/tool_detections      # 应看到真实 label/confidence
python3 scripts/snapshot_camera.py               # 确认相机里有目标物
```

COCO 预训练权重认不出项目工具，所以 `demo_params.yaml` 把若干常见 COCO 类
（bottle / cup / cell phone…）映射到请求的 `tool_id`。在机器人相机前放一个这类物体，
`/perception/tool_detections` 就会出真实检测、放行任务。

### 6. 用一句话指挥机器人（可选）

```bash
cp .env.example .env       # 填入 DEEPSEEK_API_KEY 或 MINIMAX_API_KEY，.env 不进 git
bash scripts/run_gazebo_demo.sh            # 仿真栈先起来

# 一句话进去，机器人动起来：模型出计划，harness 校验每一步，真栈执行
bash scripts/nl_mission.sh "把 3mm 六角扳手送到 station_a"

# 只看计划、不派发
bash scripts/nl_mission.sh "走到 handover_zone" --dry-run
```

计划和执行是分开的两步，中间没有捷径：模型只能产出结构化的计划 JSON，
每一步都要过 `skills/` 里这张能力表和 `CapabilityRegistry` 的校验，
名字对不上的能力在机器人动之前就被拒掉。密钥只从环境变量（或本地
`.env`）读，仓库里不放。

### 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| Gazebo 起不来，报 `Failed to initialize scene` | 覆盖了 `GAZEBO_RESOURCE_PATH`，把 Gazebo 自带的 Ogre media 藏了 | **不要**覆盖它；只要 `GAZEBO_MODEL_PATH`（`scripts/setup_gazebo_models.sh` 会建） |
| `spawn_entity` 服务不存在 | `GAZEBO_MODEL_PATH` 指向 `/opt/ros/humble/share`，Gazebo 在扫几千个目录 | 用 `setup_gazebo_models.sh` 生成的精简目录 |
| 节点都在，话题没数据 | Fast DDS 在 WSL mirrored 网络下失效 | `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` |
| 机械臂在 Gazebo 里看不见 | MoveIt 的 URDF 缺 `<inertial>`，URDF→SDF 静默丢 link | `scripts/ensure_urdf_inertials.py` |
| 机械臂翻倒 | 动态模型没有 controller | `scripts/make_static_sdf.py`（`<static>true</static>`） |
| 窗口渲染异常 | WSLg 的 GL | `SOFTWARE_RENDERING=1 bash scripts/run_gazebo_visible_demo.sh` |
| `$'\r': command not found` | Windows CRLF | `git config core.autocrlf` / 转 LF |

完整的 15 条踩坑记录：[`docs/openrua_audit/gazebo-failure-log.md`](docs/openrua_audit/gazebo-failure-log.md)。

---

## 换到 gz-sim（ros_gz）

Gazebo Classic 之外还有 gz-sim：同一套机器人、同一个运行时、同一份契约，
换的是底下的仿真器和跟它说话的插件。

```bash
sudo apt-get install -y --no-install-recommends ros-humble-ros-gz gz-fortress
bash scripts/run_gz_sim_demo.sh                # 无窗口
bash scripts/run_gz_sim_demo.sh --gui          # 带窗口
bash scripts/run_gz_sim_demo.sh --workshop     # 车间场景（三台官方机械臂都在里面）
```

**这个移植跑起来了**，实测过的：

| | 测到的 |
|---|---|
| 底盘 | 导航说往哪开，底盘就往哪开：`tool_shelf` 停在 (1.15, -0.66)（工位在 (1.25, -0.75)），`station_a` 停在 (3.06, 0.38)（工位在 (3.20, 0.40)），这一趟里程计和车体差 0.014 m |
| 相机 | 图像、深度、点云、camera_info 都有，IMU 有，时钟有（5 秒 1129 帧） |
| 窗口 | `ign gazebo -g` 单独一个进程连到服务器上，场景看得见，机器人也看得见 |
| 整条任务 | 校验操作员 → 底盘开到工具架 → 机械臂取工具 → 开到 `station_a` 交付，整条 mission 在 gz-sim 上跑通了（节点跟 Classic 一套，不多不少） |

机器人描述只有一份（`robot_description.py gz-sim` 把 Classic 的控制器插件换成
gz-sim 的那个），实验场景也是一份（`scripts/make_gz_sim_world.py` 从 classic 的
world 生成 gz-sim 的 world，两者不会漂移）。传感器在 gz-sim 里发的是 Gazebo
Transport 的话题，由 `ros_gz_bridge` 搬到 ROS 的话题上；ROS 那边的名字跟
Classic 一样（`/camera/depth/points`、`/imu/data`……），所以下游的节点一个都不用改。

和 Classic 不一样的地方，都是 gz-sim 自己的机制造成的：

| | Classic | gz-sim |
|---|---|---|
| 底盘驱动 | `ros2_control` + `diff_drive_controller` | gz-sim 自带的 `DiffDrive` 系统 + 本仓库的转发节点（`gz_ros2_control` 在 Humble/Fortress 上会把服务器带崩） |
| 位姿真值 | `gazebo_ros_state` 插件 | gz-sim 的位姿发布系统 + 本仓库的 `gz_pose_to_model_states`（转成老话题 `/model_states`、`/link_states`） |
| 物理 | ODE | DART |
| 窗口 | Classic GUI | `ign gazebo -g`（`-g` 是"只有 GUI"，服务器另起一个进程 `-s`） |
| 原地掉头 | 不能（轮子横向打滑，只能走弧线） | 能（导航参数 `pivot_capable`，Classic 那套保持默认关闭，已测数字不变） |

**还没搬完的**：机械臂的关节没接（可用的 `gz_ros2_control` 会把服务器带崩，
Classic 里机械臂本来就是"道具"——关节锁死，动作由 arm server 模拟）；
2D 激光、Velodyne 的点云；导航绕不过工位旁边那张工作台
（直线路径撞上去，Classic 也一样）。哪些跑过、哪些还没跑、为什么，
都写在 [`docs/gz_sim_port.md`](docs/gz_sim_port.md)。

---

## 仿真车间（`--workshop`）

除默认的 lab 场景外，还有一个更接近真实工作站的车间：

```bash
bash scripts/run_gazebo_demo.sh --workshop        # 车间 + 官方机械臂模型
bash scripts/run_gazebo_demo.sh --workshop --nav2 # 再加 SLAM + Nav2
```

| 组成 | 内容 |
|---|---|
| 机械臂 | KUKA KR10（橙黑）、FANUC M-10iA（绿）、车载 Dobot CR10（白 + 深蓝）——都是官方 URDF，不是自绘盒子 |
| 本体 | Dobot 装在加宽加重的移动底盘上（0.80×0.62×0.22 m，30 kg，轮距 0.72 m），不会翻 |
| 场景 | 四面墙 + 门洞、黑白格墙 + `laboratory` / `factory` 渐变字标、大型棋盘标定板、棕色/米黄两张工作台、全局相机 |
| 传感器 | RealSense D435（RGB-D）与 Velodyne VLP-16，均为官方 description |

场景由脚本生成，不手改 world 文件：`scripts/generate_workshop_world.py`（几何）+
`scripts/generate_workshop_textures.py`（贴图）。

> **三台机械臂要先下载**：KUKA 和 Dobot 的官方描述带网格，几百 MB，放在
> `third_party/robot_descriptions/`（不入库）；FANUC 走 apt 包。
> `bash scripts/fetch_robot_descriptions.sh` 拉下来，车间场景才起得来。

### 车间 vs 实验室：同一个仿真，两个 world

| World | 内容 | 谁在用 |
|---|---|---|
| `collab_lab.world` | 地面、站点标记、工具架、箱子和墙（障碍物） | **默认**。导航、回执、校准、CI 都跑它 |
| `workshop.world` | 墙、工作台、棋盘标定板、**任务站点**、三台官方机械臂 | `--workshop` 时加载 |

**不是两套仿真**：同一个 launch、同一套 ROS 节点、同一张图、同一套运行时。
移动小车在两个 world 里都在 —— `gazebo_world.launch.py` 负责把它 spawn 进去。
区别只有「加载哪个 world 文件」和「要不要把三台机械臂放进来」。

**车间场景现在也带任务站点**（工具架 + 三个交接点，和实验室 world 同名同位同色）：
以前车间里有机械臂却没有站点，场景和任务分在两个地方。

<img alt="the workshop workcell from the overhead camera" src="docs/figures/workshop_overhead.png" width="720">

车间全景（真栈截图，`/workshop/overhead/image_raw` 拍的）。

---

## 项目状态

主套件 **557 passed / 3 skipped**，harness 套件 **86 passed**（另 3 个 ROS 测试在 CI 的 ROS 容器里跑）。本地门禁 `bash scripts/check_all.sh` 跑的和 CI 同一套检查，所以「本地绿」和「CI 绿」是一回事；CI 在 `main` 上现在是全绿的。

| 模块 | 已实现 | 验证到什么程度 |
|---|---|---|
| **CI/CD** | lint · pytest · harness pytest · ROS 2 容器构建 · **真栈三连：真实递送 + 校准探针 + 线缆故障** · GHCR 镜像 | CI 全绿 |
| **契约 v1.2** | 命令身份、执行状态（含 `unknown`）、回执、快照新鲜度、能力注册表 | 单测 |
| **工具运行时** | 每资源 FIFO、只撤销排队、SQLite 账本、失败关闭、按资源加锁；**控制指令独占自己的资源**，急停不会被排在它要停的那个动作后面 | 15 项故障注入（进程内）+ 真栈实测：急停前 0/5 停不住，改完 5/5 停得住 |
| **Agent 闭环** | observe → 决定**一个**动作 → 校验 → 提交 → 等回执；轮数/字符/墙钟预算 | 单测 |
| **观测快照** | D435 快照 + `map→camera_link` + 评估字段隔离 | 仿真 |
| **仿真车间** | 见上节 | Gazebo 实测 |
| **gz-sim 移植** | 实验室 + 车间两个场景都能跑；物理引擎、窗口、底盘驱动、位姿真值、点云坐标系都对；整条任务在 gz-sim 上跑通 | 见 [`docs/gz_sim_port.md`](docs/gz_sim_port.md) |
| **传感器** | D435（RGB-D）、VLP-16、16 线激光、2D 雷达、IMU | 话题实测 |
| **导航** | Nav2 `NavigateToPose` 打通；SLAM 用 odometry 建图 | 仿真实测（scan matching 已关闭，见下） |
| **L2 适配器** | 实时栈装进 L1 的 `reset()/step()`；动作映射写全，不支持的动作带原因拒绝；同一套评测给实时栈打分并产出回执指标 | **逻辑已测；ROS 路径已跑过一次十任务的评估** |
| **回执指标** | L1 与 L2 两条路径用同一套契约映射算回执指标，并发进 `docs/results.md`；L1 路径测不出的两项（时延、重复效应）写「不适用 + 原因」，不写 0 | 两条路径都测了：L1 4205 次调用（0% 不确定结果），L2 三十次真实任务（0% 不确定、p50 时延 10.0s、0% 重复效应） |
| **并发调度** | 每资源一把锁 + `MultiThreadedExecutor` + 每资源 callback group（`--concurrent`） | **rclpy 层已验（CI 里跑），全栈未跑** |
| **线缆故障注入** | 判据先写（`docs/specs/wire-faults.md`，12 条：安全/活性/设置）+ `tc netem` 六套场景 + 按判据判定 | **已构建，六套场景都在真栈上跑过、12 条全过**；整个实验在 user+network 命名空间里，95% 丢包下命令以 `unknown` 收场，账本挡住后续派发直到人工认领。**CI 里也跑一套** |
| **L1↔L2 校准** | 九类故障的 L1 参考值（从配置推导）、每族测量方案、执行器、场景驱动、清单写入 | **9/9 已测**：`nav_timeout` 100%（L1 说 66.5%）、`identity_mismatch` 0%（L1 说 34.6%）、`low_confidence` 0%（L1 说 50%）、`user_cancel` 0%（L1 说 100%）、`tool_missing` 100%（一致）、`grasp_failure`/`tool_drop`/`no_progress`/`visual_occlusion` 都是"造得出故障、恢复也走通"的那种；这后四族靠的是改机器人自己的节点 |
| **实验基线** | 规则基线 76.1% / 脚本专家 100%（400 条故障注入 benchmark） | **CPU 可复现**，产物入库 |
| **后训练栈** | SFT / DPO / Step-Level PPO / OPD + 显存预检 + teacher 独立服务 | **未上 GPU**，六条臂 pending |

**已知限制**（都在文档里写明了，不是待办清单）：

- **底盘会打滑，转向要一边转一边开。** 里程计数出来的轮子转圈比底盘走过的路多，所以导航按仿真世界自己的模型位姿来开，而不是按里程计；每次到站仍然把两者对一次，把差值写进反馈（`nav_skill_server` 的 `_disagreement`），而不是装作到了。底盘不能在原地转，也不能绕开障碍物，所以站点都摆在工位中间的开阔处。
- **底盘上的 Dobot 是道具。** 它的关节被锁死了：这台底盘上的机械臂由 `arm_skill_server` 模拟，真实关节没人驱动；而自由的关节和底盘与地面的接触是求解器没法同时满足的两个约束，它放弃的时候整个模型的速度会变成 NaN——控制器随之停止下发指令，而日志里一个字都没有。它 14 公斤，装在轮轴后面会把底盘翘翻，所以现在装在轮轴上方。
- **SLAM scan matching 关闭。** 用 odometry 建图，没有回环和漂移校正。调参实验做到 84% 跟踪率仍会导航失败，所以关掉直到能用同样方法验证。
- **机械臂执行是仿真的。** `arm_skill_server` 用 `simulate_step_seconds` 模拟动作，没有接 MoveIt2 或厂商 SDK。
- **人脸 / 语音 / 手势是桩或用 vendored 源码跑，没有真机。**
- **六条模型实验臂没跑过。** `docs/results.md` 里 pending 的行就是它们。
- **决策还是开环的。** `PlanMacroPolicy.decide()` 不看观测（第一行就是 `del view`）：失败就终止，不重规划；机械臂的"成功"是报告出来的，不是物理事实。

> 上表是模块清单。**哪条线卡在哪、下一步该动什么**，见
> [`docs/status.md`](docs/status.md) —— 全项目现状页。一句话版本：
> **机器人和运行时都通了，但一个模型都还没训**，因为那要 GPU；
> 而且在训之前，闭环本身要先闭上**（物理结果 → 观测 → 重规划 → 经验证的恢复记忆）**，
> 路线在 [`docs/plans/CLOSED_LOOP_AGENT_RESEARCH_MASTER_PLAN.md`](docs/plans/CLOSED_LOOP_AGENT_RESEARCH_MASTER_PLAN.md)。

---

## 图与表：现在到底测出了什么

| 测了什么 | 结果 |
|---|---|
| **9 / 9** 族故障在真栈上实测 | 每族 30 样本（改机器人节点才造得出的四族是 5–10 样本） |
| **4** 族推翻了 L1 的假设 | 方向一致：L1 假设了真栈没有的自愈 |
| **6** 套线缆故障场景 × **12** 条判据 | 全过；95% 丢包下命令以 `unknown` 收场 |
| **+80** 个百分点的任务成功率 | 回执给闭环带来的，同一策略只差一个变量 |
| **0** 条模型臂跑过 | 缺 GPU，其余都通了 |

下面的每一张图都由**已入库的产物**生成（`scripts/make_figures.py` 读
`benchmarks/calibration_v1.json`、`results/eval/*.json`、`results/wire/*.json`、
`results/conditions.json`），图里写的数和一个 JSON 旁边的
`docs/figures/figures.json` 一一对应 —— `tests/test_figures.py` 会核对，
**图不可能和数据脱节**。

### 校准：L1 假设的自愈，实时栈没有

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/calibration-dark.svg">
  <img alt="L1 assumes a self-healing the live stack does not have" src="docs/figures/calibration.svg" width="900">
</picture>

浅点是 **L1 的假设**，深点是**真栈实测**（横线是实测值的 95% Wilson 区间）：

| 故障族 | L1 假设 | 真栈实测 | 判定 |
|---|---|---|---|
| `nav_timeout` | 0.665 | **1.000** | 排除 L1 |
| `identity_mismatch` | 0.346 | **0.000** | 排除 L1 |
| `low_confidence` | 0.500 | **0.000** | 排除 L1 |
| `user_cancel` | 1.000 | **0.000** | 排除 L1 |
| `tool_missing` | 1.000 | **1.000** | 一致 |

**四个方向一致：L1 假设了真栈没有的自愈能力。** 人脸不匹配在 L1 里三次有一次会好，
真栈上一次都没有；边缘检测在 L1 里重拍一次有一半概率修好，真栈拍一百次还是那样；
取消在 L1 里会以「取消」收场，真栈**确实停住了运动**，但把它记成「抓取失败」。
照 L1 训出来的策略会等一个永远不来的重试。

另外三族（`tool_drop` / `no_progress` / `grasp_failure`）**这栈造不出故障** —— 感知桩不观察世界、没有东西会放下手里的
工具、没人查交接区、仿真臂不会抓空。探针会说明缺的是哪个机制，而不是报一句「场景没布置」。
这三族已经改成机器人自己的行为了：机械臂会抓空一次、会半路掉工具，任务在交接区被占时
第四族 `visual_occlusion` 要的是「换个视角」，而换视角要底盘真的挪动 ——
底盘现在挪得动了（见「已知限制」）：检测器读深度点云，工具自己的像素在不在云里说了算，
视野里没有工具就是低置信度，换个位置再看就有了。

### 线缆故障：丢包要么让命令变慢，要么把它拿走

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/wire_faults-dark.svg">
  <img alt="A lossy link either costs time or takes the command away" src="docs/figures/wire_faults.svg" width="900">
</picture>

同一条导航命令，健康链路上跑一次、故障链路上跑一次（`tc netem` 真的注进去，
实验整个跑在 user+network 命名空间里，所以丢包影响不到机器上别的东西）：

| 场景 | 故障 | 健康 | 带故障 | 链路自己说 |
|---|---|---|---|---|
| `duplicated_packets` | 20% 重复 | 2.15s | 2.07s | 丢 0 个包 |
| `slow_ack` | 400±120ms 延迟 | 2.25s | 3.67s | 丢 0 个包 |
| `dropped_result` | 30% 丢包 | 2.17s | 2.17s | **丢 230 个包** |
| `bursty_loss` | 30% 丢包 / 50% 相关 | 2.15s | 2.06s | **丢 74 个包** |
| `severe` | 60% 丢包 / 50% 相关 / 200ms | 2.20s | **42.80s** | **丢 10092 个包** |
| `blackout` | 95% 丢包 / 50% 相关 | 2.24s | **没回来（30s 超时）** | **丢 1303 个包** |

六套场景 × 十二条判据全过。最要紧的两条：60% 丢包时命令**仍然完成**，只是慢了
将近二十倍（DDS 把丢的包重传掉了 —— 同一个场景另一次跑是超时收场，60% 正好卡在传输层
absorb 得住的边上）；95% 丢包时命令**以 `unknown` 收场**，不是 `failed`，账本挡住后面
所有派发直到人工认领 —— **fail-closed 那条契约第一次被真正走到**。

### 回执指标：两条路径同一套定义

| 路径 | 调用次数 | 不确定结果 | 时延 p50 | 重复效应 |
|---|---|---|---|---|
| L1（轨迹） | 4205 | 0.0% | 不适用 | 不适用 |
| L1（脚本专家） | 4691 | 0.0% | 不适用 | 不适用 |
| **L2（真栈三十次任务）** | **30** | **0.0%** | **10017 ms** | **0.0%** |

L1 路径测不出时延和重复效应，是因为它根本没有：一条轨迹没人给它计时，也没有账本可挖。
那两项写「不适用 + 原因」，不写 0 —— 写 0 就是假装测过。

### 回执给闭环带来八十个百分点

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/conditions-dark.svg">
  <img alt="The receipt is worth eighty points to the closed loop" src="docs/figures/conditions.svg" width="900">
</picture>

同一个规则策略、30 条 L1 轨迹、四种闭环配置，**只差一个变量**：

| 配置 | 隔离的变量 | 任务成功率 | 平均轮数 | 失败原因 |
|---|---|---|---|---|
| `loop_no_receipts` | （什么都不给） | **3.3%** | 31.1 | 96.7% 撞轮数预算 |
| `loop_receipts` | 回执 | **83.3%** | 10.7 | — |
| `loop_receipts_fresh` | + 快照新鲜度门 | 83.3% | 10.7 | — |
| `loop_receipts_recovery` | + 显式恢复 | 83.3% | 10.7 | — |

后三行一模一样，这是**诚实的结论而不是 bug**：规则策略根本不看快照新鲜度，也不写恢复动作，
所以这两道门对它没有价值。**要让它们显出价值，得有一个会看快照、会自己恢复的策略** —— 也就是
那六条还没训的臂。

### 真栈截图

<img alt="the robot's camera in the lab workcell" src="docs/figures/stack_camera.png" width="480">

机器人的 D435 在工位里看到的样子（真栈截图，`scripts/snapshot_camera.py`）。

---

## 三条工作线

仓库里有三条并行的工作线，各自都用过 "Phase N"。**前缀是它们的区别**：

| 前缀 | 线 | 目录 | 干什么 |
|---|---|---|---|
| **R** | 机器人本体 | `src/robot_collab_*` | 传感器、机械臂、导航、仿真、真机 |
| **PT** | 后训练 | `agent_env/` + `training/` | L1 仿真环境、奖励、信用分配、SFT/DPO/PPO/OPD |
| **O** | OpenRUA 吸收 | `agent_harness/` | 吸收 `Open-RUA/uni-robot-agent` 的工程纪律：契约、可靠运行时、执行证据 |

**OpenRUA 上游没有任何训练代码** —— 它是 agent 编排框架，不是 RL 框架。它的 Phase 7
叫「训练集成」，意思是**让已有的训练产出可被信任的数字**，不是「开始训练」。

完整地图：[`docs/specs/README.md`](docs/specs/README.md)（每阶段产出了什么、还剩什么）
和 [`docs/roadmap.md`](docs/roadmap.md)（三条线的总览）。

---

## 总体架构

```mermaid
flowchart TB
  operator["Operator<br/>ASR / Face / Gesture"] --> hri["HRI Layer<br/>voice_gateway_node"]
  hri --> agent["Agent Supervisor<br/>agent_gateway_node"]

  camera["RGB-D Camera"] --> yolo["Tool Perception<br/>YOLOv8"]
  camera --> face["Identity Perception<br/>Face Auth"]
  camera --> gesture["Gesture Perception<br/>OpenPose"]
  imu["Camera + IMU"] --> vins["VIO / SLAM Input<br/>VINS-Mono"]

  yolo --> mission["Mission State Machine<br/>mission_state_machine"]
  face --> mission
  agent --> mission

  mission --> nav_skill["Mobile Base Skill<br/>nav_skill_server"]
  vins --> nav_stack["Localization / SLAM<br/>/slam/vins_pose"]
  nav_stack --> nav_skill
  nav_skill --> base["Mobile Robot Base<br/>Nav2 / chassis controller"]

  mission --> arm_skill["Manipulator Skill<br/>arm_skill_server"]
  gesture --> arm_cmd["/arm/control_command<br/>start / pause / stop"]
  arm_cmd --> arm_skill
  arm_skill --> arm["Manipulator + Gripper<br/>仿真执行器"]

  mission --> events["/mission/events"]
  events --> hri
```

系统不是让一个节点直接控制所有硬件，而是按职责拆开：Agent 只做任务决策和技能选择；
状态机负责可靠执行；移动小车和机械臂各自有独立的 Action Server；感知模块通过
Topic/Action 把事实发布给执行层。替换真实底盘、机械臂 SDK、摄像头或规划器时，
不需要推倒整个系统。

## 分层职责

| 层级 | 负责什么 | 对应模块 | 关键 ROS 2 接口 |
| --- | --- | --- | --- |
| Agent 总控层 | 解析任务、选择技能、做安全/权限判断、决定是否重试或中止 | `robot_collab_agent`, `agent_harness`, `skills` | `/agent/command_text`, `/system/query_state`, `/mission/deliver_tool` |
| 任务编排层 | 串联完整流程，管理状态、反馈、异常回退 | `robot_collab_core` | `/mission/deliver_tool`, `/mission/events` |
| 移动小车层 | 定位、导航、到达工具区和工作站 | `robot_collab_navigation`, `robot_collab_slam` | `/skills/navigate_to_station`, `/slam/vins_pose` |
| 机械臂层 | 抓取、抬升、转移、放置、递送确认、暂停/恢复/急停 | `robot_collab_manipulation` | `/skills/pick_and_place`, `/arm/control_command` |
| 感知层 | 工具检测、操作者身份验证、手势识别 | `robot_collab_perception` | `/perception/tool_detections`, `/skills/verify_operator`, `/hri/gesture_command` |
| 人机交互层 | ASR 输入、TTS 播报、任务状态反馈 | `robot_collab_hri` | `/hri/asr_text`, `/hri/tts_text`, `/mission/events` |
| 接口层 | 统一 Action/Service/Message 定义 | `robot_collab_interfaces` | `DeliverTool`, `NavigateToStation`, `PickAndPlace`, `VerifyOperator` |
| 仿真层 | Gazebo world、官方机器人模型、传感器 description | `robot_collab_sim` | `workshop.world`, `collab_mobile_base.urdf.xacro` |
| Bringup 层 | 启动文件、参数、站点配置 | `robot_collab_bringup` | `demo_sim.launch.py`, `gazebo_nav_vins_demo.launch.py` |

## 移动小车负责什么

移动小车子系统只关心「机器人底盘如何可靠到达某个站点」，不负责机械臂怎么抓，也不负责理解用户意图。

```mermaid
flowchart LR
  vins["VINS-Mono / camera+IMU"] --> pose["/slam/vins_pose"]
  pose --> nav["nav_skill_server"]
  station["station registry<br/>pickup / delivery / recovery"] --> nav
  mission["mission_state_machine"] --> nav
  nav --> nav2["Nav2 NavigateToPose<br/>或 simulation adapter"]
  nav2 --> base["mobile base controller"]
```

| 模块 | 职责 |
| --- | --- |
| `vins_mono_bridge_node` | 接入 VINS-Mono 或 ros1_bridge 输出的视觉惯性里程计，发布 `/slam/vins_pose`。仿真阶段由 Gazebo `/odom` 顶替。 |
| `nav_skill_server` | 对上暴露 `/skills/navigate_to_station` Action，把「去 station_a」转成 Nav2 目标。`backend:=simulated`（默认）或 `nav2`。 |
| Nav2 / SLAM | 地图、定位、路径规划、避障、底盘控制。**Scan matching 已关闭**，用 odometry 建图。 |
| station config | `src/robot_collab_bringup/config/stations.yaml` 管理命名位置，上层不写底盘坐标。 |

完整任务里执行两段导航：先去工具存放区/工作台，抓取完成后去目标操作者工作站。

## 机械臂负责什么

机械臂子系统只关心「如何安全地抓取、移动、递送工具」，不负责底盘去哪，也不负责判断请求是否合法。

```mermaid
flowchart LR
  yolo["YOLOv8 tool pose<br/>/perception/tool_detections"] --> mission["mission_state_machine"]
  mission --> pick["/skills/pick_and_place"]
  openpose["OpenPose gesture"] --> command["/arm/control_command"]
  command --> arm_skill["arm_skill_server"]
  pick --> arm_skill
  arm_skill --> planner["仿真执行器<br/>（MoveIt2 / 厂商 SDK 待接）"]
  planner --> arm["arm + gripper"]
```

| 模块 | 职责 |
| --- | --- |
| `arm_skill_server` | 对上暴露 `/skills/pick_and_place` Action；**当前是仿真执行器**（`simulate_step_seconds`），按阶段发 feedback。 |
| `/arm/control_command` | 接收手势转来的控制命令，开始 / 暂停 / 急停。 |
| MoveIt2 / 厂商 SDK adapter | **尚未接入**。接入点就是 `arm_skill_server` 内部那段仿真执行。 |
| TF / calibration | 相机、底盘、机械臂基座、末端执行器之间的变换。真机部署前必须标定。 |

手势控制直接影响机械臂安全状态：

| 手势 | 识别结果 | 机械臂命令 | 行为 |
| --- | --- | --- | --- |
| 握拳 | `fist` | `arm_pause` | 暂停动作，保留任务上下文 |
| 张开手掌 | `palm` | `system_stop` | 停止当前任务，进入安全状态 |
| 竖起大拇指 | `thumb_up` | `arm_start` | 启动或恢复 |

> **安全边界**：这里的 stop 是「软件层的运动停止请求」，不是硬件急停。急停是
> controller / 硬件层面的职责，任何 LLM 或上层 Agent 都不能替代它，也不能放宽安全
> 边界。契约里的 `system_stop` 也只被当作请求记录，没有宣称是 E-stop。

## 感知系统怎么配合

感知模块不直接「控制机器人」，而是把环境事实发布给 Agent 和 Mission。

| 感知能力 | 节点 | 输入 | 输出 | 被谁使用 |
| --- | --- | --- | --- | --- |
| 工具检测 | `tool_detector_node`（桩）/ `yolov8_tool_detector_node`（真） | RGB/RGB-D 图像 | `/perception/tool_detections` | Mission、抓取流程 |
| 人脸验证 | `face_auth_node` | operator id / 人脸特征 | `/skills/verify_operator` Action result | Mission、Agent 安全策略 |
| 手势识别 | `gesture_recognizer_node` / `openpose_gesture_node` | 相机图像 | `/hri/gesture_command`, `/arm/control_command` | HRI、机械臂 |
| VIO 定位 | `vins_mono_bridge_node` | VINS-Mono odometry（仿真期用 `/odom`） | `/slam/vins_pose` | 导航链路 |

## Agent 和 Multi-Agent 设计

当前工程把 Agent 落在 `agent_gateway_node`（一次性任务规划）和 `agent_harness/`（闭环运行时）
中。后续可以拆成多个 Agent，但每个 Agent 只通过 ROS 2 skills 调用能力，不直接碰硬件。

```mermaid
flowchart LR
  request["User request<br/>ASR / text / UI"] --> supervisor["MissionSupervisor"]
  supervisor --> safety["SafetyAgent"]
  supervisor --> perception_agent["PerceptionAgent"]
  supervisor --> navigation_agent["NavigationAgent"]
  supervisor --> manipulation_agent["ManipulationAgent"]
  supervisor --> hri_agent["HriAgent"]

  safety --> skills["ROS2 Skill Contracts"]
  perception_agent --> skills
  navigation_agent --> skills
  manipulation_agent --> skills
  hri_agent --> skills
  skills --> ros2["ROS2 Actions / Services / Topics"]
```

| Agent | 关注点 | 调用的 ROS 2 能力 |
| --- | --- | --- |
| `MissionSupervisor` | 拆解任务、排序步骤、决定继续/重试/中止 | `/mission/deliver_tool`, `/system/query_state` |
| `SafetyAgent` | 身份、手势、安全状态、急停策略 | `/skills/verify_operator`, `/arm/control_command` |
| `PerceptionAgent` | 工具、操作者、手势等感知结果解释 | `/perception/tool_detections`, `/hri/gesture_command` |
| `NavigationAgent` | 选择目标站点、恢复点、导航策略 | `/skills/navigate_to_station`, `/slam/vins_pose` |
| `ManipulationAgent` | 选择抓取/放置策略、处理夹爪状态 | `/skills/pick_and_place`, `/arm/control_command` |
| `HriAgent` | 任务确认、状态播报、澄清问题 | `/hri/asr_text`, `/hri/tts_text`, `/mission/events` |

`agent_harness/` 里已经有实现的是**闭环**那一半（O5）：`observe → decide 一个动作 →
校验 → 提交 → 等回执 → 再 observe`，带轮数/字符/墙钟预算。上面这张多 Agent 分解图
是设计意图，不是现状。

## 完整任务怎么跑

```mermaid
sequenceDiagram
  participant User as Operator
  participant HRI as HRI Gateway
  participant Agent as Agent Supervisor
  participant Mission as Mission State Machine
  participant Face as Face Auth
  participant Vision as YOLOv8 / OpenPose
  participant Base as Mobile Base Skill
  participant Arm as Manipulator Skill

  User->>HRI: 语音请求递送工具
  HRI->>Agent: /agent/command_text
  Agent->>Mission: /mission/deliver_tool
  Mission->>Face: /skills/verify_operator
  Face-->>Mission: authorized / rejected
  Mission->>Vision: 等待目标工具检测
  Vision-->>Mission: /perception/tool_detections
  Mission->>Base: navigate to pickup station
  Base-->>Mission: navigation feedback/result
  Mission->>Arm: pick tool
  Arm-->>Mission: manipulation feedback/result
  Mission->>Base: navigate to delivery station
  Base-->>Mission: navigation feedback/result
  User->>Vision: 大拇指确认或手势控制
  Vision->>Arm: /arm/control_command
  Mission->>Arm: place / handover
  Mission->>HRI: /mission/events
  HRI->>User: TTS 播报完成状态
```

异常回退：

- **人脸验证失败**：Mission 拒绝任务，HRI 播报无权限。
- **工具检测失败**：Mission 请求重新检测或进入人工确认。
- **导航失败**：重试导航或进入恢复点。
- **抓取失败**：重新规划抓取，重试耗尽后终止。
- **检测到张开手掌**：立即发布 `system_stop`，机械臂与状态机进入安全状态。

这些规则覆盖的是**预期内**的异常组合。没写规则的情况（组合故障、转运掉件、
操作者离岗）正是后训练要学的部分，见 [后训练](#后训练从规则恢复到可训练策略)。

## ROS 2 接口速查

| 类型 | 名称 | 谁提供 | 谁调用/订阅 |
| --- | --- | --- | --- |
| Action | `/mission/deliver_tool` | `mission_state_machine` | `agent_gateway_node`, external planner |
| Action | `/skills/verify_operator` | `face_auth_node` | `mission_state_machine`, SafetyAgent |
| Action | `/skills/navigate_to_station` | `nav_skill_server` | `mission_state_machine`, NavigationAgent |
| Action | `/skills/pick_and_place` | `arm_skill_server` | `mission_state_machine`, ManipulationAgent |
| Service | `/system/query_state` | `mission_state_machine` | Agent harness, 监控工具 |
| Topic | `/perception/tool_detections` | `tool_detector_node` / `yolov8_tool_detector_node` | `mission_state_machine`, PerceptionAgent |
| Topic | `/hri/asr_text` | ASR adapter / 操作台 | `voice_gateway_node` |
| Topic | `/agent/command_text` | `voice_gateway_node` | `agent_gateway_node` |
| Topic | `/hri/tts_text` | `voice_gateway_node`, `agent_gateway_node` | TTS adapter |
| Topic | `/hri/gesture_command` | `gesture_recognizer_node` / `openpose_gesture_node` | HRI, Agent |
| Topic | `/arm/control_command` | 手势节点 | `arm_skill_server` |
| Topic | `/slam/vins_pose` | `vins_mono_bridge_node` | 定位链路 |
| Topic | `/mission/events` | `mission_state_machine` | HRI, 监控, Agent |

---

## 工程结构

```text
src/
  robot_collab_interfaces/    # msg / srv / action 定义
  robot_collab_core/          # mission state machine
  robot_collab_agent/         # Agent Gateway: intent -> ROS 2 actions
  robot_collab_navigation/    # 站点导航 adapter（simulated / nav2）
  robot_collab_manipulation/  # 机械臂 action server（仿真执行器）
  robot_collab_perception/    # YOLOv8 / OpenPose / 人脸 / 工具检测
  robot_collab_slam/          # VINS-Mono bridge
  robot_collab_hri/           # ASR/TTS/手势网关
  robot_collab_sim/           # Gazebo world / 官方机器人模型 / 传感器 / 校准场景道具
  robot_collab_bringup/       # launch 文件与共享配置（含 stations.yaml）

agent_harness/                # 运行时：契约 / 每资源调度 / 账本 / Agent 闭环
  contracts/                  #   ActionRequest, ExecutionReceipt, 能力注册表, 单位与坐标系
  runtime/                    #   调度器, ToolClient, SQLite 账本, ROS 后端, 快照
  runtime/concurrency.py      #   每资源锁 + 不 spin 的等待（O3.1）
  runtime/wire_faults.py      #   netem 规则 + 线缆故障下的三条不变量
  agent/                      #   ClosedLoop, 预算, Scripted/Stub/Human 策略
  scripts/                    #   ros_tool_executor.py, robot_control.py, 规划器

agent_env/                    # L1 环境层 + L2 适配 + 校准
  l1_sim.py                   #   文本级闭环模拟器（13 个细粒度动作、9 类故障）
  l2_gazebo.py                #   实时 ROS 2 栈装进同一个 reset()/step()
  calibration*.py             #   L1 参考值、测量方案、执行器

training/                     # 后训练栈
  chat_format.py              #   唯一的 prompt 面（数据/训练/评测共用）
  rewards/ trainers/          #   复合奖励 + GAE 信用分配 + PPO/OPD 损失
  evaluate.py evaluate_l2.py  #   评测（L1 轨迹 / L2 实时栈）
  report.py                   #   docs/results.md 的生成器
  memory.py                   #   显存账 + 启动预检
  configs/                    #   每个 stage 一个 YAML + experiment_matrix.yaml

benchmarks/                   # 冻结的 400 条故障注入 benchmark + 校准清单
results/                      # 已发布数字的证据（评测产物 + 运行记录）
tests/                        # agent_env + training 的 pytest 用例
skills/                       # 每个能力的 schema + examples
scripts/                      # 仿真、构建、校准场景、冒烟测试
docs/
  roadmap.md                  # 三条线的总览
  specs/                      # 每条线的阶段规格与任务（OpenRUA 线为 O0–O7）
  specs/wire-faults.md        # 线缆故障注入的验收判据（先于工具写）
  openrua_audit/              # 双仓审计、契约、运行时、SLAM、Gazebo 踩坑记录
third_party/                  # vendored 源码快照（不参与 colcon 构建）
```

## 测试

```bash
bash scripts/check_all.sh          # 整个本地门禁：ruff + 两套测试 + 文档 + 脚本语法
bash scripts/check_all.sh --ros    # 再加上需要 ROS 2 的那部分
```

它跑的和 CI 完全一样，所以"本地绿"和"CI 绿"是一回事。分开跑也行：

```bash
python -m pytest                 # 525 passed, 3 skipped（agent_env + training）
python -m pytest agent_harness/tests   # 86 passed（运行时：契约、调度、并发、中断、线缆故障）
python -m pytest agent_harness/tests/test_concurrency_ros.py  # 需要 ROS 2
colcon build --base-paths src && colcon test   # ROS 2 包的自身测试
```

CI 跑同样的几块，外加 `python -m training.report --verify docs/results.md`——
**`docs/results.md` 里手写的数字改错了会直接让 CI 失败**。文档里的相对链接和
阶段编号横幅也有测试守着，链接指向不存在的文件会当场失败。

## 本地质量门

| 检查 | 工具 | 为什么 |
|---|---|---|
| 代码风格与静态错误 | `ruff` | 快，且能自动修 |
| 单元测试 | `pytest`（两套 + ROS 那套） | 主套件覆盖算法与数据管线，harness 套件覆盖运行时契约 |
| 发布数字与产物一致 | `training.report --verify` | 手改报告里的数字会被抓住 |
| 文档链接与编号横幅 | `tests/test_docs_links.py` | 交叉引用多了以后，链接腐烂是隐形的 |
| 脚本语法 | `bash -n` | CRLF 和引号错误在跑之前就暴露 |

---

## 后训练：从规则恢复到可训练策略

上面这套系统在标准化工作站里跑得稳，问题出在异常：Nav2 超时、工具被遮挡、抓取滑脱、
转运途中掉件、操作者不在工位。每种异常都可以写一条 recovery rule，但组合数增长比
覆盖率快。

`agent_env/` 把高层决策抽象成闭环 Environment，`training/` 在它上面做后训练：
SFT → DPO → Step-Level PPO → On-Policy Distillation。

```bash
# 冻结的 400 条故障注入 benchmark 必须与生成器一致
python -m training.data.build_benchmark --check

# 两个参照策略，不需要 GPU
python -m training.evaluate --policy rules  --label rule_baseline --markdown
python -m training.evaluate --policy expert --label expert_oracle
```

已实测的参照点（400 条固定故障注入 benchmark，**L1 仿真，非物理机器人**）：

| 策略 | recovery success | task success | premature stop | 停滞率 |
| --- | --- | --- | --- | --- |
| 规则基线（部署系统重建） | 76.1% | 63.0% | 21.5% | 9.5% |
| 脚本专家（每类故障都有规则） | 100% | 84.5% | 0% | 0% |

差的这 24 个点**不是弥散的**：规则基线的 86 次 premature stop 全部落在 `tool_drop`
（48 次）和 `no_progress`（38 次）两类——就是部署系统缺的那两条规则。导航超时、
遮挡、低置信、抓取失败无论单发还是组合都是 100% 恢复。这就是后训练要补的两个具体缺口。

数字的出处与门槛：

| 文档 | 内容 |
| --- | --- |
| [docs/results.md](docs/results.md) | 实验矩阵、实测值、**L2 校准状态声明**（当前 9/9 族有真栈测量，其中 4 族推翻 L1；所以表里的数字一律标注 "仅 L1"） |
| [training/README.md](training/README.md) | 训练栈工程说明：模块、命令、奖励预设、评测口径 |
| [docs/post_training.md](docs/post_training.md) | 设计取舍（为什么 Skill-level、为什么 process reward ≠ credit assignment、为什么 OPD → PPO）+ **显存预算** |
| [agent_env/README.md](agent_env/README.md) | 闭环环境层：协议、故障注入、L1 模拟器、脚本专家 |

数字的可信度靠三件事保证，不靠自觉：

1. **没有运行记录的臂显示 `unverified`，不是数字。** 运行记录对活的 prompt 面和 action
   schema 取哈希，prompt 一改，旧数字自动失效。
2. **回写 `docs/results.md` 时如果会丢掉已发布的数值，直接拒绝**，不静默覆盖。
3. **声明物理结论的字段会被生成器拒绝**——没有 L2/L3 的列，就没有 L2/L3 的谎。

模型训练的四个阶段脚本已写好并有 CPU 侧单测，但**尚未在 GPU 上执行**。显存预算
（含两处必须改的配置）见 [`docs/post_training.md`](docs/post_training.md) §15。

## L1↔L2 校准

L1 的故障参数是**配置出来的，不是测出来的**。`default_params` 说导航会超时
`timeouts_before_success` 次、低置信重拍有 0.5 的概率修好、人脸不匹配 35% 是抖动。
live stack 是否如此是经验问题，没回答之前这些数都是假设。

现在是**可被推翻的写法**：

```bash
python -m agent_env.scripts.calibrate_l2 --plan   # 每族要观察什么
python -m agent_env.scripts.calibrate_l2 --l1     # L1 的预测值，以及它从哪来
python -m agent_env.scripts.run_calibration --plan # 会在实时栈上跑什么
```

| 环节 | 状态 |
|---|---|
| L1 参考值（从 `default_params` 抽样推导，非手写） | 完成 |
| 每族的测量方案与「什么算成功」 | 完成 |
| L2 适配器（实时栈装进 `reset()/step()`） | 完成；对真栈跑通 |
| 校准执行器 | 完成；**九族都有探针**，能测的测、测不了的说明缺哪个机制 |
| 场景道具 + 布置脚本 | 完成，已在 Gazebo 里真的摆过 |
| 实际测量 | **9/9**，其中 4 个推翻了 L1 |

**测出来的族**：

| 族 | L1 假设 | 实测 | Wilson 95% | 判定 |
|---|---|---|---|---|
| `nav_timeout` | 0.665 | 1.000 (30/30) | `[0.886, 1.000]` | 排除 L1 |
| `identity_mismatch` | 0.346 | 0.000 (0/30) | `[0.000, 0.114]` | 排除 L1 |
| `low_confidence` | 0.500 | 0.000 (0/30) | `[0.000, 0.114]` | 排除 L1 |
| `user_cancel` | 1.000 | 0.000 (0/30) | `[0.000, 0.114]` | 排除 L1 |
| `tool_missing` | 1.000 | 1.000 (30/30) | `[0.886, 1.000]` | 一致 |
| `grasp_failure` | 0.659 | 1.000 (10/10) | `[0.723, 1.000]` | 样本不足 |
| `tool_drop` | 1.000 | 1.000 (10/10) | `[0.723, 1.000]` | 样本不足 |
| `no_progress` | 1.000 | 1.000 (5/5) | `[0.566, 1.000]` | 样本不足 |
| `visual_occlusion` | 1.000 | **1.000**（10/10） | 一致 | 换视角就好了：换个位置，工具就回到视野里 |

放在一起看，结论比"L1 不准"具体：**四个不一致都指向同一件事——L1 假设了真栈
没有的自愈能力**。人脸不匹配说三次有一次会好，实际一次都没有；重新检测说有
一半概率修好，实际发什么就是什么；取消说会以"取消"收场，实际机械臂停了、任务
却记成"抓取失败"。导航是反方向的：L1 说三次有一次要重试两轮，实际 30 次全部
一轮成功。在 L1 上训出来的策略，会等一个永远不来的重试。

**测 `user_cancel` 时挖出运行时的安全缺陷**：急停和机械臂动作共用一把资源锁，
于是急停排在它要停的动作**后面**才发出去——运动早就结束了，急停停了个寂寞
（0/5）。控制指令不是动作，它现在独占自己的资源，同一把探针重测 5/5。

**一个被丢弃的结果**：早期一次运行报 `tool_missing: CALIBRATED`——L1 说 1.000、
探针测到 1.000，区间包含，于是"通过"。**这个判定被丢掉了**，因为那个探针只问了
两次 `query_state`,测的是"栈会应答",不是"缺失工具被正确上报"。**一个永远成功的
存活性探针，会匹配任何值为 1.0 的 L1 假设**，输出和"验证过的故障模型"长得一模一样。
两个探针现在都改成需要场景。

场景道具由 `scripts/calibration_scene.py` 通过 Gazebo 服务动态 spawn/delete，
**不派发任何机器人技能**，所以布置场景不会动机器人：

```bash
python3 scripts/calibration_scene.py show visual_occlusion   # 看要摆什么、摆在哪
python3 scripts/calibration_scene.py arm  visual_occlusion   # 摆上
python3 scripts/calibration_scene.py clear visual_occlusion  # 撤掉
```

另外三族这栈造不出故障，探针会说明缺的是哪个机制：感知桩不观察世界（遮挡）、
没有东西会放下手里的工具（掉件）、没人查交接区（无进展）、仿真臂不会抓空（抓取失败）。
其中掉件、无进展、抓取失败已经改成机器人自己的行为，遮挡还差一个「底盘真的挪动」。

---

## Third-Party Source

第三方源码作为 vendored snapshot 放在 `third_party/`，不是子模块。许可证与来源见
[THIRD_PARTY.md](THIRD_PARTY.md)。

| Component | Path | Role |
| --- | --- | --- |
| Ultralytics YOLO | `third_party/ultralytics` | YOLOv8 工具检测 |
| VINS-Mono | `third_party/VINS-Mono` | 视觉惯性 SLAM/VIO |
| OpenPose | `third_party/openpose` | 手部关键点与手势控制 |

## 实验目标

以下都是**目标值，不是实测值**：

- 典型工具递送任务闭环耗时：2–3 分钟
- 相比人工跨区域取物预计节省：40%–60%
- 结构化工作站中工具识别与抓取目标成功率：85%–90%
- 导航/抓取等长耗时动作通过 ROS 2 Action feedback 持续监控，降低模块阻塞风险

## Roadmap

已完成：

- [x] ROS 2 接口、节点和 bringup 工程骨架
- [x] Agent Supervisor / Agent Gateway / skill harness
- [x] YOLOv8 工具检测 adapter（默认桩，可切真推理）
- [x] OpenPose 手势识别 adapter
- [x] 人脸验证 Action server
- [x] VINS-Mono ROS 2 bridge
- [x] 机械臂 start / pause / stop 手势控制
- [x] 闭环 Agent Environment + 9 类故障注入 + 脚本专家 (`agent_env/`)
- [x] 后训练栈：SFT / DPO / Step-Level PPO / OPD 与分桶评测 (`training/`)
- [x] 冻结 400 条故障注入 benchmark 与训练/评测 split 隔离检查
- [x] 契约 v1.2 + 每资源运行时 + SQLite 账本 + 失败关闭（O1–O3）
- [x] 观测快照与能力发现（O4）、Agent 闭环（O5）
- [x] 评测对齐：L1 回执、Wilson 区间、回执指标、等预算消融（O6）
- [x] 训练集成：溯源、运行记录、生成式 results、奖励作弊审计（O7）
- [x] Gazebo 车间：官方 KUKA/FANUC/Dobot、D435 + VLP-16、SLAM + Nav2 导航打通
- [x] L2 适配器 + 实时栈评测 + 校准执行器 + 场景道具
- [x] 线缆故障注入工具与三条不变量（netem + ledger 审计）
- [x] 校准真跑：**九族有实测**，其中四族推翻了 L1 的假设；掉件/无进展/抓取失败/视觉遮挡四族是靠改机器人自己的节点才测得出来的
- [x] 端点覆盖测试：每个 action server 必须在 schema 里有对应能力（这条本来能提前抓到 `pick_and_place` 的缺失）
- [x] **headless 真栈冒烟进 CI**：`gzserver` 无窗口起栈 + 派发一次真实递送
- [x] 依赖声明检查：`$(find X)` / `FindPackageShare` / ROS import 引用的包必须在 `package.xml` 里（抓到两个没声明的传感器包）
- [x] **七个具名基线**（Phase 6 要求）：`rules` / `expert` / `planner_once` + 四个只差一项的闭环配置。实测：回执给闭环带来 **+80 个百分点**的任务成功率（3.3% → 83.3%）
- [x] **模型被中断**（Phase 5 最后一条验收）：中断是一等结果——episode 结束为 `interrupted`、成功性**未知而非失败**、**物理作业不被取消**、报告写明还有多少命令在跑。等回执改成可中断，否则一条 30 秒的命令会把已死的 episode 拖住 30 秒
- [x] **线缆故障注入真跑**（判据 12 条，六套场景）：整个实验在 user+network 命名空间里跑，免 sudo。95% 丢包下命令以 `unknown` 收场（不是 `failed`）、账本挡住后续派发直到人工认领 —— 12 条全过
- [x] **校准探针和线缆故障实验进 CI**：探针坏了、或者故障压根没注进去，现在会让构建变红，而不是像从前那样安静地报"没测成"
- [x] **gz-sim 移植跑通**：实验室 + 车间两个场景，物理引擎、窗口、底盘驱动、位姿真值、点云坐标系全对；整条任务在 gz-sim 上跑通（见 `docs/gz_sim_port.md`）

待做：

- [ ] **闭环闭上（下一条主线）**：物理结果的 verifier → 观测进决策 → 预算内重规划 → 经验证过的恢复记忆 → episode 级记录。路线和验收门在 [`docs/plans/CLOSED_LOOP_AGENT_RESEARCH_MASTER_PLAN.md`](docs/plans/CLOSED_LOOP_AGENT_RESEARCH_MASTER_PLAN.md)；第一个里程碑是个只有 yes/no 答案的 spike：**夹爪在仿真里能不能真的夹住工具**（底盘上那六个关节现在是 `type="fixed"`）
- [ ] **在 GPU 上跑完六条实验臂**并填满 `docs/results.md`（显存预算见 post_training.md §15）
- [x] **让 `visual_occlusion` 这族能测**：检测器读深度点云，工具被挡住就是低置信度，换个位置看就恢复；底盘也真的挪得动了（见「已知限制」）
- [ ] CI 里再往前一步：驱动 Nav2（现在只到"图起来 + 一条计划派发 + 一次校准探针 + 一次线缆故障"）
- [ ] 接入真实 MoveIt2 或厂商机械臂 SDK（替换 `arm_skill_server` 的仿真执行器）
- [ ] 完成 RGB-D 工具位姿估计和 camera-base-arm TF 标定
- [ ] 录制 rosbag 数据集做感知/调度回归测试
- [ ] 真机验证（需要单独授权，且必须先完成上面的标定与急停链路）

## License

Root project code is released under MIT. Third-party source directories keep their original licenses.

</details>
