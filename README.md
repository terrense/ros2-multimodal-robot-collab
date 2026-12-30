# RUA · Robot Use Agent

[![RUA core](https://github.com/terrense/ros2-multimodal-robot-collab/actions/workflows/core.yml/badge.svg?branch=main)](https://github.com/terrense/ros2-multimodal-robot-collab/actions/workflows/core.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab)](requirements-core.txt)

从两路相机和机械臂自身反馈出发，让模型选择技能，依据执行回执和新观测决定是否重试。项目关注决策、工具调用、恢复记忆与验证。主线不包含仿真世界、测试题、模型权重或预录动作。

[改动与验收](docs/HARNESS_PROGRESS.md) · [OpenRUA 源码审计](docs/OPENRUA_AUDIT.md) · [Uni Robot Agent 源码审计](docs/UNI_AUDIT.md) · [RPent 工具与反馈对照](docs/RPENT_AUDIT.md) · [三方对照](docs/COMPARISON.md) · [操作接口](agent_harness/manipulation/README.md) · [CI 复盘](docs/CI_REVIEW.md) · [独立评测仓库](https://github.com/terrense/rua-crossbench/tree/main) · [旧版完整归档](https://github.com/terrense/ros2-multimodal-robot-collab/tree/archive/pre-core-20261228)

[2026-12-29 本地 LIBERO 消融记录](docs/CPU_ABLATION_20261229.md) · [独立评测记录（需仓库权限）](https://github.com/terrense/rua-crossbench/tree/main/docs/ablate32-full)

## 从图像到动作

[实时观测接口与 System 1 抓取反馈](docs/LIVE_SESSION.md) · [反馈模块的来源和许可](docs/SYSTEM1_SOURCES.md)

```mermaid
flowchart LR
    S[双 RGB 与本体测量] --> V[区域与空间估计]
    T[自然语言任务] --> P[模型抽取查询短语]
    P --> V
    V --> A[模型提出候选]
    A --> H[等时观测模型比较]
    H --> M[模型选择]
    M --> C[预算检查与控制]
    C --> O[新图像与执行回执]
    O --> E[持物与外观核对]
    E --> R[回合内恢复记忆]
    R --> A
    E --> S
```

| 能力 | 实现 | 判读 |
|---|---|---|
| 开放词汇检索 | [semantic.py](agent_harness/manipulation/semantic.py) | 本地量化 CLIP 对候选裁剪与任意短语计算相似度，分差不足返回不确定。 |
| 双视角定位 | [geometry3d.py](agent_harness/manipulation/geometry3d.py) | 已知相机和腕部外参下搜索同一可见区域。纹理、遮挡或视野不满足要求时保留单视角估计。 |
| 抓取姿态 | [geometry3d.py](agent_harness/manipulation/geometry3d.py) · [arm.py](agent_harness/manipulation/arm.py) | 对宽物体生成夹边点，对细长物体估计主轴。每个区域最多三种顶抓候选，执行时检查预算和末端误差。 |
| 持物核验 | [grounding.py](agent_harness/manipulation/grounding.py) · [recovery.py](agent_harness/manipulation/recovery.py) | 对照动作前的候选、原处变化、腕图与手下外观。匹配只能支持持物连续性，不能保证抓对了指定类别。 |

## 已有环境的离线预检

在本库根目录选择公开相机配置。将示例权重目录换成本机的已有路径。未配置 CLIP 时可省略第二条命令。

```powershell
python -B -m agent_harness.scripts.inspect_station --profile suite_table
python -B -m agent_harness.scripts.inspect_station --profile floor --weights D:/RUA/models/vision
```

检查结果包含传感器与动作约定、依赖导入、可选 CPU 后端及权重校验。工具不发控制指令。现场标定、模型推理、隔离和安全仍需独立验证。详见 [执行链路与验收证据](docs/HARNESS_PROGRESS.md)。

## 本地安装

建议单独的 Python 3.11 或 3.12 虚拟环境。下列示例在仓库根目录执行。离线测试无需 ROS、GPU、模型或云端凭据。

```bash
python -m pip install -r requirements-core.txt
python -m pytest agent_harness/tests tests -q
ruff check .
```

需要开放词汇检索时，在联网机器上将固定版本的 [CLIP ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) 下载到单独目录。指定 D 盘路径的 Windows 示例为

```powershell
python -m agent_harness.scripts.get_clip D:/RUA/models/vision
```

这一步校验三个文件的 SHA-256。运行时不会下载模型。相机和控制器由外部环境提供，适配器将 RGB 转成两张 256 × 256 的 uint8 数组，使用米和 xyzw 四元数。不要用渲染分割标签、物体坐标或判分器接触信息代替传感器。

```python
from pathlib import Path
from agent_harness.manipulation import geometry3d, rgb, rig, semantic

def inspect(raw_sensors, phrase, profile, weights):
    rig.configure(profile)
    state = rig.normalize(raw_sensors)
    visual, pictures = rgb.observe(state)
    regions = geometry3d.augment(state, visual["regions"])
    ranker = semantic.Semantic(Path(weights))
    return ranker.rank(state, regions, phrase), regions, pictures
```

实际循环中为每个安装位单独运行进程，复用只读模型，逐回合新建 Observer、执行账本、历史和记忆。模型端由 [episode.py](agent_harness/manipulation/episode.py) 连接公共消息代理。`grasp_N`、`angle1_N`、`angle2_N` 与 `release_N` 的 N 只在当前画面有效。禁止把上一次区域号当作持久身份。

### 如何审查一次动作

1. 对照本轮的区域图和候选，查看位置、姿态、夹爪开度及视觉匹配。宽物体使用 `rim_N` 和边缘备选。编号只在该帧有效。
2. 对比模型提出的两个动作与实际参与比较的动作。当前帧的视觉匹配、上一帧残留的实测闭爪位置或预算不足时的重新观测可以占用第三个比较名额。执行选择仍由模型给出，允许拒绝视觉首选。
3. 看控制回执是否到位，再用新观测复核。运送指令受阻且开度仍处于中间区间时，保留持物参照，防止下一次接近自动张爪。外观相似只能支持与原抓取区域的连续性。
4. 查看是否有本局恢复记忆写入和后续召回。未确认持物、不满足局部重试条件时，记忆条数可以为零。评测器另行检查任务终局。

本仓库的 CI 运行 Ruff 和 CPU 离线回归。它不执行 LIBERO、WSL 隔离、真实推理或实机测试。评测端必须分开记录这些结果。

## 目录与版本边界

- [agent](agent_harness/agent) 管理闭环、模型传输与中断。[contracts](agent_harness/contracts) 约束请求、能力和回执。[runtime](agent_harness/runtime) 负责资源互斥、去重和账本。
- [skills](skills) 保留公开技能契约和机器人适配示例，ROS 2 执行还需要外部消息包和机器人环境。此处的视觉回归不构成实机测试。
- [training/counterfactual.py](training/counterfactual.py) 保留上游副本校验。比较的是同一传感器前缀构造的局部模型，不能访问真实模拟器状态。
- 历史 Gazebo 工位、车间、第三方快照、训练与部署脚本保存在 [archive/pre-core-20261228](https://github.com/terrense/ros2-multimodal-robot-collab/tree/archive/pre-core-20261228)，旧提交仍能检出。默认分支精简了工作树，完整克隆仍含旧历史。只需要当前代码时可用 `git clone --depth 1 --single-branch https://github.com/terrense/ros2-multimodal-robot-collab.git`。
- 评测协议需同时锁定策略、模型、观测通道、预算与任务版本。开发调试中用过的案例不得当成未见测试。LIBERO 等官方判定与故障注入一律留在独立的 CrossBench。
