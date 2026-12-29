# 从观测到控制回执

`agent_harness.manipulation.session.Session` 把已有的闭环接到同步传感器流。一次会话只处理一个自然语言指令，控制帧和模型轮数分别计数。外部驱动负责相机标定、执行器映射、原生终止判定和评测记录。参见[独立评测仓库](https://github.com/terrense/rua-crossbench)。

## 接入

使用 `requirements-core.txt` 和项目固定的本地视觉编码器。设置 `RUA_CLIP_DIR`、`RUA_MODEL_URL`、`RUA_MODEL_NAME` 和一个新的 `RUA_RUN_DIR`。模型服务应支持本机 HTTP、Chat Completions 的 JSON Schema 约束和 token 计数。先按设备的公开几何信息调用 `rig.configure` 或 `rig.configure_public`，然后在同一个执行上下文内运行会话。

```python
from agent_harness.manipulation.session import Session

def drive(instruction, read_frame, apply_control, horizon):
    agent = Session(instruction, horizon=horizon, turns=6)
    try:
        for _ in range(horizon):
            command = agent.step(read_frame())
            if command is None:
                break
            if apply_control(command):  # Driver signals native termination.
                break
    finally:
        agent.close()
```

每个输入帧包含工作平面坐标系下的 `pos`（米）、`quat`（xyzw）、`opening`（实测指垫间距，米）和 `images`（主视角、腕相机两张校正后的 RGB 图）。每次输出一个归一化 7 维 OSC 指令。前六维为位移与旋转增量，最后一维正数闭合、负数张开、零保持。驱动必须等待新反馈再调用下一步。请勿给策略传入任务编号、目标真值、原生判分或未来状态。

会话沿用语言解析、视觉定位、候选生成、反事实比较、工具调度、执行账本与恢复记忆。后端线程在等待新观测时会暂停。动作选择后，机械臂使用逐帧反馈执行技能。模型推理、动作、测量和回执写入会话专属的 `events.jsonl`，工具账本另存为 SQLite。若外部环境在动作中途终止，已经发出的控制量可以多于已确认回执覆盖的步数。

## 抓取信号如何解释

* 接近末段将平移增益从 36 平滑降至 18，保留原有水平 5 mm、垂直 6 mm、旋转 0.06 rad 的连续两帧验收条件。相同的指令在不同执行器上可能产生不同的实际位移。
* 闭合与张开阶段按帧记录实际开度和阶段步数。跟踪停滞可能源于接触或受阻。张开目标表示最低净空，跟踪器的 2 mm 容差不改变技能的 70 mm 验收条件。
* 抬升、放置途中，以及已发闭合指令且起始开度处于持物区间的移动，都检查新一帧的夹爪间距。四舍五入至毫米后，间距 ≤5 或 ≥70 会中断动作，并保留首次矛盾读数。单帧异常可能误停，尚无力传感或物理接触证明。
* `reached` 表示技能通过运动验收。视觉证据、夹爪间距与任务完成分开记录。闭环必须再读图像并检查目标，严禁把局部运动验收当成任务得分。

## 深度和恢复

驱动可以在最终的观测字典中添加与主相机 RGB 逐像素对齐的 `depth_m`，类型为 256×256 的 float32，单位为米。数值表示沿相机光轴的距离，无回波填 0。欧氏射线长度须由驱动先换算。深度只用于生成视觉候选，所有抓点仍需通过工作空间与控制预算检查。

这个估计器寻找桌面附近可见、紧凑且有支撑的平顶物体，短边需在 12–70 mm 内。中心缺测、边缘裁切、明显遮挡或与机械手重叠时会丢弃候选。弱双目证据可以由深度补充，可靠双目结果与已有边缘夹取继续保留。斜面、透明物、架高支撑面和快速移动目标仍可能估计失败。

* 下降阶段到达默认时限时，若误差连续三次各减少至少 0.3 mm（位姿综合误差），允许继续至多一个同样长的阶段。横向转运的位姿综合误差在 30 mm 以内且持续收敛时，最多额外允许 12 步。每步检查停滞和剩余总预算，保留闭爪与抬升所需的最低步数。
* 有可达抓点时，若连续两次同向探查且夹爪始终张开、上一次移动已到位，下一轮临时移除相同移动。当最近两次都为空爪探查时，同时排除预计回到最近两个实测位置 10 mm 范围内的移动。若没有可行抓点或正在带载，允许返回。动作菜单保留至少两个选项。
* 有目的地、可行的放置动作、外观匹配支持持物且开度在持物区间时，屏蔽直接张爪。即使轮廓检测意见相反也先保留负载，保持原有的证据等级。模型可继续检查，或选择带位置验收的放置动作。若外观明确不匹配或为独立开爪操作，仍由模型判断。
* 默认保留原始抬升速度。实验选项 \`Session(..., ramped_lift=True)\` 或 \`Arm(ramped_lift=True)\` 在抬升起步时按实测高度增量限制平移指令模长。最初上限为 0.10，上升 30 mm 时为 0.25，再逐渐加速。没有新位移时，上限不会仅因时间经过而增大。抬升也只允许一次有界延期，同时要求连续三步向上运动和位姿误差收敛。缓启动可能增加耗时，不能保证避免滑脱。
* 回执字段 \`lift_z_gap_mm\` 按顺序保留闭合结束与随后最多 24 帧的工作面相对高度和开度，两个量都以毫米计。事件文件对传感器与决策线程的整行写入加锁，避免同一时刻的回执相互覆盖。

本地推理服务必须直接返回结构化输出、模型标识和用量，重定向、截断或异常响应会使该次会话失败。外部环境先结束且没有返回最后一帧时，记录 `motion_unverified`，不补发控制量。

参见[反馈模块的来源、许可和边界](SYSTEM1_SOURCES.md)。本实现参考 [OpenRUA 的分阶段检查](https://github.com/terminalworld/OpenRUA/blob/85c0673a4c546c52958339149e69e06cccf6f9ea/openrua/sandbox/workspace/docs/40-patterns.md) 和 [Uni 的开度跟踪](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/tools/gripper/opening.py)。仅开度跟踪器接入了当前夹爪环路，位姿跟踪器保留为独立工具。
