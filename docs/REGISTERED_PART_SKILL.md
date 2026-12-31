# 从可见表面到受约束的夹持

后续的[持续跟踪、夹爪证据与接触技能](SKILL_CONTINUITY.md)说明了如何跨帧保留只读观测、处理持物冲突，以及在同一坐标系中生成和复核多种接触动作。

[返回 System1 和 Harness 概览](SYSTEM1_HARNESS.md)

这条路径处理已配准正视深度图里的局部凸起。它适用于机器人需要夹住某个部位、又不应默认把支撑物一起提起的情形。没有深度时继续使用原有 RGB 和双视角路径。控制器不读取任务 ID、参考答案、人工框或评测器状态。

## 看了哪些上游代码，采用了什么

| 源码或技能说明 | 上游做法 | 本库实现与边界 |
|---|---|---|
| OpenRUA [px2world](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/tools/perception/px2world.py#L57-L125) 和 [操作模式](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/docs/40-patterns.md#L5-L35) | 区分图像深度和世界坐标，用标定做反投影，分段接近并在近场复测 | 保留适配器标定。测量像素、可见材料和较低的工具中心点分别记录。下降与闭合前用新传感器样本检查。当前仍依赖适配器提供已配准的光轴深度，回投影检查本身不能证明外参正确 |
| Uni Robot Agent [几何工具](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/tools/scene/geometry.py#L10-L91) 和 [夹指接触计算](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/resources/skills/general/gripper/grasp-geometry/references/contact-calculation.md#L82-L147) | 用有效点与分布衡量局部几何可信度。在夹爪局部坐标中比较材料、指垫与支撑间隙 | 将点云旋转到夹爪坐标，检查长轴中央的实心带、两侧下降和合拢扫掠，再按实际腕角及位置计算剩余裕度。这里使用现有平行夹爪的近似包络，没有完整手指网格或力传感器 |
| RPent [局部前景](https://github.com/RLinf/RPent/blob/07dfbf8c77dfbea2224deb866eeb8e6ff462b505/components/tools/rgbd/geometry/depth_foreground.py#L50-L190) 和 [几何请求](https://github.com/RLinf/RPent/blob/07dfbf8c77dfbea2224deb866eeb8e6ff462b505/components/tools/rgbd/geometry/geometry_tool.py#L645-L713) | 先估计局部支撑，再提取前景，按测量量分别返回证据和缺项 | 在机器人坐标中查找多个连通平面，保留有符号高度、邻域与误差。每层上方独立找部件。无法得到夹持许可时，仍可返回可读的高度、盲区或冲突原因 |

上游方法是本次设计的参考。新增代码按 RUA 的坐标、动作协议与控制时钟独立实现，未引入上述项目的运行时依赖或按任务编写的技能库。

## 为什么点数增加仍可能没有抓点

旧的稀疏运动点用于查询和跟踪提示。旧的非平顶抓点生成器另外要求整块高差合适、外圈全部靠近工作零面，并且只有一个现有 RGB 区域相配。两者没有生成关系。若将凸起与下面的板连成一整块，两者的累计高差就可能提前触发拒绝。平顶路径也会把板上方的突出物当成遮挡。

本次增加一条独立的候选生成路径。它复用同一张深度图，保留原有平顶和非平顶路径。新路径能在没有原 RGB 框时提供有位置、尺寸和来源步数的视觉区域。模型仍需判断这个部位是否对应当前目标。

## 四个坐标量

| 字段 | 定义 | 可以做什么 |
|---|---|---|
| `measurement_pixel`、`measured_xyz_mm` | 256 网格上的可见材料和经校验的机器人系三维点 | 观察与身份核对 |
| `support_z_mm` | 机器人系内实测的邻近下层支撑面 | 判断部件相对支撑面的高度和夹指余量 |
| `rise_mm` | 部件顶部减去支撑面高度 | 形状和空间关系判断 |
| `closing_xyz_mm` | 同一机器人系下独立规划的 TCP 闭夹点 | 只有当前受检的夹持动作可以使用 |

点测量工具使用 0 至 999 的归一化图像地址。支撑面可以是负高度。所有动作仍须满足原本的工作空间界限。模型不得直接将局部高度用作 TCP 的绝对高度。

## 运行路径

1. [support_surfaces.py](../agent_harness/manipulation/support_surfaces.py) 用高度分布找候选层。连通性、面积、坡度、厚度和近手排除决定哪些表面有足够证据。局部插值要求邻域围住测量点，不跨越大空洞。没有支持时保留未知。
2. [raised_contacts.py](../agent_harness/manipulation/raised_contacts.py) 对每个平面独立提取凸起。测量最小包围矩形、短轴、长轴中央的材料覆盖和独立的表面点，按方向检查两侧通道以及夹指合拢扫掠。被拒绝的区域只返回诊断，不能下发。
3. [part_skill.py](../agent_harness/manipulation/part_skill.py) 在语言匹配前补充区域。语义不清、部件同时是目的地、已持物、开度不足、姿态投影不符或观测过期都会阻止接触。原有手臂运动预算和失败记忆仍然有效。
4. [grounding.py](../agent_harness/manipulation/grounding.py) 和 [metric_policy.py](../agent_harness/manipulation/metric_policy.py) 只为这类部件提供 `pinch_N`。它固定使用实测姿态并显式指定 `lift=0`。不自动衍生提起、任意偏移、按压或把凸起当作放置面。主体匹配到部件后不得改抓背景物体。
5. [depth.py](../agent_harness/manipulation/depth.py) 与 [tracking.py](../agent_harness/manipulation/tracking.py) 在派发时按实测数据重新生成同一候选。之后逐控制步比较上一位置和首次几何，防止连续小变化累积漂移。失联、歧义或跳步会中止该轨迹。不同采样帧的候选序号没有身份含义。
6. [arm.py](../agent_harness/manipulation/arm.py) 在悬停和闭合前复核实际手腕与测量部件的剩余裕度。位置偏差可能把原本安全的手指移到相邻障碍上，因此重新检查实际路径。`part_at_hover` 与 `part_at_closure` 写入回执。对中失败建议重定位手腕，通道缺测建议补充观察。夹持动作完成也不能证明操作效果达成。

## 证据边界

当前实现按平行夹爪的固定几何计算，仅支持近水平的可见支撑与满足几何条件的凸起。深度噪声、弯曲件、遮挡、相似部件、载荷和真实夹爪顺应性仍可能影响结果。固定快照能核查坐标、拒绝条件和工具编译。跨帧身份、闭夹效果及任务得分需要新的闭环证据。实验记录单独保存在评测仓库。

针对性测试可用 `python -m pytest -q agent_harness/tests/test_support_surfaces.py agent_harness/tests/test_raised_contacts.py agent_harness/tests/test_part_skill.py` 执行。
