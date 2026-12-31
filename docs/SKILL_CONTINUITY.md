# 持续跟踪、夹爪证据与接触技能

System2 可以在同一帧检查材料、请求另一个视角、选择接触类型或保留判断。System1 负责把可见材料关联到短时轨迹，再按实际开度、当前腕姿和净空复核接触。几何轨迹不能替代语言角色，夹持迹象也不能说明抓对了物体。

## 一个决策周期怎样工作

1. 每个控制步由 [LoadObserver](../agent_harness/manipulation/load_evidence.py) 读入夹爪开度及来源、腕姿和可用深度。切换手臂时丢弃上一只手的历史。
2. [Session](../agent_harness/manipulation/session.py) 在决策帧调用 [part_skill.scan](../agent_harness/manipulation/part_skill.py)。运动期间每五个控制步做一次只读部件检查。只读检查没有动作参数，不能在后台发起新动作。执行中的控制器另行检查接触几何。
3. [ObjectTracks](../agent_harness/manipulation/object_tracks.py) 为普通表面和部件分别关联轨迹。局部测量仍在，抓取通道暂时消失时，保留只读观测。相机标定改变时清空轨迹。每帧区域编号只用于当帧选取。
4. [TargetGuard](../agent_harness/manipulation/target_guard.py) 将语言选择与几何轨迹核对。System2 可查看 `track`、`target_continuity`、`load_evidence`、部件尺寸、托面高度和拒绝原因。检查信息的 `measure_N` 只读取本帧。等待或移动会消耗控制步。
5. [动作菜单](../agent_harness/manipulation/grounding.py)、[工具编译](../agent_harness/manipulation/metric_policy.py) 和最终下发都执行接触限制。已识别的几何形态不能绕回宽松的默认抓取。执行前重新绑定部件，悬停、下降或合拢前根据技能再次检查。

## 跨帧身份的边界

跟踪器使用实测三维位置、宽度以及部件长度、顶面和支撑面高度。初始与最近的形状都须兼容。短间隔内位置门限为 `min(36, 5 + 2 × 间隔步数)` mm，超过 20 步时仅允许 12 mm 范围内的重新识别。两目标竞争同一轨迹或多轨迹都能解释一个目标时报告歧义。连续漏检三次会过期，部件和一般表面的最长间隔分别为 32 和 96 步。

相同目标换了图像编号仍可保持轨迹。原轨迹仍在画面中却选中另一个同名物体，或者同名目标换轨且距离上一有效位置超过 36 mm，都会要求重新观测。短时失视后需要新鲜、连续的测量来确认。近邻换轨或主动更换描述还需再次匹配并检查夹爪。明确完成释放可结束旧绑定。速度估计要求至少四个连续测量，跨度至少六步，拟合残差至多 3 mm，并限制速度范围。缺少速度时不能外推追赶。

这是局部几何关联。相似物体交叉遮挡后，系统可能需要新的视角或语义证据。RGB 单独提供的估计没有三维轨迹资格。垂直俯视缺乏高度视差时，不从轮廓推算接触高度。

## 夹爪证据怎样影响控制

| 证据 | 条件和作用 |
| --- | --- |
| `unknown` | 缺来源、短序列、视角变化不足或夹缝被遮挡。沿用原有安全检查，不能凭此宣布空手。 |
| `conflict` | 例如开度至少 70 mm 但视觉提示持物。暂停抓、按、闭合、开爪和放置，保留观察能力。 |
| `empty` | 连续六步直接测量、稳定开度、足够视差、全程可见的双指与透空夹缝，且没有相反的视觉或动作证据。仍需独立复核当前抓点。 |
| `supported` | 夹缝内深度与夹爪共同运动，并有抬升或独立视觉共动支持。禁止额外抓取和裸开爪。放置仍须通过已有检查。 |

直接测量由适配器声明 `opening_source="measured_gap"`。控制目标、图像估计、隔帧插值都不能充当实测开度。视差检查要求相对相机视线横向移动至少 16 mm。没有力传感、对象真值或任务进度输入。控制器使用的长度单位见[坐标和部件约定](REGISTERED_PART_SKILL.md)。

## 新增技能与只读形态

| 局部证据 | System2 可请求的能力 | 重要限制 |
| --- | --- | --- |
| 圆形高台与可见侧壁 | `pinch_N`，枚举多个平行夹爪朝向 | 检查中心材料、侧壁覆盖、指宽与两条下降通道，合拢后保持原位 |
| 矩形薄板 | `pinch_N`，按短轴闭合 | 需要可见的侧面和托面净空。贴桌薄片不能从下方插入 |
| 低矮圆形顶面 | `press_N`，受限竖直按压并回撤 | 必须由会话显式启用仿真按压，并明确表达按压意图。顶面高度 26 至 190 mm。按压不能当作抓取 |
| 竖直侧环或把手开口 | 只读报告 `lateral_approach_unavailable` | 通过孔观察到的背景不能转成默认抓点。当前腕部没有经过验证的横向穿入路径 |

[形态提取](../agent_harness/manipulation/contact_shapes.py) 从标定点云分割平整顶面和局部托面。圆形也可能是孔边、旋钮或盖子。几何形态不决定任务语义。部件的 `measurement_pixel` 标记可见材料，闭合和按压使用各自的工具中心坐标。相对高度仅用于几何判断。任何新的技能都不得通过移动坐标原点绕过可达范围。

## 借鉴和改动

- 沿用 OpenRUA [像素反投影](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/tools/perception/px2world.py#L57-L125) 中明确区分图像观测与世界坐标的做法。在此基础上，RUA 用带时间戳的实测点关联轨迹。
- 参考 Uni Robot Agent [接触计算](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/resources/skills/general/gripper/grasp-geometry/references/contact-calculation.md#L82-L147)，将侧壁、指垫和净空放入夹爪局部坐标中检查。夹缝视差和持物证据是本项目实现。
- 参考 RPent [局部前景提取](https://github.com/RLinf/RPent/blob/07dfbf8c77dfbea2224deb866eeb8e6ff462b505/components/tools/rgbd/geometry/depth_foreground.py#L50-L190)，先估计局部支撑再识别前景。将可连续观察的部件和能执行的技能分开返回。

这些模块使用本项目的传感器和控制器接口。没有引入三个上游项目的运行时依赖。状态机、跟踪阈值与合成测试属于本地实现。可用以下命令独立运行相关测试。

```sh
python -B -m pytest -q agent_harness/tests/test_object_tracks.py agent_harness/tests/test_target_guard.py agent_harness/tests/test_load_evidence.py agent_harness/tests/test_contact_shapes.py agent_harness/tests/test_axial_geometry.py agent_harness/tests/test_shape_skills.py
```
