# Uni Robot Agent 与本库的执行链路审计

**优先补齐模型能读懂的运动反馈、可追溯的观测版本，以及受阻后的候选重评。** 另有两项值得保留的本库设计，即持久化执行账本和基于观测副本进行的候选比较。是否能改善实际任务成绩需要单独复验。

## 审计范围

- 参考版本为 [Open-RUA/uni-robot-agent @ 69707e7](https://github.com/Open-RUA/uni-robot-agent/tree/69707e71365e935971015fe293f43637ddd0a713)。直接查看本机已有源码。链接锁定该提交，未运行上游 Agent、服务或实机，不能据本报告比较分数。
- RUA 为 `terrense/ros2-multimodal-robot-collab` 的本地基线 `333821da45c6b4fbb724a77c8d1d174f5834ac94`。表内相对链接指向本库文件，行号指基线版本。检出后续版本时，可用 `git show 333821d:agent_harness/agent/loop.py` 等命令复核原文。**基线已经包含上一轮离线恢复候选补丁**，此前的 LIBERO 和 Lift 录像分别使用 `91bd685`、`c6ed91d`。
- 下表区分源码已有能力、当前评测路径实际使用的部分以及建议。相关实验属于同初态小样本开发检查。后续改动的验收结果应记录在相应运行清单中，不能回填此前成绩。

## 先沿一次动作走通

1. [操控入口](../agent_harness/manipulation/episode.py#L151) 注册 `robot.*` 技能，建立单工作线程的 ToolClient 和本局 SQLite 账本。[接收观测](../agent_harness/manipulation/episode.py#L47) 校验轮号和顶层结构。RUA 和直连的策略入口在同一文件中，后者直接请求一次动作。
2. [RUA 生成提案并选择](../agent_harness/manipulation/reason.py#L64)。[动作空间](../agent_harness/manipulation/grounding.py#L97) 由本帧区域、夹爪状态和失败历史构造。选项先被过滤，再交给模型。若最佳抓点已经被过滤，模型和反事实比较都无法将它选回来。
3. [BrokerBackend.execute](../agent_harness/manipulation/episode.py#L125) 核对动作后发送。这里的 `COMPLETED` 对应 `sent=True`，同时 `physical_effect_verified=None`。需要结合下一帧的控制器回执判断动作效果。即使 `lift` 到位也不等于抓对物体。
4. [恢复记录](../agent_harness/manipulation/recovery.py#L435) 按历史前缀重建，只让已执行、局部连续、后续持物证据与比较结果一致的恢复进入正向记忆。最终任务得分保留在独立评测器。发送、到位、恢复、官方成功必须独立计数。

## 逐模块差异

| 层面 | Uni 的具体机制 | 本库基线与建议 |
|---|---|---|
| 运行时与工具组装 | [会话装配](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/session.py#L66-L166) 绑定集成、工具配置、执行器、观测和日志，并保存实际工具模式。[模块绑定](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/integrations/composition.py#L13-L77) 把工具实现、可见视图和执行策略放在同一配置中，检查重名。 | [能力注册表](../agent_harness/contracts/capabilities.py#L28) 已有平台与模型可见性检查。[模拟入口](../agent_harness/manipulation/episode.py#L151) 把所有技能统一登记为 robot 资源。优先记录每局真实启用的技能版本、相机和控制频率，避免仅凭 README 推断接口。 |
| 接口边界 | [环境契约](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/services/environment/contracts.py#L34-L123) 声明机械臂、镜头和状态。[动作契约](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/gripper/contracts.py#L23-L78) 分出运动参数、开合与保持。 | [协议](../agent_harness/manipulation/protocol.py#L17) 已拒绝重复键和非法参数。[候选菜单](../agent_harness/manipulation/grounding.py#L157) 主要提供编号和形状。补充单位、坐标系、候选来源、剩余预算与当前可行性。禁止出现目标真值、步骤表和故障标签。 |
| 工具调用与执行状态 | [ActionOutcome](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/toolkit.py#L38-L85) 将调用有效性、是否完整执行、是否已停、是否需接管分开。[模型结果视图](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/clean.py#L9-L32) 只解释可用证据。 | [执行回执](../agent_harness/contracts/types.py#L121) 与 [控制器](../agent_harness/manipulation/arm.py#L34) 已分别持有部分信息。模型只看到上一状态、开度和动作等摘要。应明确区分计划被拒、途中停止、夹爪动作未证实和执行未知，不把宿主命令被扰动的内部细节反馈给模型。 |
| 动作身份与去重 | [DeliveredToolBinding](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/agents/tool_binding.py#L29-L112) 核对调用编号、参数、应答送达与重复回调。该内存机制不承诺跨进程恢复。 | [执行账本](../agent_harness/runtime/ledger.py#L94) 支持启动前登记、孤儿命令和人工消歧。保留这一机制。隔离评测进程的临时账本不能等同于实机跨重启持久化。补充模型请求到实际执行的关联编号，审计时确认同一请求最多执行一次。 |
| 观测时效 | [ObservationHub](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/observation/hub.py#L307-L342) 在可能改变世界的工具完成时推进版本，采样跨越动作边界会标为过时。[快照分类](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/observation/hub.py#L383-L412) 区分执行中、过时和新鲜。 | [运行时快照](../agent_harness/runtime/snapshots.py#L44) 和 [提交检查](../agent_harness/runtime/client.py#L148) 已有版本字段，但 [主循环](../agent_harness/agent/loop.py#L306) 构造请求未传 `state_version`。版本判断需双方均有值才能生效。建议传入原始观测版本，维护可验证的最新状态，并在真正执行前再查一次。当前仿真推理暂停，尚不能以该缺口解释某次抓空。 |
| 调度与重规划 | 在 [重规划执行模式](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/execution/replanning.py#L39-L169) 中，仅未完成且可能改变世界或需要接管的动作触发重规划。确认已读、执行已停，并且之后启动的观察返回新快照才放行。[排队任务取消](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/execution/scheduler.py#L248-L270) 按资源处理。 | [调度器](../agent_harness/runtime/scheduler.py#L54) 和 [重试筛选](../agent_harness/manipulation/compact.py#L75) 已覆盖互斥及部分停滞。当前单臂串行场景先确保失败后用新观测重新生成候选，保留过滤原因与重试上限。未执行的预算拒绝不能作为几何障碍证据。未来双臂需按资源撤销尚未派发的旧动作。 |
| 视觉与标定 | [场景工具](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/scene/perception.py#L32-L83) 将相机内外参和图像绑定到同一快照。[三角测量](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/scene/triangulation.py#L12-L71) 接受给定的 2–3 视角对应像素，验证视差、前方可见性与重投影。它并不自动寻找同一实体。 | [静态相机](../agent_harness/manipulation/rig.py#L29)、[双视角平面搜索](../agent_harness/manipulation/geometry3d.py#L27) 和 [候选排序](../agent_harness/manipulation/semantic.py#L144) 可以互补。基线多个失败分支均返回零值。应记录失败原因、降级来源与不确定性。跨帧用几何与外观重关联，区分丢失、歧义和重新找到。 |
| 位置与姿态 | [PoseTracker](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/gripper/motion.py#L82-L190) 分开跟踪位置、姿态误差与窗口变化，区分发散和停滞。调整执行目标仍须满足原目标容差。 | [目标达成判断](../agent_harness/manipulation/arm.py#L85) 用连续两次达标、加权误差和连续停滞阈值。保留原始验收条件，区分平移附近震荡、下降受阻与预算耗尽。重试只能由策略依据新状态选择，禁止靠放宽验收造出通过。 |
| 夹爪与持物 | [开度跟踪器](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/gripper/opening.py#L24-L74) 用有效测量和已推进步更新窗口，区分未测得、到位、停滞、进行中。 | [固定脉冲与末值检查](../agent_harness/manipulation/arm.py#L129) 已有开闭反馈。[外观复核](../agent_harness/manipulation/semantic.py#L178) 检查原处及腕图变化。增加命令与实测差、趋势与停止阶段。外观相符只能支持持物连续性，无法单独证明抓对语义目标。 |
| 上下文、检索与记忆 | [观测窗口](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/context/policies/observation_window.py#L8-L74) 按快照分组、裁去旧视觉附件、保留决策及必要元信息。[洞察存取](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/observation/hub.py#L117-L179) 按观察者管理更新。 | [本库历史](../agent_harness/manipulation/reason.py#L12) 组装两轮动作和测量，[模型输入](../agent_harness/manipulation/grounding.py#L157) 只展开最后动作及部分失败摘要。[本局检索](../agent_harness/manipulation/recovery.py#L178) 使用局部条件。优先给小模型保留失败阶段、上一次有效抓点和新旧观测差。未在上述 Uni 路径中发现等价的正向恢复学习，不能把窗口管理当成恢复经验库。 |
| 反事实与动作块 | [混合执行](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/hybrid/execution.py#L9-L65) 检查提案时的状态版本，逐行从上个真实确认状态编译动作，对中断、未知和发布错误分别处理。 | [观测副本比较](../agent_harness/manipulation/recovery.py#L387) 使用等时间保持对照与状态指纹，[经验准入](../agent_harness/manipulation/bank.py#L31) 还要求执行与实测结果匹配。这是快速近似。不能视为从模拟器克隆、因果成功证明或已支持 VLA 动作块。未来动作块应复用同一时效与回执检查。 |
| 评测与结束 | [LIBERO 扩展入口](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/integrations/libero_plus/server.py#L49-L81) 检查初态、稳定步及观测配置。[适配器](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/integrations/libero_plus/adapter.py#L84-L120) 调用原生成功判断。[会话结束](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/session.py#L532-L596) 先处理在途动作再封存结果，单列不确定执行和基础设施错误。 | 本库的 [任务结果](../agent_harness/contracts/types.py#L280) 允许未确定。保持官方判分和干扰器在外部评测仓库。任务失败、故障未触发、协议错误、策略超时和证据缺失分别报告。重试基础设施错误时保留原记录。 |
| 日志与指标 | [跨度记录](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/telemetry/tracer.py#L55-L96) 关联父子调用与耗时。[重规划统计](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/telemetry/replanning.py#L10-L74) 按会话和作业关联失败及新观测，明确区分重规划就绪与任务成功。 | [账本事件](../agent_harness/runtime/ledger.py#L190) 可作为证据索引。把动作选择、执行、观测、候选淘汰与记忆采纳链接起来。分开报告触发、恢复可选、实际重试、重获持物与最终达标，不按时间相邻猜测因果。 |
| 隔离与安全边界 | [工具装配](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/session.py#L99-L164) 依据配置启用工具，调试目录和工作区辅助能力另行选择。[状态表示](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/tools/clean.py#L9-L32) 可含本地图片路径。 | [通用视图函数](../agent_harness/runtime/snapshots.py#L72) 在基线仅按顶层前缀删除字段，单独使用并不充分。正式评测保持受信宿主与隔离进程分开，嵌套数据也必须验证。禁止把可读文件路径、评测结果、隐藏状态、未授权深度或其他回合日志给参评端。 |

## 两次失败怎样验收

**抓取重试。** Lift 第一轮在平移时受阻，直连第二轮重新选择原抓点并触发原生成功。当时的 RUA 删除了这个动作。基线现在已含 [有进展的平移重试测试](../agent_harness/tests/test_reentry_and_options.py#L87)，检查同一候选可以再次被选。真实验证还需按相同种子和预算复跑，检查它能否被提出、被选中、完成接近、进入闭爪并满足原生判定。任何一项缺失都不能声称已经恢复。

**运送失败。** 同一抓取编号在新图中可能指向相距很远的区域。LIBERO 受阻前后的开度均为 42 mm，未确认放下。基线已有 [保留持物参照的回归测试](../agent_harness/tests/test_reentry_and_options.py#L59)。验收时检查状态是否保留、是否按新图重新定位、是否执行了有效松爪并满足官方成功条件。若未真正发生干扰，恢复率记为不可估计。

## 建议验收顺序

| 阶段 | 要做的检查 | 通过条件 |
|---|---|---|
| P0 · 纯代码 | 决策期间更新版本、排队期间更新版本、伪造嵌套字段、同一调用重复送达、未执行与执行未知 | 过期或非法动作不产生副作用，未知执行不自动重放。每项都有可核对的拒绝原因和回归测试。 |
| P0 · 公开前缀 | 用已记录的公开传感器、回执和历史重建菜单。加入区域编号重排、遮挡、预算不足、运送受阻、未张爪测试 | 能区分原地未动、接近中断和已经夹取。新旧帧关联失败时明示不确定。观测不变时不能靠隐藏条件改变建议。 |
| P0 · 有限实测 | 锁定策略、模型、相机、控制器和初态，分别复跑直连与 RUA 的正常和首次闭爪干扰 | 同一策略在故障前的请求与控制一致。官方通过、注入时刻和模型实际选择可独立核验。零分和未触发保留。 |
| P1 · 记忆消融 | 各组保留一致的视觉前端及候选预算，只改变恢复检索或观测副本比较。记录每次写入的原始前缀和后验 | 无已确认局部恢复时不得写入。存在合格恢复时检查同局后续的检索与采用。跨局经验如需测试，应预先冻结训练集记忆并另列赛道。 |
| P2 · 迁移 | 在已有隔离测试通过后再验证双资源、并发观测和动作块 | 单资源受阻后该资源旧动作不执行，另一资源行为符合明确的互锁协议。中断后不重复已确认的动作。 |

## 不沿用的部分

- 不开放上游调试工作区、任意脚本工具和图片文件路径。模型只能接收授权传感器、明确的公共配置及本局可见历史。
- 不用原生环境中存在的深度、模型参数或扰动配置补齐缺失的视觉。Uni 的 [扩展适配器](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/integrations/libero_plus/adapter.py#L15-L55) 有自己的标定与可选深度配置，不能直接视作这里的双 RGB 观测协议。
- 不把 Uni 的重规划模式说成所有集成都默认启用，也不将其仿真运动参数直接迁移到遨博硬件。接管条件、停机确认和资源互锁需有各自的设备证据。
- 不把仓库功能数量作为性能证据。本文是源码对照和验收建议，没有导入上游代码，也没有上游实测分数。
