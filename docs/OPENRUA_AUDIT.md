# 从 OpenRUA 借鉴哪些执行与评测方法

本页是固定版本的源码审计。结论来自本地检出的代码和既有实验记录，没有启动 OpenRUA，也没有测量两套框架的分差。版本之后的补丁应以各自的提交和独立实验为准。

| 审计对象 | 版本与范围 |
|---|---|
| [terminalworld/OpenRUA](https://github.com/terminalworld/OpenRUA/tree/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601) | `be7eb6b`。核读代理接口、沙箱、设备声明、预检、感知和运动工具、模拟桥接、运行与记录、技能审查及相关测试。下文外链固定到此提交。 |
| [本项目](../README.md) | 本地 `333821da45c6b4fbb724a77c8d1d174f5834ac94`。相对链接用于定位模块，行号按此提交记录。 |
| 外部执行与判分 | `terrense/rua-crossbench` 本地 `8895a2d`。核对 `bench/paired_local.py`、`bench/lift_local.py`、`bench/contestant.py`、`bench/jail.py`、`tools/audit_single.py` 和已记录的两项小对照。 |

**先解决动作证据链。** OpenRUA 让通用编程代理读取设备说明、调用机器人接口、自行核实效果。我们的 Qwen 通过有限动作菜单工作，运行器决定了模型能看到哪些证据、能纠正哪些错误。改进的第一步是让模型看到受阻发生在哪个阶段、目标位置是否仍可信、哪些动作仍有机会完成。

## 两条真实轨迹暴露的差距

以下记录来自较早的实测策略。它们用于定位问题，不能据此给审计基线或后续补丁报新分数。

| 轨迹 | 能从记录确认的事实 | 对代码的要求 |
|---|---|---|
| LIBERO-Object 初态 8，RUA `91bd685` | 正常局前两轮都选 `grasp_6`，两轮目标平面坐标从 (−39, −231) 变为 (91, −205) mm，相差约 133 mm。动作编号相同，空间位置已经变了。第四轮运送受阻，开度仍为 42 mm。 | 绑定时间、坐标和外观。用新图和夹爪读数确认动作效果。不能用编号推断同一物品，也不能把选择放置等同于已经松手。 |
| 同一初态，正常与首次闭爪受扰 | 两局各 8 次选择，后 4 次均出现所有候选预计耗时超出预算，实测也均返回 `insufficient_budget`。正常局第 5 次还剩 66 步，给出的两个选项预计需 97 和 102 步，几何分均为 −3。 | 对两条旧轨迹共 8/16 次选择出现的候选覆盖问题做回归。留出观察、暂缓或重新提案的余地。区分控制器确定要求的最少步数与启发式预测，不能以预测一票否决。 |
| robosuite Lift，种子 0，RUA `c6ed91d` | 两组首次平移都受阻。直连重选原抓点，在正常局第 54 步触发原生判定。RUA 组第二轮菜单缺少原抓点，选择来回移动，两局均未发出闭爪指令。 | 区分接近途中暂时滞后、持续无进展和非法目标。基线 [compact.suppress](../agent_harness/manipulation/compact.py#L75-L97) 已允许一类有进展的平移重试，仍需重新跑配对实验。故障未触发的局不进入恢复率分母。 |

复核位置在 CrossBench 的 `runs/cpu-single/soup-08-{clean,miss}-rua` 和 `runs/cpu-lift/lift-00-{clean,miss}-rua`。可按零基轮号对照 `NN-proposal.json`、`NN-selection.json`、`turn-NN.json`。输入只取公开观测和已经完成的动作。动作后的真实终局和干扰记录仅用于离线检查。

## 一、从设备声明到模型上下文

| 源码证据 | 我们已经具备 | 仍需补齐 |
|---|---|---|
| [代理契约](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/agents/base.py#L1-L21) 将默认模型、版本和 CLI 配置与执行钩子分开。[符合性测试](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/testing.py#L37-L106) 校验参数和实际支持的能力。 | [策略接口](../agent_harness/agent/policies.py#L77-L183) 支持替换传输。[试验适配](../agent_harness/manipulation/episode.py#L151-L195) 接入了实际的 ClosedLoop、工具客户端和账本。 | 基线有 `provider="deepseek"` 占位值，实测调用由本地 broker 接管。把传输类型、实际服务、模型别名、权重与视觉投影哈希分开记账。用假传输证明离线模式没有云端回退。 |
| [公开设备清单](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace.py#L225-L301) 按实际端口生成执行器、传感器、坐标系和夹爪信息。[模拟时钟说明](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace.py#L193-L212) 也从同一配置派生。 | [能力注册](../agent_harness/contracts/capabilities.py#L28-L112) 支持平台过滤。[标定](../agent_harness/manipulation/rig.py) 提供双相机及工作面配置。 | 对小模型只提供本次可用的工具、坐标方向、单位、相机类型、夹爪量程和时钟模式。设备事实应由和控制器相同的配置生成，禁止夹带任务编号、物体位姿或操作步骤。 |
| [预检生成](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/preflight.py#L50-L165) 检查关节、TF、相机与端口。测试也覆盖[缺席能力与双臂](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/tests/runner/test_preflight.py#L89-L163)。[启动顺序](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/trial.py#L470-L511) 把预检放在代理开始前。 | 已有图像规格、动作边界和隔离探针，另有 [快照和标定检查](../agent_harness/runtime/snapshots.py#L44-L91)。 | 在调用模型之前核对输入通道、当前标定、手爪语义、控制维度和工具可用性。缺腕图、量纲冲突或动作空间不匹配应记录环境异常、模型调用数为零。 |
| [任务提示与恢复提示](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/agents/prompts.py#L1-L26) 区分首次目标和配额恢复时的续接提示。[工作空间](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace.py#L25-L65) 将模板单独计算摘要。 | [历史和选择协议](../agent_harness/manipulation/reason.py#L12-L72) 保留两轮公开动作历史和独立的恢复记录。 | [小模型上下文](../agent_harness/manipulation/grounding.py#L157-L203) 在基线只传上次状态、上一动作、开度等摘要。补充动作阶段、目标误差、位移、开度变化和定位可信度。续跑不能额外提供任务提示或未来观测。 |

## 二、工具权限和观测证据

| 源码证据 | 应采用的设计 | 不宜照搬 |
|---|---|---|
| [运行权限](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/limits.py#L1-L30) 区分网络、搜索和账号连接器。[容器启动](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/up.py#L66-L139) 区分机器人网络、外网和工作目录。[启动契约](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/agents/launcher.py#L1-L25) 让原生工具在沙箱内运行。 | 保留每局独立进程和干净工作区。将代理能接收的字段、允许的技能、模型端点和文件访问范围显式固化。嵌套结构应按类型逐层验证。 | 不给当前评测代理通用 Shell、凭据、历史目录或任意网络请求。当前受信宿主还执行视觉与控制源码，隔离探针不能为任意未经审核的宿主插件背书。 |
| [深度转世界坐标](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/tools/perception/px2world.py#L25-L109) 校验深度编码、范围、布局和参考系。[负例测试](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/tests/sandbox/test_depth_tools.py#L39-L71) 覆盖空深度、越界与损坏报文。 | 当前赛道用 [双 RGB 估计](../agent_harness/manipulation/geometry3d.py#L27-L96) 和 [腕图修正](../agent_harness/manipulation/rgb.py#L249)。返回估计来源、有效性和误差线索。无有效匹配时可观察或使用明确标注的近似点。 | 当前没有深度话题。不能从模拟器取深度、物体掩码、接触或目标 ID 来填空。若将来允许 RGB-D，应另建观测协议并让两组公平使用。 |
| [动作复核与粗到细接近](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/docs/40-patterns.md#L5-L35) 建议用动作后新传感器数据验证结果。[夹爪工具](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/tools/action/gripper_cmd.py#L59-L86) 区分接收目标、取消与实际终态。 | [控制器](../agent_harness/manipulation/arm.py#L85-L224) 按阶段检查到位、开度和预算。[持物核验](../agent_harness/manipulation/semantic.py#L178) 检查与抓前区域的一致性。进一步区分指令发出、控制器到位、物理效果有证据和任务判分。 | 上游工作手册给出使用建议，不能当成框架已经自动完成这些检查。禁止将参考工作中的示范流程、纠错动作或任务专用代码直接塞进模型提示。 |
| [私有判定通道](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/robot/sim/bridge/rpc.py#L1-L25) 与公开机器人接口分离，评测器可在结束后读取[附加诊断](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/trial.py#L227-L254)。 | 本仓库 [BrokerBackend.execute](../agent_harness/manipulation/episode.py#L125-L145) 的 COMPLETED 仅表示已发出，物理验证为未知。实际效果应从下一帧公开回执核对，未得到回执时保持未知状态。 | 不能把评测端的最终物体位置、评分、物理快照或故障标志用于候选比较、纠错记忆或下一局提示。通用 [model_view](../agent_harness/runtime/snapshots.py#L72-L92) 只去除顶层特殊键，不应被当作完整的嵌套消息隔离器。 |

## 三、记忆、复盘和评测口径

**区分三类记录。** [会话库](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sessions/store.py#L30-L95) 用事务同时写入状态和事件，并按游标读取。它解决会话恢复和审计问题。我们的 [执行账本](../agent_harness/runtime/ledger.py#L94-L236) 已有指令与不确定状态管理。保留每一条候选、执行回执和后继观测的关联，才能发现已发出但没有观测到结果的动作。

[技能审查](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/skill_review.py#L194-L261) 有独立工作目录、输入上限、指纹与只提案标记，[后续校验](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/skill_review.py#L281-L325) 保留提案与验证错误。[项目技能准备](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/skills.py#L22-L30) 说明基准配置不走同一路径。可借鉴它为开发集生成待审查的改进建议，不能因此宣称 OpenRUA 已实现跨局在线恢复记忆，也不能把测试记录自动写回技能库。

本项目自己的 [恢复学习](../agent_harness/manipulation/bank.py#L31-L59) 要求正向预测、实际选择和后继观测一致。[局部重试判据](../agent_harness/manipulation/recovery.py#L420-L470) 对连续性、距离与唯一性有限制。[反事实比较](../agent_harness/manipulation/recovery.py#L483) 依据公开观测模型，不能证明真实成功。建议把每次未写入的理由分类，例如候选不连续、抓持证据不足或预测不符。既有两条汤罐 RUA 轨迹中所有决策前的正例数均为零，无法证明经验复用有效。

| 评测事项 | 上游行为 | 本项目验收口径 |
|---|---|---|
| 控制权和预算 | [LIBERO 加载器](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/robot/sim/bridge/environments/libero.py#L96-L166) 的默认控制器是 JOINT_POSITION，视配置由运行器处理长时限。 | 当前基线的 OSC 技能、7 维控制、每局步数、模型调用次数和视觉权限单列。两者复用任务或谓词不足以比较分数。 |
| 时间 | [时钟说明](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/robot/sim/bridge/ros/clock.py#L1-L10) 区分暂停和自由运行。[实际启动](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/robot/sim/bridge/main.py#L86-L90) 在该版本明确拒绝非暂停模式。[代理监视器](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/trial.py#L127-L168) 监视模拟响应。 | 分报推理时间、仿真步数和整局墙钟。当前 Qwen 实验暂停物理等待模型回复，即使记录了耗时也不能证明实时止停能力。 |
| 成功与失败 | [每步记录](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/robot/sim/bridge/rpc.py#L151-L200) 记录首次成功、步数和时间，同时保留终态。[测试](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/tests/robot/test_monitor.py#L56-L87) 覆盖成功后退化与重置。 | 按原生谓词判定，首次成功即结束的局不能额外推断长期稳定性。故障计划数、实际触发数、触发后重抓和官方恢复成功分别计数。 |
| 中断与复现 | [尝试锁与归档](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/trial.py#L59-L96)、[中断和异常](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/trial.py#L540-L566)、[配置摘要](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/record.py#L259-L322) 与[按记录汇总](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/runner/record.py#L422-L449) 可追踪每次尝试。 | 评测端为每次运行保留唯一标识，校验模型、提示、代码、输入图及设备配置哈希。启动失败、人工中止、超预算和未满足谓词应分栏，明确评分分母。 |

## 建议的验收顺序

1. **P0，先检查实际菜单和回执。** 复放公开前缀，应允许有进展的受阻动作重新进入候选，持续受阻不能无限重试。所有预测都超预算时，记录模型是否还有可行选择。保持原动作在无证据时不会被强制执行。
2. **P0，检查定位与放置。** 测试编号重排、空间跳变、腕图遮挡、夹爪未松开和过期回执。受阻后没有可靠释放证据时，不得因下一次抓取自动打开仍可能持物的夹爪。每次变化都要有传感器来源。
3. **P1，检查启动和日志。** 给预检输入错误的标定、过期帧、错误控制维度和不一致的后端标识，验证是否在模型调用前报错。把证据链检查与真实物理实验分开执行。
4. **P1，做有限仿真验证。** 在同一任务、同一初态和同预算下重跑成对的正常与首次闭爪受扰实验，冻结版本后报告分数。观察是否仍有连续超预算、假放置或重试被过滤。小样本只能证明路径是否打通。
5. **P2，验证记忆与可迁移性。** 在隔离开发集上分别关闭检索、反事实和记忆。保留未见测试集，冻结技能版本。把实际写入和后续有效召回作为独立证据。若改变权限、末端执行器、控制器或时钟模式，应另列成绩。
