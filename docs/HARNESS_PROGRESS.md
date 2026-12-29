# 从参考实现到可复核的 RUA 改动

## 这次查了哪些东西

以本库 `333821d` 为审计起点。两份详细报告都对照到固定版本的源码和测试，保留了当时的差距。下表记录之后的本地改动。没有执行另两个框架，也没有导入它们的运行时、数据、答案或任意代码权限。

| 对照 | 重点检查 | 在本项目的取舍 |
|---|---|---|
| [OpenRUA 源码审计](OPENRUA_AUDIT.md) · [be7eb6b](https://github.com/terminalworld/OpenRUA/tree/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601) | 工作空间、预检、标定、感知与控制工具、会话续接、时钟和私有判分 | 用公开工位说明、独立执行回执和可复核的动作记录。评测里的 Agent 无法访问整个工作区或 ROS 图。 |
| [Uni Robot Agent 源码审计](UNI_AUDIT.md) · [69707e7](https://github.com/Open-RUA/uni-robot-agent/tree/69707e71365e935971015fe293f43637ddd0a713) | 观测版本、资源与调度、执行状态和异常、重规划、撤销和恢复 | 绑定每次决策的观测版本，执行前再次核对。把运动过程反馈交回模型。双臂资源互锁、异步打断和真实执行器确认仍需单独证明。 |
| [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) · [使用说明](https://dagroup-pku.github.io/PyRUA-Lean/docs/) | 接口查询、依赖预检和动作反馈，相关实现见[三方对照](COMPARISON.md) | 增加离线工位检查，技能及参数从策略实际接口读取。这里是定向对照，未进行同等范围的全仓审计。 |

## 代码和验收证据

| 改动 | 实际行为 | 怎么核验 |
|---|---|---|
| 请求版本与回执，`c08a5e2` | [Agent 循环](../agent_harness/agent/loop.py)绑定推理前的帧。[客户端](../agent_harness/runtime/client.py)核对登记时和执行时的版本。消息已发出与机械臂已到位分开记录。 | [版本回归](../agent_harness/tests/test_decision_versions.py)。没有独立时钟或设备端原子检查时仍可能出现检查与执行之间的竞态。 |
| 反馈与重评，`c08a5e2`、`71037e8` | [feedback](../agent_harness/manipulation/feedback.py)将执行阶段、残差、位移、开度变化和腕图修正变成模型可读信息。[grounding](../agent_harness/manipulation/grounding.py)对 RUA 候选检查开度、持物冲突、越界、近期失败及步数下界。真实控制器仍复核两组的动作，几何得分不会代替模型拍板。 | [反馈测试](../agent_harness/tests/test_feedback.py)。能拒绝明显无效命令，仍可能接受语义错误、碰撞风险或实际耗时过长的动作。 |
| 视觉定位，`c08a5e2` | [stereo](../agent_harness/manipulation/stereo.py)用接近前的正面轮廓、悬停时腕图和已知标定计算圆顶抓点，检查视差、直径和多解。较大横向修正先在高处重新对中。 | [合成定位](../agent_harness/tests/test_feedback.py)和[运动回归](../agent_harness/tests/test_motion_progress.py)。只对可匹配的圆顶启用。不能据此推断遮挡下任意物体的六维位姿。 |
| 连续性，`71037e8` | 检查跨帧几何互近和尺寸，编号冲突时标明不确定。闭合无反馈且末端仍在附近时，可用当帧实测位置构造一个备选点。上一帧首选与新帧未关联时，两次识别的分差可参与备选比较。 | [选择回归](../agent_harness/tests/test_feedback.py)允许模型拒绝旧点。分差是启发式指标，无法证明物体仍在原处。 |
| 持物放置，`71037e8` | [arm](../agent_harness/manipulation/arm.py)降低带载末端增益，要求相邻两次到位测量的平移不超过 3 mm。悬停位与放置位完全一致时复用到位检查，避免二次进给。两组共用。 | [运动回归](../agent_harness/tests/test_motion_progress.py)和[中断回归](../agent_harness/tests/test_skill_receipt.py)。开度丢失会中止。任务是否完成由环境评判，放开时仍可能有惯性漂移。 |
| 记忆与反事实 | [bank](../agent_harness/manipulation/bank.py)将既有 FactoryBench 记忆方法适配到主库。[recovery](../agent_harness/manipulation/recovery.py)和[副本校验](../training/counterfactual.py)只在观测构建的近似模型上比较同前缀和等时保持。预检拒绝不能触发物理恢复写入。 | [记忆回归](../agent_harness/tests/test_recovery_guard.py)。同一局中经新观测支持的局部持物才可记入。没有跨局读写。选择、写入、召回、采用和官方通过要分开统计。 |

## 仿真后单独验证的改动

`658f376` 针对一次观测冲突做保守处理。二维轮廓框包含重抓点，但工作面估计相距 194 mm。旧比较器把相邻物体的尺寸用于这个点，给出 −2。若估计偏差超过按轮廓长宽比换算的一整条对角线，新比较器会保留“不确定”，不会把次近轮廓提升为唯一关联。该门限是启发式的，仍需要更多姿态验证。复放两项任务的 16 个已记录候选，只有此处从 −2 变为 0。没有重新运行模型或仿真。最新 LIBERO 实测使用 `71037e8`，Lift 使用 `c08a5e2`。

## 操作者离线检查

需要现有 Python 3.11 或 3.12 和对应依赖。第一条仅检查基础模块及公开站点配置，第二条还检查本机视觉推理依赖和已有权重摘要。命令不安装软件、不读取凭据、不发动作、不修改工位。

```powershell
python -B -m agent_harness.scripts.inspect_station --profile suite_table
python -B -m agent_harness.scripts.inspect_station --profile floor --weights D:/RUA/models/vision
```

根据本机目录替换示例路径。退出码为零只表示所请求的离线检查通过。输出包括公开标定、测量通道、技能参数范围和未检查项。请勿把依赖信息、宿主文件或评测侧调试信息转给策略。入口为 [inspect_station](../agent_harness/scripts/inspect_station.py)，覆盖[缺失依赖、权重损坏和只读检查](../agent_harness/tests/test_station.py)。

## 是否继续扩量的依据

1. 从实际轨迹验证到位、闭合、带载运输、放开和原生判分。对照组共用控制器，单独的动作回放只做故障定位。
2. 从相同初态检查受扰前的模型请求和控制序列，报告实际触发数和触发后的成功数。保留失败，停止没有新依据的重跑。
3. 在未使用的新初态和非圆顶目标上验证，固定视觉前端与预算再做记忆和反事实消融。冻结前用过的样例全部归开发集。
4. 实时和双臂任务另做时钟、互锁、撤销和设备确认验证。本地同步决策不会提供这些证据。
