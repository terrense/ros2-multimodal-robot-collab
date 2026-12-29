# PyRUA、OpenRUA、Uni Robot Agent 与本项目

本页按源码和公开实验区分已实现、接入依赖和未验证假设。不同模型、观察权限和任务套件下的成绩不能直接排名。本项目只借鉴接口与验证思路，未把其他仓库的执行器、训练集或评分器并入策略。

本轮对两个重点项目新增了[OpenRUA 逐项审计](OPENRUA_AUDIT.md)和[Uni Robot Agent 逐项审计](UNI_AUDIT.md)。审计基线与后续改动按版本分开，核验入口见[改动与验收](HARNESS_PROGRESS.md)。

## 三个值得借鉴的实现

| 对照实现 | 可核查的做法 | 当前主库的落点 | 尚有差距 |
|---|---|---|---|
| [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) | [感知消融](https://arxiv.org/html/2612.17172v1#S2)区分语义分割、深度和标定。[LIBERO 工具](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/924b4157f7e78f4c54ef61d6fa8e018e58d0052d/src/pyrualean/coder/hosts/libero_dojo_tools.py#L623-L706)给出运动和夹爪反馈。 | 按模型提取的短语给区域排序。可见轮廓、双目匹配与夹爪读数分别记录，动作有预算和到位回执。 | 本地 CLIP 只看区域。相似物和遮挡场景缺少稠密开放词汇分割。我们的双 RGB 赛道没有额外深度，不能复现完整感知配置。 |
| [OpenRUA](https://github.com/terminalworld/OpenRUA) | [px2world](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/tools/perception/px2world.py)使用对齐深度、相机内参和 TF 变换。无有效深度时显式失败。 | [rig](../agent_harness/manipulation/rig.py) 固定公开相机配置，[geometry3d](../agent_harness/manipulation/geometry3d.py) 校验两视角，无法匹配时保留可见的降级标记。 | 依赖外参和工作面先验。没有逐点深度，也没有因目标移动而自动重建完整场景。真实相机还需要同步与标定误差测试。 |
| [Uni Robot Agent](https://github.com/Open-RUA/uni-robot-agent) | [replanning](https://github.com/Open-RUA/uni-robot-agent/blob/69707e71365e935971015fe293f43637ddd0a713/uni_robot_agent/execution/replanning.py)在同一资源发生执行异常后，先读回执，再决定后续动作能否发出。 | [执行器](../agent_harness/manipulation/arm.py)在受阻、超时、开闭失败时阻断剩余阶段。[策略](../agent_harness/manipulation/grounding.py)读取新反馈，给模型新的选择。 | 当前单臂评测串行决策。尚未验证双臂并发撤销、跨资源回滚或实机保护停机。 |

## 四项能力怎么算做到了

| 环节 | 输入、输出与限制 | 验证方式 |
|---|---|---|
| 开放词汇 | 只接受公开指令中实际出现的短语。多尺度候选裁剪与量化 [CLIP ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) 做余弦排序。分数和分差不足时保留不确定性。 | [语义测试](../agent_harness/tests/test_semantic.py)检查输入、图像变化、空结果和校验错误。排序靠前不等于物体身份确定。 |
| 多视角定位 | 在腕部与工作区相机的共同视野中搜索候选高度，校验纹理相关峰和颜色。一侧被遮挡或缺纹理时报告零置信。 | [几何测试](../agent_harness/tests/test_geometry3d.py)用两个已知高度的合成视图检查恢复精度，并覆盖遮挡与错误视图。 |
| 抓取姿态 | 由轮廓、投影主轴和开口宽度提出多个方向。末端方向受顶抓技能约束，只能改变偏航角，腕图还可修正 XY。 | 同一组测试检查宽物边缘、细长主轴和工作空间范围。[控制测试](../agent_harness/tests/test_skill_receipt.py)验证受阻不继续闭合或放开。 |
| 持物身份 | 保存动作前的候选外观，手下投影、腕部视图和原处变化提供连续性证据。匹配时仍可能拿错同类物。 | [策略测试](../agent_harness/tests/test_grounding.py)拒绝未出现的查询词、越权候选和不可靠的记忆写入。[恢复测试](../agent_harness/tests/test_sensor_recovery.py)检查等时间比较与回合隔离。 |

## 实验解释

小模型的 RUA 组多获得短语检索、外观一致性检查、受限提案、反事实比较与回合内记忆。直接策略仍能看到标记后的相机图、开度和相同的底层技能，直接选择一个动作。两组均可用几何候选。此对比测系统整体，不能将差异归因于某一模块。RUA 需要额外请求，推理耗时应另报。

当持物证据不足，或推演不优于等时保持时，不应写入恢复正例。各回合独立，上一局的失误与修正不会进入下一局的隐藏提示。建议把视觉排序首选命中率、双视角有效比例、实际闭爪率、连续持物率、故障触发率、触发后的任务达成率和官方终局成功率分开报告。

任何允许深度、掩码或额外标定信息的后续实验都应另设观测协议。真实接触、目标编号和最终裁判结果不得用于当步选择。此处不承诺与论文使用的机器人、动作空间或传感器条件相同。
