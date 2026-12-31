# RPent 对照与 RUA 的执行反馈

**关键问题**　如果手臂没有到达目标，控制器应当让下一次规划知道哪段路径受阻、何时失去视野，以及还有哪些几何上可行的选择。一个笼统的失败标志不足以回答这些问题。

## 能直接比较的机制

[RPent 工具接口](https://rpent.readthedocs.io/en/stable/rst_source/guides/configure_primitives.html)分别提供运动、感知和状态检查。它允许模型调用参数化动作或视觉语言动作模型，最终是否完成由环境或操作方判定。RUA 借鉴这三类职责的划分，将运动轨迹和失败证据交回同一个会话。以下行为由本仓库实现。

| 模型要回答的问题 | RUA 给出的证据 | 执行边界 |
|---|---|---|
| 第一次接触应该由哪只手完成 | [手臂选择](../agent_harness/manipulation/arm_choice.py)检查显式手臂要求、两侧开度、工作区基座、目标和可见的放置位置 | 在支持该能力的双臂适配器中，首个动作前固定活动侧。连杆长度只给出可达范围上界 |
| 需要改变抓点还是观察方向 | [反馈](../agent_harness/manipulation/feedback.py)区分空闭合、下降受阻、平移遇阻和观察回退 | 接触前的视野丢失不算碰撞。改变是否抬升不会改变接触点 |
| 同一个物体在两个视角是否一致 | [双视图测量](../agent_harness/manipulation/stereo.py)对比头部图像和当前腕部轮廓 | 中心不唯一、有邻近干扰或指间余量不足时放弃修正 |
| 能否暂时离开可见区 | [观察恢复](../agent_harness/manipulation/visibility.py)只对受支持的模拟伺服接口开放，记录每个控制步和复测 | 缺测不填补，近桌面或可能带载时不做盲退。两次一致读数才恢复 |
| 模型给出的运动参数不合法时怎么办 | [提案和复核](../agent_harness/manipulation/metric_policy.py)提供当前帧约束和拒绝原因。过期提案不可复用 | 分解后的可行运动仍需参与比较。选择动作、执行动作和环境判分是三个独立事件 |

## 哪些差异会影响成绩

[RPent 的 RoboTwin 文档](https://rpent.readthedocs.io/en/stable/rst_source/simulators/robotwin.html)描述了专门的 LingBot-VLA 服务、定位所用的深度信息和从先前成功轨迹提炼的任务经验。RUA 在这里使用本地小型语言模型、当前视角以及实测执行历史。双臂接口仍只支持每回合一侧运动，控制能力和观测条件都有差异。不能根据这次代码对照推导两套方法的相对成功率。

RUA 没有导入按任务名索引的处方、专家轨迹或隐藏场景状态。具体适配器、任务清单和计分记录保存在 [CrossBench](https://github.com/terrense/rua-crossbench)。[OpenRUA 对照](OPENRUA_AUDIT.md)与 [Uni Robot Agent 对照](UNI_AUDIT.md)分别说明开放参数接口和反馈检查的设计背景。
