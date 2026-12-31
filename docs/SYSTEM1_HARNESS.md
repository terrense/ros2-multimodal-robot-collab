# 从指令到执行证据

新增 [分层支撑面、部件测量与夹持技能](REGISTERED_PART_SKILL.md)，说明三份上游参考如何落到实际控制链中。

本次接入点是 [Session](../agent_harness/manipulation/session.py) 的同步传感器路径。观测、参数提议、物理检查、逐步控制和效果复核都有独立接口。控制器只能读取公开传感器。任务名、奖励、裁判信息和人工框不进入策略。本文描述当前实现的边界，不代表真实机器人安全认证。

## 一次决策怎样发生

1. 适配器交给 Session 已校准的图像、姿态、开度和剩余步数。外部相机为 256 × 256，深度可选。时钟使用实际控制步。高层序号仅用于一次决策内的提案与选择绑定。
2. [几何观察器](../agent_harness/manipulation/scene_geometry.py) 在控制期间更新。RGB 区域外也可产生稀疏特征。双向光流误差、连续深度、位移和邻域速度共同筛查运动提示。采样间隔超过 12 步、相机变化或传感缺失会断开连续性。运动不自动绑定语义身份。
3. 旧观察器先用本帧检查此前目标。低位受阻、遮挡和疑似持物有独立保护。允许修改视觉指代时，才在同一份原始观测上重新关联。视觉目标改变不会删除原始指令。
4. [短计划](../agent_harness/manipulation/task_plan.py) 把执行臂、物体、接触部位、目的地、直接效果、验证方式、数量和待办分开。新增部位、约束与后续效果须能在原文中找到。计划复核最多请求两次，独立于既有放置后的视觉重定位。程序保留未验证状态，不能从“到位”“释放”或“收到指令”推出任务完成。
5. [结构化工具](../agent_harness/manipulation/structured_tools.py) 让模型先选择能力，按需读取一次当前帧，再提交必要参数。[运动编译与比较](../agent_harness/manipulation/metric_policy.py) 检查可达范围、剩余步数、角色、最近受阻位置等，并保留原有反事实比较。可选择观察，比较前和比较后都核对快照。与旧客户端兼容的完整参数请求仍经过编译。
6. [Arm](../agent_harness/manipulation/arm.py) 逐步执行。目标、阶段目标、纠偏后的目标、实际终点和姿态偏差分开记录。下降、闭合以及抬升按接触状态核查。运动回执到达后更新计划。过去的分数不会出现在这个循环里。

## 模型能主动做什么

| 请求 | 新增自由度 | 约束 |
|---|---|---|
| `measure_7` | 查看当帧第 7 个区域的估计位置、实测表面、形状、遮挡和连续性 | 7 是示例帧的临时编号。换帧后重新绑定 |
| `measure_point` | 申请任意正视图坐标 u、v 的深度读数，范围均为 0 至 999 | 需要同一标定、同一步和同一姿态的公开深度快照。坐标原点在左上。无效深度、近手和稀疏回波会明确返回未知 |
| `adjust_pick_7`、`adjust_pinch_7` | 在允许的 RGB 接触区域内提出新的毫米偏移和角度 | 不允许自由平移深度接触。夹持不抬升与抓起有不同效果约定 |
| `translate`、`turn` | 分别请求三维平移或绕腕旋转 | 编译器核对合向量、边界和预算。固定动作只要求工具名。参数错误只在规划层重试一次，仍失败可进入原有受检路径 |
| `wait`、`inspect` | 拒绝当前抓取或其他身体动作，在新的观测上复核 | 刷新环境需要消耗实际控制预算。同帧读取无需发送动作。最后一个控制步不足以形成两项独立候选时，保留未用步数并关闭 |
| `consult_skill` | 在本地显式注入技能提供者时，申请一个动作建议 | 仅对当前帧有效，允许的工具取交集。返回结果也走同一编译器和比较器 |

传给文本模型的稀疏点每行依次为 u、v、R、G、B、x、y、z，后三项以毫米计。独立运动提示的 pixel 使用 256 网格，速度单位为微米每控制步。提示不等于抓点。新增非平顶接触须匹配主体、避开目的地，且两侧手指通道有足够的低回波覆盖。下降前和闭合前必须再确认。原有 RGB 抓取与原有深度抓取路径保留，不能把新增检查的覆盖范围外推到所有旧动作。

## 执行回执怎样改变下一步

- [运动证据](../agent_harness/manipulation/motion_evidence.py) 区分位置与姿态趋势。更换执行目标会重置残差窗口。持续远离目标时可中断空手进场。试抬期间夹距连续缩小会触发短时制动。图像随动只是局部证据，可能包含夹指。缺帧保留 unknown。
- [可见性恢复](../agent_harness/manipulation/visibility.py) 记录丢失位置、回退和恢复证据。重复沿同一路径失视时限制再次进入。仅改末端角度不保证进场路径不同。启用取决于适配器是否提供对应观测。
- [失败记忆](../agent_harness/manipulation/action_review.py) 仅取连续的最近六轮，记录物理点位、角度、阶段、实际停止位和后续检查。两次静态失败后，同一地点的近似抓取会被拦截。相邻阈值是水平 12 毫米、垂直 10 毫米、平行夹指角差小于 15 度。重新识别、动作造成的场景变化和运动证据有不同失效条件。模型参数错误不会被当成实体碰撞。
- 保留 `observe`、`dispatch`、`motion`、`motion_unverified` 和控制账本。新增 `task_plan`、`task_evidence`、`plan_revision`、`region_measurement`、`tool_rejected`、`effect_requested`、`observation_requested` 和 `budget_tail` 等事件。分析时以同一会话的序号和控制步对齐。

## A 主线与 B、C 端口

A 使用本地模型服务。通过 `RUA_MODEL_NAME=Qwen3-1.7B-Q8_0` 与已有服务的实际模型别名对齐。模型名称不会替用户加载权重。保留旧服务的默认别名以免破坏旧客户端，使用 A 时应显式指定。Session 默认使用 `RUA_CONTROL_INTERFACE=metric`。其中 `RUA_TASK_PLAN=0` 和 `RUA_STRUCTURED_TOOLS=0` 可分别关闭短计划与结构化工具，便于单因素分析。这两个开关不会撤销几何和控制器更新。

B 使用 [PlannerBackend](../agent_harness/manipulation/model_transport.py)。注入对象实现 `complete(*, stage, system, payload, schema, max_tokens)`，返回包含模型名、JSON 文本、输入和输出 token 数的 `ModelReply`。每次调用独立记账。模型与推理成本应在实验记录里单列。

C 使用 [SkillBackend](../agent_harness/manipulation/skill_backend.py)。实现者声明技能集合和是否接受子目标。输入包含脱离传感器的 RGB 字节、形状、原始指令、开度来源、当前臂与控制预算。只接受原指令的提供者得到空子目标。返回 `SkillOffer` 必须带当帧令牌。禁止跨帧重用、越权工具和原始执行序列。提供者在宿主进程内运行，应仅加载可信实现。端口本身不包含 VLA 权重、隔离沙箱或远程服务。

```python
from agent_harness.manipulation.model_transport import LocalModel

def build_model(log, usage, *, planner=None, skill=None):
    return LocalModel(log, usage, interface="metric",
                      backend=planner, skill_backend=skill)
```

将返回对象作为 `Session(..., model=...)` 的参数。A 不注入额外对象。B 和 C 分别通过 planner 和 skill 注入。只有结构化工具模式可以申请 C 的建议。

## 对标依据与取舍

| 固定版本源码审计 | 应用在本库的机制 | 仍未具备的能力 |
|---|---|---|
| [OpenRUA](OPENRUA_AUDIT.md) | 开放点测量、可组合的效应与参数、运行时能力声明 | 没有让模型任意执行 Python 或任意下发关节轨迹 |
| [Uni Robot Agent](UNI_AUDIT.md) | 传感器版本、目标与实测区分、受阻复核和保留原始意图 | 尚未验证新的运动策略能提高真实持有与搬运成功率 |
| [RPent](RPENT_AUDIT.md) | 区分运动、感知、效果检查与可选技能调用 | 尚未接入训练好的 VLA，也没有按任务检索成功脚本 |

## 本地验证

在 RUA 根目录执行 `python -m pytest -q agent_harness/tests/test_scene_geometry.py agent_harness/tests/test_motion_evidence.py agent_harness/tests/test_task_plan.py agent_harness/tests/test_structured_tools.py`。测试使用合成传感器和固定回复。历史数据校验与结果保存在独立的评测仓库。本次没有运行新的评测，不能由离线检查推断真实规划偏好、抓取率或终局得分。
