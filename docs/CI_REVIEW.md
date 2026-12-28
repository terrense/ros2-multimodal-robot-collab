# RUA 主库 CI 审计

本文针对下表列出的三个历史提交。检查记录以 GitHub Actions 的具体运行和失败步骤为准，后续分支更新可能产生新的结果。

## 历史失败

| 代码 | 已通过 | 失败及直接证据 |
| --- | --- | --- |
| [旧 main · 1e33bea](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/45638279735) | Ruff、Python、harness 测试及[容器构建](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/45638279884) | [ROS 2 实时标定](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/45638279735/job/139289697029)未采得预期的无进展故障。 |
| [PR #11 · ca42ca4](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/52326635543) | Python 与 harness 测试 | [Ruff 报告 47 项](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/52326635543/job/161834731794)，[ROS 2 标定](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/52326635543/job/161834876807)与旧主分支同症状。 |
| [PR #12 · fe062b6](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/52328673855) | Python 测试 | [Ruff 报告 73 项](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/52328673855/job/161841763214)，[视觉回归失败](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/52328673855/job/161841763833)，[ROS 2 标定](https://github.com/terrense/ros2-multimodal-robot-collab/actions/runs/52328673855/job/161841948853)与旧主分支同症状。 |

三个 ROS 2 作业都在 `Calibration probe against the live stack` 失败。日志显示，前往 `tool_shelf` 的导航已经失败，任务未完成预定的交接区占用实验，`no_progress` 探针没有可用测量。仅凭这些记录无法确定导航失败的更底层原因。旧仿真分支若继续维护，应先修复货架导航或其前置条件，再验证故障是否触发并重跑探针。该问题早于两份 PR。保留历史失败记录，不能据此宣称 ROS 2 实机或仿真已通过。

PR #12 的 `test_dark_plane_proposals` 导入 `agent_harness/manipulation/rgb.py` 时找不到 `cv2`。旧 CI 的 `pytest.ini` 还将根目录默认收集范围限制在 `tests`，因此单看 Python 作业会漏掉独立的 harness 作业。两个 PR 的静态检查也都未过，需分别处理。

| Ruff 0.17.4 | #11 | #12 | 修复原则 |
| --- | ---: | ---: | --- |
| E701 | 18 | 38 | 展开单行复合语句。 |
| I001、E401 | 9 | 13 | 整理排序，拆分逗号连接的导入。 |
| E721 | 11 | 11 | 协议要求严格整数时用 `type(value) is int`，避免将布尔值当整数。 |
| B905 | 6 | 8 | 声明成对序列是否必须等长，传感器和候选配对要检测长度不符。 |
| E741、F401 | 3 | 3 | 命名体现含义，清除未使用的导入。 |

## 核心项目的检查范围

核心流程保留 Ruff 原规则族和原有 E501 例外。独立运行 Python 3.11 和 3.12 两组 CPU 测试，检查依赖一致性、原生库导入、公开传感器工具、重规划相关状态、负例与契约、命令行输出回归。直接依赖版本固定在 `requirements-core.txt`。CI 不需要付费 API、模型密钥、下载视觉权重、ROS 2 服务或仿真器。

执行器的真实 ROS 2 并发测试依赖 `rclpy` 与已构建的消息接口。核心 CI 只允许这个模块因缺少 `rclpy` 而跳过，其他跳过会在 JUnit 检查中失败。保留旧仿真工作流及场景的历史版本以便独立复现。核心 CI 只检验代码契约及离线行为，模型权重可用性、LIBERO 任务成功率、现场设备联调需分别验证。

## 本地复查

在独立虚拟环境中，从核心仓库根目录运行以下命令。

```sh
python -m pip install -r requirements-core.txt
python -m pip check
ruff check .
python -m pytest agent_harness/tests tests -ra --strict-markers --junitxml=core-results.xml
```

测试时可核对跳过原因，检查是否遗漏了视觉或控制依赖。合并状态与工作流结果分别记录。若后续更新主分支保护规则，需要确认检查名称与新工作流一致。
