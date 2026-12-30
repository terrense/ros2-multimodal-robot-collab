# Measured motion feedback

`agent_harness.manipulation.tracking` is a dependency-free feedback module. It reads measured samples and never dispatches commands. Native drivers own axis mapping, FK, pad-gap calibration, timestamps, contact checks and confirmation of a stop. The caller must maintain one joint order across targets, measurements and velocities. No robot profile, planner or grasp success is inferred from these functions.

## Source review

| Source pinned for this review | Classification | Scope and verification |
| --- | --- | --- |
| [Uni](https://github.com/Open-RUA/uni-robot-agent/tree/96c72ba9dc6f840deac8ff5cba001c91f4100bd2) `uni_robot_agent/tools/gripper/{pose,motion,opening}.py` | adapted with provenance | Normalized quaternion distance, fixed-goal PoseTracker hold, divergence and four-sample progress checks, and eight-sample metric OpeningTracker. Tests cover hold drift, q versus −q, stalls, invalid inputs, abstention and rejected steps. [MIT notice](../third_party/UNI_LICENSE.txt) |
| Uni `tools/scene/{geometry,triangulation,perception}.py` under the same package | reviewed only | Explicit pixel correspondences and depth projection need calibrated synchronized views. RUA already provides sensor-only plane sweep and contact proposals in [geometry3d.py](../agent_harness/manipulation/geometry3d.py). Keep one implementation. No SAM model, depth service or upstream perception runtime tested. |
| Uni `integrations/prepared_episode.py`, `execution/replanning.py` | inspired only | Reviewed session acknowledgements and interruption semantics. RUA retains its existing contracts, snapshot binding and scheduler. |
| [ORA](https://github.com/fast-rua/ORA/tree/ccd1801ebec262ad5764af163519c14260c943a4) `ora/environment/controllers/{motion_transaction,plan_validation,motion_planner,depth_world,motion_retime}.py` | incompatible with AUBO out of the box | MotionPlannerClient's ROBOTS table has franka_panda, arx_x5, aloha_agilex, franka_robotiq and yam_linear_4310. No validated AUBO URDF, link spheres, joint/velocity limits, tool frame, gripper mapping, retimer or planner worker. No planner code imported. |
| ORA `ora/agent/toolkit/tools/grasp_plan/{tool,_reach,_jaw}.py`, `ora/agent/toolkit/host/grasp/{compiler_registry,proposers,contact_graspnet_client}.py` | incompatible with AUBO out of the box | Candidate compilation needs an embodiment-specific grasp compiler, camera profile and IK evidence. No network service, weights or GPU planner executed. Retain the upstream [Apache-2.0 license](https://github.com/fast-rua/ORA/blob/ccd1801ebec262ad5764af163519c14260c943a4/LICENSE) and [third-party notices](https://github.com/fast-rua/ORA/blob/ccd1801ebec262ad5764af163519c14260c943a4/NOTICE) with any future reuse. |

Changes from Uni are restricted to a stdlib implementation using canonical xyzw, an explicit SI target and measured pad gap, bounded history, and removal of command generation, remote services and the upstream execution loop. The first pose sample initializes the progress comparison. No default arm tolerance is assumed. `joint_feedback` is local RUA code. It measures the worst joint residual without wrapping across mechanical limits and independently reports the maximum absolute speed. The `stopped` field describes one sample. Require a controller acknowledgement, a sustained low-speed window and a new observation before resuming motion.

## Verification

Run from the Core checkout with Python 3.11 or newer.

```sh
python -B -m unittest discover -s agent_harness/tests -p test_tracking.py -v
python -m pytest -q --strict-markers agent_harness/tests/test_tracking.py agent_harness/tests/test_geometry3d.py agent_harness/tests/test_decision_versions.py agent_harness/tests/test_feedback.py agent_harness/tests/test_motion_progress.py
```

The first run uses only the standard library. The second uses `requirements-core.txt`. Native AUBO results belong to FactoryBench. This source review does not establish hardware support, collision freedom or task scores.

## Observation-bound execution

This iteration applies three ideas using RUA's existing public sensors and
motion interface. The new modules contain independent implementations.

* [OpenRUA device descriptions](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace.py)
  and [depth projection](https://github.com/terminalworld/OpenRUA/blob/be7eb6b01cd16ac0b9d55b747fb69008b7e4e601/openrua/sandbox/workspace/tools/perception/px2world.py)
  motivated the explicit work frame, numeric offsets and distinction between
  RGB hypotheses and depth-supported contacts in [metric_policy.py](../agent_harness/manipulation/metric_policy.py).
* [Uni replanning](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/execution/replanning.py)
  informed the requirement for new measurements after a failed action,
  a single-use comparison and the separation between a dispatched command,
  measured motion and verified task outcome.
* [ORA motion transactions](https://github.com/fast-rua/ORA/blob/ccd1801ebec262ad5764af163519c14260c943a4/ora/environment/controllers/motion_transaction.py)
  informed the trajectory checks in [arm.py](../agent_harness/manipulation/arm.py).
  RUA uses measured progress to bound additional travel and restricts
  thin-load acceleration. It has no environment collision oracle.

The [interface guide](../agent_harness/manipulation/README.md) explains what
the model can request and how to run the menu ablation. This review supplies
design provenance only. It does not measure any upstream agent's performance.
