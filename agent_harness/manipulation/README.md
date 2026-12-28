# Sensor-only manipulation policy

The reusable policy lives here. A simulator or real robot supplies the calibrated
public RGB pair, end-effector pose, measured finger opening, time remaining and
public instruction. There is no task registry, plan library or scoring hook.

* Configure the public rig once before every episode. Use a separate process for
  concurrent robots. Normalize each raw measurement once. The shared controller
  emits one bounded 7-D OSC command at a time and accepts the next reading.
* `episode.main` runs a single isolated JSON-lines session. The RUA path uses
  ClosedLoop, per-instance HostedModelPolicy transport, ToolClient and a new
  ExecutionLedger. A receipt confirms dispatch only. The direct ablation shares
  the RGB front end, skill controller, instructions and two-action context.
* `reason` asks the model for independent options, evaluates their consequences
  with `recovery`, then asks the model to choose. `training.counterfactual` verifies
  copies of the local observation model only. The approximate one-step geometric
  estimates cannot certify dynamics or task success.
* `bank` admits a local grasp recovery only after a measured abnormality, an
  expected improvement relative to holding, matching action and sensor evidence.
  All bank queries are derived from the same episode prefix. No evaluation-to-
  evaluation learning. The present positive predicate is supported grasp only.
* Calibration supports four static installations of a parallel gripper.
  The RGB mask and inferred planar heights may be inaccurate. The action set
  has no general six-degree-of-freedom trajectory generator. This is simulation
  research code. It does not send ROS messages or enable real robot commands.

Run from the repository root using Python 3.12 with NumPy, SciPy, OpenCV and Pillow.

```sh
python -m pytest agent_harness/tests/test_rig.py agent_harness/tests/test_sensor_recovery.py
```
