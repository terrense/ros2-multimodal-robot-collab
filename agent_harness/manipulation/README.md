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
* Calibration supports five static installations of a parallel gripper.
  See `python -B -m agent_harness.scripts.inspect_station --help` for public profiles.
  The RGB mask and inferred planar heights may be inaccurate. The action set
  has no general six-degree-of-freedom trajectory generator. This is simulation
  research code. It does not send ROS messages or enable real robot commands.

Run from the repository root using Python 3.12 with NumPy, SciPy, OpenCV and Pillow.

```sh
python -m pytest agent_harness/tests/test_rig.py agent_harness/tests/test_sensor_recovery.py
```

## Sensor reliability branch

* A call to Arm.execute gets a remaining control budget. Read Arm.receipt after
  the generator stops. Dispatch through ToolClient and measured completion are
  different signals. Pass the detached report as data.execution in the next
  public observation. The trusted adapter owns this field. Never copy a judge
  result, collision state, body name or pose into it.
* The public support-plane heights for the living and study rigs are 436.76 mm
  and 885.13 mm. The visual proposals include contour-derived landing centres
  and edge pinches on wide silhouettes. A rectangle may contain more than one
  object. No proposal is an identity label or a grasp guarantee.
* The memory bank is local to one episode. A retry must follow a failed grasp
  and stay within 35 mm of its old projected position with a single compatible
  visual region on both frames. This vetoes unrelated transitions. A match is
  still only evidence of a local hold. There is no cross-episode recall.
* compact.py is an opt-in interface for a small model. Direct and RUA clients
  use the same finite action vocabulary. RUA can hide recently blocked commands,
  a pinch while carrying, or an empty transport at proposal time. Two distinct
  proposals must come from the model. Both remain selectable even if one has a
  negative geometric score. This is a different interface from free integer
  arguments and must be reported separately.

## Grounded vision interface

Use an instance of grounding.Observer per episode. Pass a local semantic.Semantic
to enable text scoring. Use None to keep RGB geometry alone. The selected
region must be resolved against the frame where the action was issued.
remember stores only the chosen public patch and measured sensors. enrich
compares the current patch with that saved evidence. The measured opening can clear the reference. A release request alone cannot. A positive appearance comparison is evidence of continuity, not a
semantic ground-truth check. The policy can still carry the wrong object.

The shared grasp generator enumerates at most three single-step candidates.
Angles are in degrees, contact heights are in mm. The stereo estimate is
conditional on texture and camera overlap. Read stereo_confidence as a
diagnostic quality indicator, not a calibrated probability.

To verify already installed assets without fetching files, run
`python -B -m agent_harness.scripts.inspect_station --profile floor --weights D:/RUA/models/vision`.
Use Semantic.rank for actual candidate scores. See [validation](../../docs/HARNESS_PROGRESS.md)
for the distinction between replay, simulation and offline regression tests.
