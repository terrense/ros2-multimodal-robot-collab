# Sensor-only manipulation policy

The reusable policy lives here. A simulator or real robot supplies the calibrated
public RGB pair, end-effector pose, measured finger opening, time remaining and
public instruction. There is no task registry, plan library or scoring hook.

See [sensor evidence, structured tools and planner interfaces](../../docs/SYSTEM1_HARNESS.md).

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

## Metric proposals in live sessions

A live `Session` uses `RUA_CONTROL_INTERFACE=metric` by default. Set it to
`menu` to compare against the earlier transport on the same controller.
Direct construction of `LocalModel` keeps the prior menu default for
reproducible clients. Record the controller revision separately.

1. The vision pass ranks public crops, separates overlapping outlines and
   compares repeated instances against independently localized reference
   objects. An unresolved spatial qualifier produces an uncertain match.
   The language model still sees the raw rankings and spatial evidence.
2. The planner receives the calibrated workspace in millimetres, hand
   state, recent failure stages, remaining budget and frame-local anchors.
   It can propose an off-axis translation or change an RGB grasp's
   position, height and yaw. The compiler checks numeric types, jaw and
   workspace margins, ambiguous image support and budget. Depth-tracked
   contacts remain tied to measured geometry. Unverified placement at
   startup cannot be justified by aperture alone.
3. The same-frame comparison includes two or three physical alternatives.
   The model sees their geometry and predicted outcomes without their
   source labels. A changed observation or altered proposal invalidates
   the comparison. Two invalid metric replies lead to an explicit
   `tool_fallback` event. Use `tool_selection.novel` to distinguish an
   executed alternative from one that was only proposed.
4. During a loaded move the controller brakes thin grasps, checks closure
   every tick and grants extra time only after sustained progress toward
   the target. A partial depth patch may update an already moving track
   for a limited interval. Ambiguity, finger obstruction and stale tracks
   retain their vetoes. A motion receipt alone cannot establish success.

The action vocabulary is still bounded. There is no arbitrary code
execution, free-form robot driver, or open-loop playback of a model plan.
The host performs the physical checks before emitting one command.

For a sparse offline measurement replay, run
`python -m agent_harness.scripts.replay_public_contacts CAPTURE_DIRECTORY`.
Use only recorded public RGB-D packets with their original calibration.
The replay separates natural misses from induced occlusions and compares
against the unperturbed detector, which is a reference measurement without
ground truth. See the [source review](../../docs/SYSTEM1_SOURCES.md).

### Incremental wrist rotation

A subsequent interface revision adds `turn`. It accepts a signed, nonzero
work-frame yaw increment from 5 to 30 degrees with zero translation. The
controller uses measured wrist yaw at dispatch, holds the current position
and jaw command, and checks two consecutive in-tolerance samples. It blocks
turns below 75 mm, near horizontal limits, on a thin pinch, or outside the
downward orientation tolerance. This is not arbitrary-axis dexterous control.
A blocked turn clears the unmet rotation target. The next action must use a
fresh observation.

The second proposal attempt narrows its argument schema after incompatible
offsets, with an independent parser and controller recheck. Existing
measurements at revision `3dd894d` predate these two changes.

## In-place contact and recovery

With the metric interface, the language pass predicts the first intended
operation along with the two visual queries. Only the copied noun phrases
reach the image ranker. The operation is a hint for proposal and comparison.
It cannot directly dispatch a command or identify an object.

A `pick_N` lifts after closing. A `pinch_N` uses the same checked site and
requests `grasp` with the optional integer `lift=0`. Omitting the field keeps
the usual lift. Depth contacts remain locked to measured geometry. RGB
offsets still have to resolve to one region with adequate finger clearance.
For a predicted pull, push or rotation, comparison can include closure
without a lift even if the first proposal was a conventional pickup.

A stable closure in this mode is provisional contact. It earns no lift or
transport credit. While `contact_only` is set the controller accepts waits,
translations of at most 60 mm, guarded wrist turns and explicit opening.
A new grasp or an automatic placement trajectory is blocked. The next
observation includes the execution status. Loss of the gap during guarded
motion or waiting invalidates contact. Joint constraints and contact force
are unobserved, so the policy cannot claim a secure or compliant grip.

Recent stationary translations and redundant jaw commands can be rejected
before dispatch. The planner receives the observed stall and a checked
recovery direction where available. A high start with conflicting silhouette
evidence requires an observed open check before a bounded vertical entry.
Motion, gap and image observations determine these checks across tasks.

For the last six actions, the planner can remember two aligned descents
that stopped at similar heights at least 15 mm above the requested plane.
A repeat at the same lateral site and wrist angle is withheld. A different
angle, a shifted site or a higher goal can still be proposed. A moving
target, changed grip or missing aperture evidence clears the chain. These
are stop measurements, not a map of obstacle surfaces.

## Reconsidering an object after transfer

On a multi-part instruction, a release with supported prior appearance,
a measured mid-gap and a completed opening can trigger a new language
query. The original goal remains visible. A short list of previously
attempted subjects accompanies the next comparison. This list is not a
success signal.

Only the optional query pass removes previously attempted noun phrases
from its input. The language model must return a distinct subject copied
from the original instruction. The next visual comparison starts with
fresh references. If the reply is invalid the previous query survives.
A failed opening, a gap loss or a terminal observation cannot initiate
a subject change. This covers sequential transfers and does not implement
a general task-completion detector.

## Optional visibility probe for simulation

A calibrated simulator adapter can opt into `allow_visibility_probe=True`
when both fingers are out of the initial field of view. A missing aperture
is explicitly represented by `opening=None` and `opening_source="unobserved"`.
The adapter supplies an observation pose in the working frame. The session
can only move laterally toward the centre at a height of at least 180 mm.
Orientation and jaw commands stay at zero. The adapter must preserve the
prior drive targets. The maximum step is 25 mm and the total travel limit
is 240 mm over at most 20 ticks, all charged against the normal horizon.

A stalled or drifting motion, an invalid target or continued absence at
the observation pose ends the attempt. The planner receives no invented
gap and cannot dispatch a blind grasp. The first two-view estimate starts
normal control. A subsequent visibility loss cannot restart this probe.
This bounded simulated motion provides no claim of obstacle clearance or
force sensing.

### Handling frames before the first plan

For a stationary, unloaded, open hand with valid aligned depth, setting
`RUA_EMPTY_VIEW_HOLD_STEPS` to a positive integer enables a single
interruptible wait before the first decision. The default is zero. Every
hold consumes a real control step. The observer checks every frame, retains
at least a third of the horizon and at least 120 ticks for actions, and
hands the current observation to the planner on a region, possible load,
drift or missing depth. The wait cannot restart after planning begins.

The separate simulated camera probe can request up to three stationary
observations at the originally calibrated pose. These share the existing
20-tick cap. They do not start the empty-view wait. During visual
acquisition no gripper drive target is used as evidence of contact.

When ordinary region proposals are empty, the RGB front end checks for a
long, bounded silhouette by separating luminance and chroma from the
background. The camera projection supplies a span estimate. A recovered
region is marked wider than the jaw. The ordinary centre pickup remains
disabled, and any edge contact needs its own evidence.

### Planning from failed motion

The planner can compare a new approach against a recent physical miss using
the requested tool pose, observed endpoint, gripper opening and wrist angle.
Region labels can change between images. The comparison uses geometry over
the two most recent observations and discounts equivalent jaw orientations.
It never equates a completed wrist move with a completed task.

The first proposal accepts continuous parameters. After invalid arguments,
the model must choose an unmodified current tool on retry. If a mixed turn
and translation was rejected, the named component can still be compiled
independently and offered in the comparison. A failed retry cannot dispatch
either component. The comparison receives the physical action it can select.

In simulated absolute pose control, a free translation preserves attitude,
with an 18 mm bound per control step. An explicit camera recovery option
keeps gaps unknown during occlusion. After a hold, only a high, open hand
may retrace its last observed movement. At contact or with a possible load
the drive targets remain unchanged. Two consistent visible samples are
required before resuming. A retreat interrupts the original skill and
requests a fresh plan. Failure to recover within seven controls stops the
session. Both the controller and adapter check these commands.

The design draws on the [RPent primitive interface](https://rpent.readthedocs.io/en/stable/rst_source/guides/configure_primitives.html),
[OpenRUA execution feedback](../../docs/OPENRUA_AUDIT.md) and
[uni-robot-agent sensor checks](../../docs/UNI_AUDIT.md). It implements
local feedback and validation rules in RUA. It does not execute downloaded
task recipes or a second agent.

## Simulation-only vertical contact

Set `RUA_SIM_PRESS=1` on a local simulated metric session to offer a
vertical press. The default arm rejects this operation. The language
model distinguishes downward contact from a lateral push, compares
physical effects with inspection and other tools, and chooses the action.
A wide object's rim grasp and surface center are separate contact sites.

The surface must have a unique image association. Registered depth
requires a measured top. Without depth, a current subject match and a
stereo or monocular height estimate are required. The latter is a
hypothesis. The controller checks clearance, closes at height, requires
three stable empty readings and keeps a budget for retraction and
reopening. A reached pose does not prove contact or task success.
Neither simulation scores nor object IDs are inputs to these checks.

After an open-hand descent stalls near the requested site, a new distant
region matching both subject and receiver can indicate self-occlusion.
With uncertain identity and no confirming metric evidence, this frame
offers vertical retreat and observation before a new lateral approach.
Fresh evidence on the next decision supersedes the temporary restriction.
