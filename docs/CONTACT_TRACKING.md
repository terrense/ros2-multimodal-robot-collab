# Picking a moving object with a parallel gripper

The live Session uses fresh camera and gripper samples. All positions are in the configured work frame. The controller sees no task identifiers, object poses, contact pairs or reward.

## Contact proposals and feedback

The [OpenRUA audit](OPENRUA_AUDIT.md) and [Uni audit](UNI_AUDIT.md) describe earlier pinned checkouts. [OpenRUA](https://github.com/terminalworld/OpenRUA) gives coding agents access to native robot interfaces. [Uni's moving-target guide](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/resources/skills/general/gripper/moving-target-control/SKILL.md#L11-L42) emphasizes the environment clock and a fresh contact check during approach. The following changes implement our own, narrower approach to those ideas. No upstream agent was used to produce our scores.

### Following a selected moving contact

A predicted centre carries the timestamp of the last actual measurement. A new image with two compatible patches interrupts the grasp. A stale fit cannot renew itself. At full clearance, after transit has settled, the arm may establish a new descent reference once. This needs eight consecutive measurements at the normal three-tick cadence, a latest sample at most two ticks old, two consistent velocity estimates, no detected finger obstruction and no more than 95 mm of shift. If these checks fail the original reference remains active.

Each reference permits at most 95 mm displacement. A handoff can therefore allow up to 190 mm relative to the first point. The total offset is logged against that first point. A second handoff and a sliding reference are disallowed. The 18-tick age check, the finger check and workspace bounds still apply. Older traces without age and shift fields cannot establish which stop fired.

### When an image menu misses a contact

[Contact proposal](../agent_harness/manipulation/contact_proposal.py) gives the local planner a structured call after a failed close, lift or descent, or when a matched region has no grasp point. The model chooses a work-plane bearing, radius as a percentage of apparent width and jaw angle correction. The controller projects that point into the camera and rejects an invalid action, disputed object role, footprint outside bounds, incompatible region, repeated site, insufficient budget or evidence of a load. A depth view retains the measured tracking path. A text-only model receives region measurements and feedback, not the camera pixels.

A valid but infeasible point can receive one correction request. The model sees its rejected parameters and the geometric reason. Both requests count toward inference usage. Both pass the same admission checks. The receipt's corrected XY replaces the original aim when checking a repeat, and a new projected point must map to just one compatible region. A round silhouette wider than the 77 mm jaw allowance can request a local edge contact even when its original menu contains centre picks. A measured empty closure can reopen for another approach only when the fresh gap agrees with the receipt and no load evidence conflicts.

The two original model proposals remain. A new pinch can use the optional third slot, replacing an extra visual grasp if present. Only a proposal bound to the current decision can proceed to comparison and selection. A new point may be wrong even if the geometry checks pass. Exposure, selection, execution, physical retention and task completion need separate measurements. Set `RUA_CONTACT_REFINEMENT=0` to disable only the extra proposal.

A receiver with sufficient independent visual contrast can survive an unresolved subject relation. Repeated translations with a stable or shrinking supported load prompt a new choice. An open hand above the workspace can propose a bounded vertical entry with unchanged XY. During loaded free motion the controller subtracts up to two measured steps of approach, capped at 10 mm and the remaining distance, from the commanded translation. The measured pose, grip and stability tests are unchanged.

## What a failure means

A closed jaw can be empty immediately, or it can reach the same aperture after a measurable obstruction during lift. The compatibility receipt retains its end-state code. When the transport guard fires during a grasp lift, recovery records `lift_gap_lost` with the initial gap and vertical travel available to the next decision. Only a true empty close gets the empty-site penalty. The exact failed command is still suppressed. Neither a stalled jaw nor end-effector travel proves object motion.

This distinction follows [OpenRUA’s staged grasp verification](https://github.com/terminalworld/OpenRUA/blob/85c0673a4c546c52958339149e69e06cccf6f9ea/openrua/sandbox/workspace/docs/40-patterns.md) and [uni-robot-agent’s evidence checks](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/resources/skills/general/gripper/state-verification/SKILL.md). See [source attribution](SYSTEM1_SOURCES.md) for the existing opening tracker. The role check and depth tracker here are original implementations.

## Before closure

* When the two copied noun phrases independently match different image regions, the planner withholds contacts unique to the receiving region. Release remains available with a load signal. If only the destination matches and depth is present, a measured contact can still survive. The next image resets this decision. No names or coordinates are held across scenes.
* If distinct phrases select the same silhouette and registered depth is available, a region with no measured pinch and weak stereo support cannot justify a pick by itself. Preserve shared contacts supported by a separate region. This may defer a real object whose depth was missed. RGB-only menus are unchanged by this check.
* A tracking stop records the age of the last usable motion estimate in ticks and the rejected total displacement in micrometres. Separate flags distinguish age over 18 ticks from shift over 95 mm relative to the active reference. Both may apply. The accepted correction remains separate. Older receipts containing only `track_expired` do not identify which limit fired.
* Tracking starts only for an exact depth proposal chosen by the planner. The arm samples registered depth every third control reply. Width, top, jaw angle and displacement must be compatible. Ambiguous associations terminate tracking.
* During the first horizontal transit, five or more samples are needed. The controller can redirect an in-flight command as soon as the fit is supported. The last observation time carries over to descent. The linear fit uses at most twelve recent detections, a maximum residual of 3 mm and a speed band of 0.4–2 mm per control tick. These are engineering heuristics. A static or unresolved fit follows the ordinary hover path.
* A moving fit realigns above the work surface, then updates the descent target with a three-tick lead. Long occlusions and corrections beyond 95 mm interrupt motion. Workspace limits, grip thresholds, two-sample arrival checks and remaining-budget checks still apply.
* The controller projects two open-finger strips along the measured jaw axis. Five spatially distributed depth samples at contact height in either strip are evidence of obstruction. A blocked initial strip withholds the proposal. Two successive blocked updates interrupt motion before closure. Missing or high depth samples cannot certify free space.
* When a physical depth pinch is obstructed, the subject is unresolved and two distinct roles are present, a silhouette alone cannot replace that pinch. Independent stereo support or a clear depth proposal can still be offered. A new frame with no blocked contact clears this restriction. This can also delay a genuine grasp in clutter when an unrelated blocked contact is visible.
* After two free moves with matching held appearance and a shrinking aperture, the menu withholds another repetition or return to a just-visited position for one choice when a release is available. The model still chooses. Release is never automatic.

Fixed-rate sensor feedback is assumed. Sudden reversals, clutter with identical profiles, bad camera calibration and side grasps remain limitations. RGB-only adapters do not run the depth tracker. A selected grasp still needs independent identity and hold verification. A depth fit cannot read an object label.

After two repeated open-jaw moves, a depth view with detected regions but no eligible pick can also trigger the repeat veto. The model retains other views and a short inspection, plus a 20-tick dwell if the budget permits. A different axis may still consume decisions.

## Disambiguating repeated appearances

The language extractor copies the subject and destination from the instruction. The RGB observer can also use a qualifier immediately following the subject. It recognizes proximity phrases and a two-reference “between” relation when one reference matches the destination. This narrow grammar abstains on unfamiliar wording.

* Compare the current CLIP crops to the top subject crop. Look for multiple nonoverlapping detections with similar width and embedding. Remove duplicate and merged outlines within the comparison only.
* Estimate a separate receiving surface by comparing destination and subject scores. Rank possible pairs by distance to a reference or to the middle of the segment joining two references, penalizing weak appearance matches. These are heuristic costs, not calibrated probabilities.
* For a separated winner with eligible contacts, withhold conflicting grasp locations for this frame only. Alternate contacts, free motion and inspection are still model choices. Insufficient evidence leaves the ordinary menu intact.
* During a supported rim hold, re-detect the receiving surface near the previous metric estimate. Apply the lateral displacement from the original object centre to the grasp to the release proposal. This assumes a fixed wrist yaw, a static destination and no slip. Occlusion or loss of appearance evidence disables the correction.

The pose estimate can be wrong when the crop merges nearby objects or contains reflections. Validate the outcome independently. No native label, scene index or success signal enters proposal selection.

### Rejecting a visibly different label

If the extracted subject ends in a single digit and occurs literally in the instruction, the arm can check that identifier against the [wrist view](../agent_harness/manipulation/printed_label.py) during descent. Two consecutive readings of the same different digit within 15 mm of lateral alignment interrupt descent before closing. A missing or unaligned frame breaks agreement. The planner sees a conflict and the receipt records the control tick. A match never overrides another stop. An unreadable label adds no evidence.

This reader compares a single upright dark glyph on a bright panel with synthetic OpenCV fonts. It can confuse letter shapes or read a neighbouring label. It cannot infer a hidden number or match a parcel across views. An aborted approach does not establish that the next choice will be correct.

When a label conflict coincides with a unique registered depth patch within 15 mm of the current contact, RUA can withhold that patch's grasps for up to 36 control ticks. Every three ticks a new sample must satisfy the existing width, top height, yaw and centre-motion checks. Every decision needs a unique current depth association. Missing measurements, ambiguity, reduced aperture and expiry clear the exclusion. The check follows a measured patch across pixel changes. It does not blacklist a position, suppress other objects or assert the rejected object's identity. The policy log records whether it applied the exclusion.

## Closure and residual loads

Before proposing a grasp the public menu checks that the whole lateral acceptance disk fits inside the workspace. This reduces sensitivity to small edge errors. It does not assert collision clearance.

For a grasp the controller first sends its usual 13 closing commands. A measured gap in the load band still shrinking monotonically by more than the tracker tolerance over the last three samples delays launch by up to five stationary closing ticks. Each tick requires room for the nominal lift. A persistently shrinking gap aborts the launch. An empty gap, a standalone close and an opening request keep their original gates. A plateau is only a reason to try the lift.

After launch, a guarded move or placement stopping at a residual 1–5 mm gap records `transport_gap_unverified` in recovery. The actuator stops on the very first contradictory measurement. Neither loss nor retention is established. If appearance or silhouette evidence conflicts and two or more ticks remain, the grounded planner can select a one-tick or longer stationary inspection. The following observation must supply fresh evidence. No drop, grasp success or positive memory write is inferred.

## Joint-limited motion

The optional `ik.joint_target` allocator accepts a geometric Jacobian and joint limits from an adapter. It linearizes at the measured joints and enforces the slew window around the preceding command. When the nominal damped least-squares solution is infeasible, it solves the bounded problem over all available joints. The 0.20 radian scale controls the nominal step. Actual per-axis bounds come from the caller. The allocator does not check collisions or certify arrival. The Arm still checks measured motion and can stop a blocked retreat.

Run `python -m pytest agent_harness/tests/test_depth.py agent_harness/tests/test_grounding.py agent_harness/tests/test_lift_launch.py agent_harness/tests/test_jaw_feedback.py` for analytic camera, failure-memory and actuator regressions.
