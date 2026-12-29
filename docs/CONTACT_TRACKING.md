# Picking a moving object with a parallel gripper

The live Session uses fresh camera and gripper samples. All positions are in the configured work frame. The controller sees no task identifiers, object poses, contact pairs or reward.

## What a failure means

A closed jaw can be empty immediately, or it can reach the same aperture after a measurable obstruction during lift. The compatibility receipt retains its end-state code. When the transport guard fires during a grasp lift, recovery records `lift_gap_lost` with the initial gap and vertical travel available to the next decision. Only a true empty close gets the empty-site penalty. The exact failed command is still suppressed. Neither a stalled jaw nor end-effector travel proves object motion.

This distinction follows [OpenRUA’s staged grasp verification](https://github.com/terminalworld/OpenRUA/blob/85c0673a4c546c52958339149e69e06cccf6f9ea/openrua/sandbox/workspace/docs/40-patterns.md) and [uni-robot-agent’s evidence checks](https://github.com/Open-RUA/uni-robot-agent/blob/96c72ba9dc6f840deac8ff5cba001c91f4100bd2/uni_robot_agent/resources/skills/general/gripper/state-verification/SKILL.md). See [source attribution](SYSTEM1_SOURCES.md) for the existing opening tracker. The role check and depth tracker here are original implementations.

## Before closure

* When the two copied noun phrases independently match different image regions, the planner withholds contacts unique to the receiving region. Release remains available with a load signal. If only the destination matches and depth is present, a measured contact can still survive. The next image resets this decision. No names or coordinates are held across scenes.
* Tracking starts only for an exact depth proposal chosen by the planner. The arm samples registered depth every third control reply. Width, top, jaw angle and displacement must be compatible. Ambiguous associations terminate tracking.
* At hover, five or more samples are needed. The linear fit uses at most twelve recent detections, a maximum residual of 3 mm and a speed band of 0.4–2 mm per control tick. These are engineering heuristics. A static or unresolved fit follows the ordinary hover path.
* A moving fit first realigns above the work surface, then updates the descent target with a three-tick lead. Long occlusions and corrections beyond 95 mm interrupt motion. Workspace limits, grip thresholds, two-sample arrival checks and remaining-budget checks still apply.
* The controller projects two open-finger strips along the measured jaw axis. Five spatially distributed depth samples at contact height in either strip are evidence of obstruction. A blocked initial strip withholds the proposal. Two successive blocked updates interrupt motion before closure. Missing or high depth samples cannot certify free space.
* When a physical depth pinch is obstructed, the subject is unresolved and two distinct roles are present, a silhouette alone cannot replace that pinch. Independent stereo support or a clear depth proposal can still be offered. A new frame with no blocked contact clears this restriction. This can also delay a genuine grasp in clutter when an unrelated blocked contact is visible.
* After two free moves with matching held appearance and a shrinking aperture, the menu withholds another repetition or return to a just-visited position for one choice when a release is available. The model still chooses. Release is never automatic.

Fixed-rate sensor feedback is assumed. Sudden reversals, clutter with identical profiles, bad camera calibration and side grasps remain limitations. RGB-only adapters do not run the depth tracker. A selected grasp still needs independent identity and hold verification. A depth fit cannot read an object label.

## Closure and residual loads

Before proposing a grasp the public menu checks that the whole lateral acceptance disk fits inside the workspace. This reduces sensitivity to small edge errors. It does not assert collision clearance.

For a grasp the controller first sends its usual 13 closing commands. A measured gap in the load band still shrinking monotonically by more than the tracker tolerance over the last three samples delays launch by up to five stationary closing ticks. Each tick requires room for the nominal lift. A persistently shrinking gap aborts the launch. An empty gap, a standalone close and an opening request keep their original gates. A plateau is only a reason to try the lift.

After launch, a guarded move or placement stopping at a residual 1–5 mm gap records `transport_gap_unverified` in recovery. The actuator stops on the very first contradictory measurement. Neither loss nor retention is established. If appearance or silhouette evidence conflicts and two or more ticks remain, the grounded planner can select a one-tick or longer stationary inspection. The following observation must supply fresh evidence. No drop, grasp success or positive memory write is inferred.

## Joint-limited motion

The optional `ik.joint_target` allocator accepts a geometric Jacobian and joint limits from an adapter. It linearizes at the measured joints and enforces the slew window around the preceding command. When the nominal damped least-squares solution is infeasible, it solves the bounded problem over all available joints. The 0.20 radian scale controls the nominal step. Actual per-axis bounds come from the caller. The allocator does not check collisions or certify arrival. The Arm still checks measured motion and can stop a blocked retreat.

Run `python -m pytest agent_harness/tests/test_depth.py agent_harness/tests/test_grounding.py agent_harness/tests/test_lift_launch.py agent_harness/tests/test_jaw_feedback.py` for analytic camera, failure-memory and actuator regressions.
