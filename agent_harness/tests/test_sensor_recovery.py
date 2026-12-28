"""Offline tests with synthetic public prefixes only. No environment or model."""

import copy
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.manipulation import bank, recovery, rig
from training import counterfactual as clone_verifier


def setUpModule():
    rig.configure("floor")


def grasp(u=500, v=500, height=50, yaw=0):
    return dict(skill="grasp", args=dict(u=u, v=v, height=height, yaw=yaw))


WAIT = dict(skill="wait", args={"steps": 8})


def obs(seq, xyz=(-140, 80, 245), gap=77, carried=False, pixels=0, width=42, remaining=280):
    box = dict(
        u=500,
        v=500,
        z_hint_mm=50,
        xyz_mm=[-66, 0, 50],
        width_mm=width,
        kind="compact",
        width_px=36,
        height_px=36,
    )
    return dict(
        seq=seq,
        data=dict(
            xyz_mm=list(xyz),
            opening_mm=gap,
            remaining=remaining,
            instruction="test",
            regions=[box],
            hand_pixels=pixels,
            carried=carried,
        ),
    )


def turn(view, action=None, alternatives=None):
    chosen = action or grasp()
    return dict(frame=view, action=chosen, options=alternatives or [chosen, WAIT])


def confirmed(seq=2):
    return obs(seq, xyz=(-66, 0, 225), gap=38, carried=True, pixels=400)


def strict(value):
    def bad(_):
        raise AssertionError("noninteger JSON number")

    return json.loads(json.dumps(value, allow_nan=False), parse_float=bad, parse_constant=bad)


class TestMatchedClone(unittest.TestCase):
    def test_upstream_blob(self):
        data = Path(clone_verifier.__file__).read_bytes().replace(b"\r\n", b"\n")
        identifier = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        self.assertEqual(identifier, "21c0033f6f93700d640f90c5097642d07e284082")

    def test_clone_drift_aborts(self):
        original = copy.deepcopy

        def tamper(x):
            clone = original(x)
            if isinstance(clone, recovery._World):
                clone.data["xyz_mm"][2] += 1
            return clone

        with patch.object(recovery, "deepcopy", tamper):
            with self.assertRaises(clone_verifier.UnmatchedClone):
                recovery.compare([], obs(0), [grasp(), WAIT])

    def test_equal_elapsed_unmodified_inputs_no_ranking(self):
        view = obs(0)
        options = [WAIT, grasp(), grasp(530)]
        before = copy.deepcopy((view, options))
        durations = []
        advance = recovery._World.advance

        def spy(world, length):
            durations.append(length)
            advance(world, length)

        with patch.object(recovery._World, "advance", spy):
            result = recovery.compare([], view, options)
        self.assertEqual(before, (view, options))
        self.assertEqual([x["action"] for x in result["branches"]], options)
        self.assertEqual(durations[::2], durations[1::2])
        self.assertEqual(len(durations), 6)
        self.assertEqual(result, strict(result))
        reverse = recovery.compare([], view, options[::-1])
        self.assertEqual(result["branches"], reverse["branches"][::-1])
        self.assertEqual(result["state_hash"], reverse["state_hash"])

    def test_observable_projection(self):
        fake = obs(0)
        fake["data"].update(ground_truth=12, success=True, variant="secret")
        fake["data"]["regions"][0].update(target=True, owner="private")
        self.assertEqual(
            recovery.compare([], obs(0), [grasp()]), recovery.compare([], fake, [grasp()])
        )

    def test_invalid_candidates_and_prefix(self):
        for options in (
            [],
            [WAIT, WAIT],
            [grasp(yaw=91)],
            [grasp(u=1000)],
            [grasp(height=50.5)],
            [grasp(height=True)],
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                recovery.compare([], obs(0), options)
        with self.assertRaises(ValueError):
            recovery.prepare([turn(obs(0))], obs(2))
        with self.assertRaises(ValueError):
            recovery.prepare([turn(obs(0), alternatives=[WAIT])], obs(1))


class TestObservationModel(unittest.TestCase):
    def test_only_empty_closure_penalizes_a_repeat(self):
        outcomes = []
        for gap, category in ((70, "open_after_attempt"), (5, "empty_closure")):
            history = [turn(obs(0))]
            current = obs(1, gap=gap)
            report = recovery.prepare(history, current)
            self.assertTrue(report["suspect"])
            self.assertEqual(report["failures"][0]["suspect"], category)
            self.assertEqual(report["bank_size"], 0)
            outcomes.append(recovery.compare(history, current, [grasp(), WAIT])["branches"][0])
        self.assertGreater(outcomes[0]["score"], 0)
        self.assertEqual(outcomes[0]["empty_repeats"], 0)
        self.assertLess(outcomes[1]["score"], 0)
        self.assertEqual(outcomes[1]["empty_repeats"], 1)
        changed = recovery.compare(history, current, [grasp(yaw=90)])["branches"][0]
        self.assertEqual(changed["empty_repeats"], 0)

    def test_geometry_visibility_and_step_limit(self):
        wide = obs(0, width=120)
        self.assertLess(recovery.compare([], wide, [grasp()])["branches"][0]["score"], 0)
        box = wide["data"]["regions"][0]
        box.update(kind="elongated", width_mm=44, width_px=30, height_px=90)
        side, rotated = recovery.compare([], wide, [grasp(), grasp(yaw=90)])["branches"]
        self.assertGreater(side["score"], rotated["score"])
        wide["data"]["regions"].append(dict(box))
        self.assertEqual(recovery.compare([], wide, [grasp()])["branches"][0]["score"], 0)
        wide["data"]["regions"].clear()
        self.assertEqual(recovery.compare([], wide, [grasp()])["branches"][0]["score"], 0)
        limited = recovery.compare([], obs(0, remaining=4), [grasp()])["branches"][0]
        self.assertGreater(limited["duration_steps"], 4)
        self.assertEqual(limited["compared_steps"], 4)
        self.assertLess(limited["score"], 0)
        move = dict(skill="move", args=dict(x=-350, y=0, z=0))
        self.assertLess(recovery.compare([], obs(0), [move])["branches"][0]["score"], 0)

    def test_predicting_does_not_store(self):
        prior = [turn(obs(0))]
        frame = obs(1)
        a = recovery.prepare(prior, frame)
        forecast = recovery.compare(prior, frame, [grasp(), WAIT])
        self.assertGreater(forecast["branches"][0]["score"], 0)
        self.assertEqual(recovery.prepare(prior, frame), a)
        self.assertEqual(a["accepted"], [])
        self.assertEqual(recovery.prepare([turn(obs(0))], confirmed(1))["accepted"], [])

    def test_positive_entry_requires_actual_transition(self):
        prefix = [turn(obs(0)), turn(obs(1))]
        report = recovery.prepare(prefix, confirmed())
        self.assertEqual(report["bank_size"], 1)
        self.assertEqual(report["accepted"], [1])
        self.assertFalse(report["suspect"])
        self.assertEqual(report, strict(report))
        for changes in (
            dict(opening_mm=1),
            dict(opening_mm=77),
            dict(carried=False),
            dict(hand_pixels=0),
            dict(xyz_mm=[-140, 80, 245]),
            dict(xyz_mm=[-66, 0, 65]),
        ):
            altered = confirmed()
            altered["data"].update(changes)
            self.assertEqual(recovery.prepare(prefix, altered)["accepted"], [])
        ignored = [turn(obs(0)), turn(obs(1), action=WAIT, alternatives=[grasp(), WAIT])]
        self.assertEqual(recovery.prepare(ignored, confirmed())["accepted"], [])
        vetoed = [turn(obs(0)), turn(obs(1, width=180))]
        self.assertEqual(recovery.prepare(vetoed, confirmed())["accepted"], [])

    def test_lookup_is_conditional_and_episode_local(self):
        history = [turn(obs(0)), turn(obs(1)), turn(confirmed())]
        now = obs(3)
        report = recovery.prepare(history, now)
        self.assertEqual(
            report["recalled"],
            [dict(option=grasp(), observed_change={"held": True}, verified_transitions=1)],
        )
        self.assertEqual(recovery.compare(history, now, [grasp(), WAIT])["recalled"], 1)
        self.assertEqual(recovery.prepare(history, obs(3, gap=2))["recalled"], [])
        self.assertEqual(recovery.prepare(history, obs(3, width=99))["recalled"], [])
        self.assertEqual(recovery.prepare([], obs(0))["bank_size"], 0)
        self.assertEqual(len(report["evidence"]), 2)
        self.assertEqual(report["accepted"], [1])

    def test_stroke_recognizes_same_hover_regrasp(self):
        prefix = [turn(obs(0)), turn(obs(1, xyz=(-66, 0, 225)))]
        end = confirmed()
        self.assertEqual(recovery.export_bank(prefix, end), [])
        end["data"]["stroke"] = dict(low_xyz_mm=[-66, 0, 51], lift_mm=174)
        report = recovery.prepare(prefix, end)
        self.assertEqual(report["accepted"], [1])
        self.assertEqual(report["evidence"][-1]["moved_mm"], 0)
        self.assertEqual(report["evidence"][-1]["stroke"]["lift_mm"], 174)
        for low, lift in (
            ([-20, 0, 51], 174),
            ([-66, 0, 51], 80),
            ([-66, 0, 198], 27),
            ([-66, 0, 100], 125),
        ):
            with self.subTest(low=low, lift=lift):
                end["data"]["stroke"] = dict(low_xyz_mm=low, lift_mm=lift)
                self.assertFalse(recovery.export_bank(prefix, end))

    def test_local_support_and_no_cross_episode_bank_input(self):
        prefix = [turn(obs(0)), turn(obs(1))]
        saved = recovery.export_bank(prefix, confirmed())
        self.assertEqual(saved, strict(saved))
        self.assertIn("embodiment", saved[0]["context"])
        self.assertIn("invariant", saved[0]["context"])
        self.assertNotIn("instruction", json.dumps(saved))
        saved[0]["option"]["skill"] = "tampered"
        self.assertEqual(recovery.export_bank(prefix, confirmed())[0]["option"], grasp())
        self.assertEqual(recovery.export_bank([], obs(0)), [])
        # Same local evidence under a slightly shifted pixel target. The stored
        # action stays exact, but the retrieval query is not an exact pixel key.
        near = prefix + [turn(confirmed(), grasp(u=505, v=502, height=53, yaw=7))]
        self.assertEqual(recovery.prepare(near, obs(3, width=46))["recalled"][0]["option"], grasp())
        far = prefix + [turn(confirmed(), grasp(u=600))]
        self.assertFalse(recovery.prepare(far, obs(3))["recalled"])
        self.assertFalse(recovery.prepare(near, obs(3, width=81))["recalled"])

    def test_store_refuses_unverified_or_no_gain(self):
        candidate = dict(
            action=grasp(), after={"held": True}, verified_clone=True, gain=True, delta=["held"]
        )
        event = dict(context={"observed": {"held": False}}, options=[grasp()], trials=[candidate])
        store = []
        for wrong in (dict(gain=False), dict(verified_clone=False), dict(delta=[])):
            changed = dict(event, trials=[dict(candidate, **wrong)])
            self.assertIsNone(bank.learn(store, changed, grasp(), {"held": True}))
        self.assertIsNone(bank.learn(store, event, WAIT, {"held": True}))
        self.assertIsNone(bank.learn(store, event, grasp(), {"held": False}))
        self.assertFalse(store)
        for _ in range(2):
            self.assertTrue(bank.learn(store, event, grasp(), {"held": True}))
        self.assertEqual(len(store), 1)
        self.assertEqual(store[0]["count"], 2)
        self.assertEqual(bank.lookup(store, event["context"], ("wait",)), [])


if __name__ == "__main__":
    unittest.main()
