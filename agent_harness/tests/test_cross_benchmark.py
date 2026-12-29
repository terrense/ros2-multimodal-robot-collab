"""Exercise the real RUA loop and ledger against deterministic sensor doubles."""

import json
import tempfile

import numpy as np

from agent_harness.manipulation import grounding, rig
from agent_harness.manipulation.session import Session


class Recorder:
    def __init__(self):
        self.calls = []

    def phrases(self, instruction):
        self.calls.append("language")
        return {"subject": "item", "destination": ""}

    def transact(self, stage, payload):
        self.calls.append(stage)
        _, context, _ = grounding.prepare(stage, payload)
        assert "memory" in payload
        if stage == "proposal":
            first = "wait"
            second = next(key for key in context["actions"] if key != "wait")
            reply = {"first": first, "second": second}
        else:
            assert len(payload["comparison"]["branches"]) >= 2
            reply = {"first": "wait"}
        return grounding.expand(stage, payload, json.dumps(reply))


def test_persistent_loop():
    rig.configure("suite_table")
    try:
        image = np.full((256, 256, 3), 167, np.uint8)
        sensors = dict(
            pos=np.array([0.0, 0.0, 0.15]),
            quat=np.array([1.0, 0.0, 0.0, 0.0]),
            opening=0.08,
            images=(image, image.copy()),
        )
        model = Recorder()
        with tempfile.TemporaryDirectory() as d:
            session = Session("Move item.", 60, model=model, engine=object(), directory=d, turns=2)
            try:
                for _ in range(61):
                    osc = session.step(sensors)
                    if osc is None:
                        break
                    assert osc.shape == (7,)
            finally:
                session.close()
            assert model.calls == ["language", "proposal", "selection", "proposal", "selection"]
            assert len(session.backend.history) == 2
            assert session.backend.history[1]["frame"]["data"]["execution"]["skill"] == "wait"
            assert (session.path / "ledger.sqlite").stat().st_size
            assert session.remaining > 0
            events = [
                json.loads(line)
                for line in (session.path / "events.jsonl").read_text().splitlines()
            ]
            assert [e["event"] for e in events].count("motion") == 2
            assert [e["receipts"] for e in events if e["event"] == "loop_end"] == [2]
    finally:
        rig.configure("floor")
