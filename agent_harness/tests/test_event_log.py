"""The sensor and planner threads share one JSONL file per session."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

from agent_harness.manipulation.session import Session


def test_session_log_has_one_complete_row_per_concurrent_call(tmp_path):
    session = Session("observe", 2, model=object(), engine=object(), directory=tmp_path)
    barrier = threading.Barrier(2, timeout=5)

    def worker(number):
        for index in range(24):
            barrier.wait()
            session.log("sample", worker=number, index=index, payload="x" * (1 + number * 1000))

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(worker, (0, 1)))
    finally:
        session.close()
    records = (session.path / "events.jsonl").read_text(encoding="utf8").splitlines()
    events = [json.loads(row) for row in records]
    assert events[0]["event"] == "begin" and events[-1]["event"] == "end"
    assert len(events) == 50
    assert {(row["worker"], row["index"]) for row in events[1:-1]} == {
        (worker, index) for worker in (0, 1) for index in range(24)
    }
