"""Episode-local adaptation of FactoryBench recovery_memory.learn / lookup.

Source: terrense/aubo-rua-mujoco-bench@fb62884ec3b365946e3bff3488eea254a16d69b0
benchmark/pairing/recovery_memory.py:54-82. No physical receipt, hidden
outcome or cross-episode storage. The verified effect here is a *measured
predicate* only. The count refers to transitions, not distinct episodes.
"""

import copy
import hashlib
import json


def identity(obj):
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def lookup(bank, key, tools):
    matches = [v for v in bank if v["context"] == key and v["option"]["skill"] in tools]
    return [
        dict(
            option=copy.deepcopy(v["option"]),
            observed_change=dict(v["effect"]),
            verified_transitions=v["count"],
        )
        for v in matches[-2:]
    ]


def learn(bank, event, action_sent, measured):
    """Require a positive prediction, the same executed candidate, and an
    independently checked next-frame change over the no-action baseline.
    """
    if not event or not measured:
        return None
    for action, trial in zip(event["options"], event["trials"], strict=True):
        if not trial["gain"] or not trial["delta"] or not trial["verified_clone"]:
            continue
        if action != action_sent or action != trial["action"] or trial["after"] != measured:
            continue
        changed = {
            k: measured[k] for k in trial["delta"] if measured[k] != event["context"]["observed"][k]
        }
        if not changed:
            continue
        fingerprint = identity([event["context"], action, changed])
        found = next((m for m in bank if m["id"] == fingerprint), None)
        if not found:
            found = dict(
                id=fingerprint,
                context=copy.deepcopy(event["context"]),
                option=copy.deepcopy(action),
                effect=changed,
                count=0,
            )
            bank.append(found)
        found["count"] += 1
        return fingerprint
    return None
