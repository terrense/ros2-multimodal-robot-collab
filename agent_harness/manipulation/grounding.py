"""Portable sensor transforms and constrained model choices. No benchmark imports."""

import json
import re

from . import compact, protocol


def language_request(instruction):
    schema = {
        "type": "object",
        "properties": {k: {"type": "string"} for k in ("subject", "destination")},
        "required": ["subject", "destination"],
        "additionalProperties": False,
    }
    return (
        "Extract two short noun phrases copied exactly from the request, without articles. "
        "subject = item to manipulate, omitting relative clauses and spatial context. "
        "destination = intended goal object or location. Empty string if absent.",
        instruction,
        schema,
    )


def queries(instruction, reply):
    data = protocol.parse(reply)
    if type(data) is not dict or set(data) != {"subject", "destination"}:
        raise ValueError("malformed mention extraction")
    cleaned = {}
    for name, value in data.items():
        if not isinstance(value, str):
            raise ValueError("invalid phrase")
        value = re.sub(r"^(the|a|an) +", "", value.lower().strip())
        cleaned[name] = value if value in instruction.lower() and len(value) <= 72 else ""
    return cleaned


class Observer:
    """Stateless images in, episode-local visual comparisons out.

    Keep full estimates in the observation without promoting uncertain identities to facts.
    """

    def __init__(self, engine, phrases):
        self.engine = engine
        self.phrases = phrases
        self.reference = None
        self.identity = None

    def remember(self, sensors, data, action):
        if action["skill"] == "grasp":
            self.reference = None
            self.identity = None
            a = action["args"]
            for region in data["regions"]:
                if a in region.get("grasp_hypotheses", []):
                    self.reference = (sensors, region)
                    break
        elif action["skill"] in ("open", "release"):
            self.reference = None
            self.identity = None

    def enrich(self, sensors, data):
        from . import geometry3d

        geometry3d.augment(sensors, data["regions"])
        if self.engine is None:
            return
        data["language"] = dict(self.phrases)
        data["matches"] = {}
        for role, phrase in self.phrases.items():
            if phrase and data["regions"]:
                data["matches"][role] = self.engine.rank(sensors, data["regions"], phrase)
        if self.reference is not None:
            before, region = self.reference
            if 5 < data["opening_mm"] < 70:
                self.identity = self.engine.verify(
                    before, sensors, region, self.phrases.get("subject", "")
                )
            else:
                self.identity = {"status": "uncertain"}
                self.reference = None
        if self.identity is not None:
            data["identity"] = self.identity


def actions(request):
    data = request["view"]["data"]
    result = {}
    for r in data["regions"]:
        key = str(r["id"])
        for i, p in enumerate(r.get("grasp_hypotheses", [])[:3]):
            result[("grasp_" if i == 0 else f"angle{i}_") + key] = dict(skill="grasp", args=p)
        goal = r.get("surface") or dict(u=r["u"], v=r["v"], height=r["z_hint_mm"], clearance=95)
        result["release_" + key] = dict(skill="release", args=goal)
    for key, action in compact.catalog(dict(data, regions=[])).items():
        result[key] = action
    allowed = {}
    memory = request.get("memory")
    for name, action in result.items():
        protocol.interpret(json.dumps(action))
        if action in allowed.values():
            continue
        if memory is not None:
            load = compact.hold_state(data)
            if action["skill"] == "grasp" and load in {"supported", "uncertain"}:
                continue
            if action["skill"] == "release" and not 5 < data["opening_mm"] < 70:
                continue
            if any(
                f["action"] == action
                and f["suspect"]
                in {
                    "blocked",
                    "timeout",
                    "out_of_bounds",
                    "no_motion",
                    "insufficient_budget",
                    "empty_closure",
                }
                for f in memory["failures"][-2:]
            ):
                continue
        allowed[name] = action
    if len(allowed) < 2:
        raise ValueError("insufficient independent actions")
    return allowed


def menu(request):
    available = actions(request)
    # List the visual evidence without supplying trajectories or assigning object classes.
    d = request["view"]["data"]
    evidence = {}
    for role, match in d.get("matches", {}).items():
        evidence[role] = [item["id"] for item in match["ranking"][:3]]
    return available, evidence


def prepare(stage, request):
    choices, evidence = menu(request)
    data = request["view"]["data"]
    context = dict(
        goal=data["instruction"],
        load=compact.hold_state(data),
        gap_mm=data["opening_mm"],
        previous=data.get("execution", {}).get("status", "none"),
        remaining=data["remaining"],
    )
    if request["history"]:
        context["last_action"] = request["history"][-1]["action"]
    if "memory" in request:
        context["visible_phrases"] = data.get("language", {})
        context["CLIP_region_ranking"] = evidence
        context["object_matches"] = {
            role: [
                dict(region=i, commands=[k for k in choices if k.endswith("_" + str(i))])
                for i in ids[:2]
            ]
            for role, ids in evidence.items()
        }
        context["appearance"] = data.get("identity", {}).get("status", "unknown")
        m = request["memory"]
        context["failures"] = [e["suspect"] for e in m["failures"]]
        context["recalled"] = m["recalled"]
    keys = ["first", "second"] if stage == "proposal" else ["first"]
    if stage == "selection":
        alts = request["comparison"]["branches"]
        names = [next(k for k, a in choices.items() if a == b["action"]) for b in alts]
        context["estimates"] = [
            dict(name=n, geometry=b["score"], cost=b["duration_steps"], note=b["outcome"])
            for b, n in zip(alts, names, strict=True)
        ]
    else:
        names = list(choices)
    context["actions"] = names
    system = (
        "Robot. Image IDs are current regions. Choose the most useful action for the goal. "
        "grasp_N lifts item N, angle1_N and angle2_N try alternative grips. release_N transports and drops the current load at N. "
        "open/close act in place. move shifts 60 mm. Grip open 77, empty 0 mm. "
        "Rankings are uncertain. No sequence. Return JSON only."
    )
    if stage == "proposal":
        system += " Propose two different actions to accomplish the goal now. Use the visual matches if relevant."
        schema = {
            "oneOf": [
                dict(
                    type="object",
                    additionalProperties=False,
                    required=keys,
                    properties=dict(
                        first=dict(type="string", enum=[k]),
                        second=dict(type="string", enum=[n for n in names if n != k]),
                    ),
                )
                for k in names
            ]
        }
    else:
        schema = dict(
            type="object",
            additionalProperties=False,
            required=keys,
            properties={"first": dict(type="string", enum=names)},
        )
    return system, context, schema


def expand(stage, request, reply):
    obj = protocol.parse(reply)
    vocabulary = actions(request)
    keys = ["first", "second"] if stage == "proposal" else ["first"]
    if (
        not isinstance(obj, dict)
        or set(obj) != set(keys)
        or not all(type(obj[k]) is str and obj[k] in vocabulary for k in keys)
    ):
        raise ValueError("invalid model reply")
    if len(set(obj.values())) != len(keys):
        raise ValueError("duplicate action")
    chosen = [vocabulary[obj[k]] for k in keys]
    if stage == "proposal":
        return json.dumps(dict(options=chosen))
    if stage == "selection":
        return json.dumps(dict(selected=request["proposed"].index(chosen[0]), reason=obj["first"]))
    if stage != "direct":
        raise ValueError("unknown stage")
    return json.dumps(chosen[0])
