"""Fixed, object-agnostic action interface for both contestants. No simulator imports."""

import json

SKILLS = ("close", "grasp", "move", "open", "release", "wait", "turn", "press")
PIXEL = {"u": (0, 999), "v": (0, 999), "height": (0, 260)}
BOUNDS = {
    "close": {},
    "open": {},
    "wait": {"steps": (1, 20)},
    "turn": {"dyaw": (-30, 30)},
    "grasp": {**PIXEL, "yaw": (-90, 90)},
    "press": {**PIXEL, "height": (26, 190), "yaw": (-90, 90)},
    "release": {**PIXEL, "clearance": (30, 300)},
    "move": {"x": (-350, 350), "y": (-350, 350), "z": (-300, 300)},
}


def parse(raw):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate field")
        return obj

    def reject(_):
        raise ValueError("invalid number")

    return json.loads(raw, object_pairs_hook=unique, parse_float=reject, parse_constant=reject)


def argument_bounds(skill, args):
    # The ordinary grasp remains byte-compatible. The only extension is an
    # explicit request to end at closure instead of automatically lifting.
    if skill == "grasp" and "lift" in args:
        return {**BOUNDS[skill], "lift": (0, 0)}
    return BOUNDS[skill]


def interpret(raw):
    data = parse(raw)
    if not isinstance(data, dict) or set(data) - {"skill", "args", "reason"}:
        raise ValueError("invalid message")
    skill = data.get("skill")
    args = data.get("args")
    # An empty optional column has no operational meaning. Never coerce a
    # number or drop a nonempty, unknown argument.
    if type(skill) is str and skill in SKILLS and type(args) is dict:
        bounds = argument_bounds(skill, args)
        args = {k: v for k, v in args.items() if k in bounds or v not in (None, "")}
    if (
        type(skill) is not str
        or skill not in SKILLS
        or type(args) is not dict
        or set(args) != set(argument_bounds(skill, args))
        or type(data.get("reason", "")) is not str
    ):
        raise ValueError("invalid action")
    for k, (lo, hi) in argument_bounds(skill, args).items():
        if type(args[k]) is not int or not lo <= args[k] <= hi:
            raise ValueError("invalid argument")
    if skill == "turn" and abs(args["dyaw"]) < 5:
        raise ValueError("turn below angular resolution")
    return {"skill": skill, "args": args}
