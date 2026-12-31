"""Portable sensor transforms and constrained model choices. No benchmark imports."""

import json
import math
import re

from . import compact, feedback, protocol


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
        value = value.lower().strip()
        # Repair a copied imperative only at its article boundary. Reject invented text.
        if value not in instruction.lower():
            value = ""
        if instruction.lower().startswith(value):
            value = re.sub(r"^(?:[a-z]+ ){0,2}(?:the|a|an) +", "", value)
        else:
            value = re.sub(r"^(the|a|an) +", "", value)
        cleaned[name] = value if value in instruction.lower() and len(value) <= 72 else ""
    return cleaned


class Observer:
    """Stateless images in, episode-local visual comparisons out.

    Keep full estimates in the observation without promoting uncertain identities to facts.
    """

    def __init__(self, engine, phrases):
        self.engine = engine
        self.phrases = phrases
        self.previous = []
        self.reference = None
        self.identity = None
        self.receiver = self.offset = None
        self.landmark = None

    def remember(self, sensors, data, action, *, refined_region=None):
        if action["skill"] == "grasp":
            self.reference = None
            self.identity = None
            self.receiver = self.offset = None
            a = {k: v for k, v in action["args"].items() if k != "lift"}
            for region in data["regions"]:
                if (
                    a in region.get("grasp_hypotheses", []) or region["id"] == refined_region
                    or a == region.get("raised_geometry", {}).get("depth_contact")
                ):
                    self.reference = (sensors, region)
                    destination = data.get("matches", {}).get("destination", {})
                    from . import contact_proposal

                    refined_rim = region["id"] == refined_region and contact_proposal.rim(region)
                    if destination.get("spatial") and (region.get("grasp_mode") == "edge" or refined_rim):
                        from . import rig

                        self.receiver = next(
                            (r for r in data["regions"] if r["id"] == destination["best_id"]), None
                        )
                        xyz = rig.locate_mm(a["u"], a["v"], a["height"])
                        center = region["xyz_mm"]
                        if refined_rim:
                            center = rig.locate_mm(region["u"], region["v"], a["height"])
                        self.offset = [xyz[j] - center[j] for j in (0, 1)]
                    break
        # Sending an open or transport request is not evidence of release.
        # Preserve appearance until an actual aperture reading refutes a load.

    def enrich(self, sensors, data):
        from . import geometry3d, spatial

        geometry3d.augment(sensors, data["regions"])
        if self.engine is None:
            return
        feedback.link(self.previous, data["regions"])
        self.previous = [dict(r) for r in data["regions"]]
        data["language"] = dict(self.phrases)
        data["matches"] = {}
        for role, phrase in self.phrases.items():
            if role in {"subject", "destination"} and phrase and data["regions"]:
                data["matches"][role] = self.engine.rank(sensors, data["regions"], phrase)
        if self.reference is None or not 5 < data["opening_mm"] < 70:
            spatial.resolve(self.engine, sensors, data)
        destination = data["matches"].get("destination", {})
        if destination.get("spatial"):
            surface = next(r for r in data["regions"] if r["id"] == destination["best_id"])
            self.landmark = {k: surface[k] for k in ("width_mm", "xyz_mm", "surface")}
        elif self.landmark is not None and destination.get("status") == "uncertain":
            # A retry can erase the subject relation. Keep the destination
            # only if the *current* image independently recovers its surface.
            surface = spatial.current_surface(data, self.landmark)
            if surface is not None:
                data["matches"]["destination"] = dict(
                    destination, best_id=surface["id"], status="candidate", spatial=True
                )
            else:
                self.landmark = None
        else:
            self.landmark = None
        if self.reference is not None:
            before, region = self.reference
            if 5 < data["opening_mm"] < 70:
                self.identity = self.engine.verify(
                    before, sensors, region, self.phrases.get("subject", "")
                )
                if self.receiver and self.identity.get("status") == "supported":
                    spatial.reassociate(data, self.receiver, self.offset)
            elif feedback.narrow_stop(data) and (
                data.get("carried") or (self.identity or {}).get("status") == "supported"
            ):
                # Keep the reference for one fresh inspection. Never carry
                # the previous positive identity through the aperture stop.
                self.identity = {"status": "uncertain"}
            else:
                self.identity = (
                    {"status": "uncertain"}
                    if data.get("execution", {}).get("skill") == "grasp"
                    else None
                )
                self.reference = None
        if self.identity is not None:
            data["identity"] = self.identity


def _supported_contacts(regions):
    return [
        p for r in regions for p in r.get("grasp_hypotheses", [])
        if p == r.get("depth_contact") or r.get("stereo_confidence", 0) >= 45
    ]


def _destination_contacts(data):
    """Protect a distinct receiving region for this observation only.

    Rank both phrases independently. With depth, also protect a matched
    destination when the subject is unresolved and the pinch has no
    independent physical support. Never persist image IDs.
    """
    phrases = data.get("language", {})
    matches = data.get("matches", {})
    if not all(phrases.get(role) for role in ("subject", "destination")):
        return []
    if phrases["subject"] == phrases["destination"]:
        return []
    subject = matches.get("subject", {})
    dest = matches.get("destination", {})
    by_id = {r["id"]: r for r in data["regions"]}
    receiver = by_id.get(dest.get("best_id"))
    if dest.get("status") != "candidate" or receiver is None:
        return []
    contacts = receiver.get("grasp_hypotheses", [])
    if subject.get("status") == "uncertain" and data.get("depth_available"):
        return [p for p in contacts if p != receiver.get("depth_contact")]
    target = by_id.get(subject.get("best_id"))
    if (
        subject.get("status") == "candidate" and target is receiver
        and data.get("depth_available") and not receiver.get("depth_contact")
        and receiver.get("stereo_confidence", 0) < 45
    ):
        # Competing phrases on one silhouette provide no independent
        # evidence of a pinch. Keep any shared, supported contact eligible.
        supported = _supported_contacts(data["regions"])
        return [p for p in contacts if p not in supported]
    if subject.get("status") != "candidate" or target is None or target is receiver:
        return []
    return [
        p for p in contacts if p not in target.get("grasp_hypotheses", [])
    ]


def _unverified_substitutes(data):
    """Do not substitute an unrelated silhouette for a blocked 3-D pinch.

    Re-evaluate the ambiguity from scratch. A newly clear depth contact,
    independent stereo estimate or distinct subject match lifts the veto.
    """
    if not data.get("depth_available"):
        return []
    roles = data.get("language", {})
    subject, destination = roles.get("subject"), roles.get("destination")
    if not subject or not destination or subject == destination:
        return []
    matches = data.get("matches", {})
    pick = matches.get("subject", {})
    if pick.get("status") != "uncertain":
        return []
    regions = data["regions"]
    if not any(r.get("finger_obstacle") and r.get("depth_contact") for r in regions):
        return []
    supported = _supported_contacts(regions)
    return [
        p for r in regions for p in r.get("grasp_hypotheses", [])
        if p not in supported
    ]


def actions(request, *, rejected=None):
    from . import action_review, part_skill, target_guard

    data = request["view"]["data"]
    result = {}
    memory = request.get("memory")
    destination = _destination_contacts(data) if memory is not None else []
    unverified = _unverified_substitutes(data) if memory is not None else []
    spatial_pick = data.get("matches", {}).get("subject", {})
    initial_conflict = (
        memory is not None and not request.get("history") and not data.get("execution")
        and data.get("carried") and not data.get("identity")
        and 5 < data["opening_mm"] < 70
    )
    if memory is not None:
        entry = feedback.high_entry(data)
        if (
            memory.get("observed_open_start") and data.get("carried")
            and data.get("identity") is None and data["opening_mm"] >= 70
            and not memory["failures"]
        ):
            entry = feedback.bounded_entry(data)
        if entry is not None:
            result["enter_workspace"] = entry
        footprint = feedback.footprint(request)
        if footprint is not None:
            result["grasp_previous_site"] = footprint
    for r in data["regions"]:
        key = str(r["id"])
        if r.get("contact_rejected"):
            continue
        if r.get("raised_geometry"):
            if memory is not None:
                if contact := part_skill.action_for(data, r):
                    prefix = "press_" if contact["skill"] == "press" else "part_"
                    result[prefix + key] = contact
                elif rejected is not None:
                    rejected["part_" + key] = part_skill.refusal(data, r)
            continue
        for i, p in enumerate(r.get("grasp_hypotheses", [])[:3]):
            prefix = "rim" if r.get("grasp_mode") == "edge" else "grasp"
            label = prefix if i == 0 else f"{prefix}_alt{i}" if prefix == "rim" else f"angle{i}"
            result[label + "_" + key] = dict(skill="grasp", args=p)
        goal = r.get("surface") or dict(u=r["u"], v=r["v"], height=r["z_hint_mm"], clearance=95)
        if memory is not None and r.get("centered_release"):
            goal = r["centered_release"]
        result["release_" + key] = dict(skill="release", args=goal)
    for key, action in compact.catalog(dict(data, regions=[])).items():
        result[key] = action
    allowed = {}
    receipt = data.get("execution") or {}
    press_conflict = (
        receipt.get("skill") == "press" and receipt.get("status") == "open_unconfirmed"
        and receipt.get("stage") in {"raise", "transit"} and receipt.get("grip_changed") is False
        and 5 < data.get("opening_mm", 0) < 70
    )
    inspect = (
        memory is not None
        and (press_conflict or (
            feedback.narrow_stop(data) and (data.get("carried") or data.get("identity") is not None)
        ))
        and data["remaining"] >= 2
    )
    if inspect:
        # Keep the jaw setpoint. The next frame must stand on its own.
        result["observe"] = dict(skill="wait", args=dict(steps=1))
    if memory is not None and data["remaining"] < 5:
        result["wait"]["args"]["steps"] = max(1, data["remaining"])
        result["observe"] = dict(skill="wait", args=dict(steps=1))
    for name, action in result.items():
        protocol.interpret(json.dumps(action))
        if veto := target_guard.action_veto(data, action["skill"]):
            if rejected is not None:
                rejected[name] = veto
            continue
        if action in allowed.values():
            continue
        if (data.get("execution") or {}).get("contact_only") and (
            action["skill"] not in {"move", "turn", "wait", "open"}
            or name == "enter_workspace"
            or (action["skill"] == "move" and math.hypot(*action["args"].values()) > 60)
        ):
            if rejected is not None:
                rejected[name] = "in_place_contact"
            continue
        if memory is not None:
            load = compact.hold_state(data)
            why = None
            if inspect and action["skill"] != "wait":
                why = "inspect_retention"
            elif initial_conflict and action["skill"] in {"open", "close", "release"}:
                why = "initial_load_unverified"
            elif jaw := compact.redundant_jaw(request, action):
                why = jaw
            elif action["skill"] == "grasp" and load in {"supported", "uncertain"}:
                why = "possible_load"
            elif action_review.exhausted(request, action):
                why = "repeated_unverified_contact"
            elif action["skill"] == "grasp" and action["args"] in destination:
                why = "destination_conflict"
            elif action["skill"] == "grasp" and action["args"] in unverified:
                why = "unverified_substitute"
            elif action["skill"] == "release" and not 5 < data["opening_mm"] < 70:
                why = "no_load_signal"
            elif (
                request.get("require_pick_evidence")
                and action["skill"] == "release"
                and load == "unconfirmed"
                and not data.get("carried")
                and not any(
                    h.get("action", {}).get("skill") in {"grasp", "close"}
                    or h.get("before", {}).get("carried")
                    for h in request.get("history", [])
                )
            ):
                # At reset some drivers report a half-open *empty* hand.
                # A nonzero aperture by itself must not trigger transport.
                why = "no_pick_or_visual_load"
            elif feedback.outside(data, action):
                why = "outside_workspace"
            elif feedback.lower_bound(data, action) > data["remaining"]:
                why = "below_controller_minimum"
            elif feedback.repeats_stall(request, action):
                why = "stationary_transit"
            elif refusal := feedback.descent_refusal(request, action):
                why = refusal
            elif compact.repeats_direction(request, action):
                why = "stationary_move"
            elif compact.suppress(action, data, memory["failures"]):
                why = "recent_failure"
            if why:
                if rejected is not None:
                    rejected[name] = why
                continue
        allowed[name] = action
    if memory is not None:
        for region in data["regions"]:
            if region.get("grasp_mode") != "edge":
                continue
            margins = {
                key: feedback.finger_margin(a["args"])
                for key, a in allowed.items()
                if a["skill"] == "grasp" and key.endswith("_" + str(region["id"]))
            }
            if any(margin >= 0 for margin in margins.values()):
                for key, margin in margins.items():
                    if margin < 0:
                        del allowed[key]
                        if rejected is not None:
                            rejected[key] = "finger_margin"
    if memory is not None and spatial_pick.get("status") == "candidate" and any(
        (r.get("raised_geometry") or r.get("contact_rejected"))
        and r["id"] == spatial_pick["best_id"] for r in data["regions"]
    ):
        # Even when a matched part is temporarily blocked, do not swap in
        # another object's default grasp or a lift of the whole support.
        for key, a in list(allowed.items()):
            if a["skill"] == "grasp" and key != "part_" + str(spatial_pick["best_id"]):
                del allowed[key]
                if rejected is not None:
                    rejected[key] = "part_conflict"
    if memory is not None and spatial_pick.get("spatial"):
        target = "_" + str(spatial_pick["best_id"])
        if any(k.endswith(target) and a["skill"] == "grasp" for k, a in allowed.items()):
            for key, a in list(allowed.items()):
                if a["skill"] == "grasp" and not key.endswith(target):
                    del allowed[key]
                    if rejected is not None:
                        rejected[key] = "spatial_conflict"
    # A matching lifted appearance plus a mid-gap is enough to guard against
    # dropping, even if a concurrent silhouette test is inconclusive. Avoid
    # upgrading uncertain identity or awarding a successful hold.
    if (
        memory is not None
        and "open" in allowed
        and len(allowed) >= 3
        and data.get("language", {}).get("destination")
        and (data.get("identity") or {}).get("status") == "supported"
        and 5 < data["opening_mm"] < 70
        and any(a["skill"] == "release" for a in allowed.values())
    ):
        del allowed["open"]
        if rejected is not None:
            rejected["open"] = "unguarded_drop"
    # A successful relative motion can still consume every remaining decision.
    # A shrinking, visually supported load is especially vulnerable to repeated
    # translations. Preserve inspection and release choices, never auto-drop.
    history = request.get("history", [])
    recent_moves = (
        memory is not None
        and len(history) >= 2
        and all(h["action"]["skill"] == "move" and "before" in h for h in history[-2:])
    )
    open_probe = (
        recent_moves
        and data["opening_mm"] >= 70
        and (
            any(a["skill"] == "grasp" for a in allowed.values())
            or (data.get("depth_available") and data.get("regions"))
        )
        and all(h["before"]["opening_mm"] >= 70 for h in history[-2:])
    )
    carrying = (
        recent_moves
        and 5 < data["opening_mm"] < 70
        and (data.get("identity") or {}).get("status") == "supported"
        and data.get("language", {}).get("destination")
        and any(a["skill"] == "release" for a in allowed.values())
        and all(5 < h["before"]["opening_mm"] < 70 for h in history[-2:])
        and data["opening_mm"] <= history[-1]["before"]["opening_mm"]
        <= history[-2]["before"]["opening_mm"]
    )
    fragile = carrying and data["opening_mm"] < history[-2]["before"]["opening_mm"]
    if (
        (open_probe or carrying)
        and (data.get("execution") or {}).get("status") == "reached"
        and len(allowed) >= 3
    ):
        visited = [h["before"]["xyz_mm"] for h in history[-2:] if "xyz_mm" in h["before"]]
        if open_probe and not any(a["skill"] == "grasp" for a in allowed.values()):
            # New public frames can arrive while the hand remains still.
            # Keep a short inspection available alongside a longer dwell.
            if data["remaining"] >= 20:
                allowed["wait_for_view"] = dict(skill="wait", args=dict(steps=20))
        for key, act in list(allowed.items()):
            if act["skill"] != "move" or len(allowed) < 3:
                continue
            endpoint = [p + act["args"][axis] for p, axis in zip(data["xyz_mm"], "xyz", strict=True)]
            repeat = act == history[-1]["action"] == history[-2]["action"]
            if repeat or any(math.dist(endpoint, old) <= 10 for old in visited):
                del allowed[key]
                if rejected is not None:
                    rejected[key] = "recent_viewpoint"
                    if repeat:
                        rejected[key] = (
                            "shrinking_load_gap" if fragile else
                            "repeated_loaded_move" if carrying else "repeated_open_probe"
                        )
    if memory is not None and feedback.displaced_subject(request):
        for name, action in list(allowed.items()):
            if action["skill"] != "wait" and name != "move_z+":
                del allowed[name]
                if rejected is not None:
                    rejected[name] = "inspect_displaced_subject"
    if feedback.inspect_shortfall(request):
        for name, action in list(allowed.items()):
            args = action["args"]
            if action["skill"] == "wait" or (
                action["skill"] == "move" and args["z"] >= 0
                and math.hypot(*args.values()) <= 60
                and (data["xyz_mm"][2] >= 180 or (not args["x"] and not args["y"]))
            ):
                continue
            del allowed[name]
            if rejected is not None:
                rejected[name] = "inspect_open_hand_overlap"
    if len(allowed) < 2 and data["remaining"] >= 2:
        allowed["observe"] = dict(skill="wait", args=dict(steps=1))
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


def recovery_hint(request):
    """Measured failure only. Never infer an object, successful grasp or free path."""
    if "memory" not in request or not request.get("history"):
        return None
    d = request["view"]["data"]
    receipt = d.get("execution") or {}
    if (
        compact.hold_state(d) != "unconfirmed" or 5 < d["opening_mm"] < 70
        or receipt.get("transport_gap_lost") or receipt.get("track_start_tick") is not None
    ):
        return None
    if request["memory"].get("observed_open_start"):
        return "Two full-open samples above the workspace. Only vertical entry can reach a hover."
    if feedback.inspect_shortfall(request):
        return "A visible overlap conflicts with an open hand. Raise to clearance, then change viewpoint."
    if feedback.displaced_subject(request):
        return "The hand may cover the target. Raise vertically to reacquire it before changing sites."
    if direction := compact.stationary_move(request):
        return f"No progress along {direction} mm. Change direction before retrying."
    if request["memory"].get("vertical_stops"):
        return "Repeated vertical stops. Try a distinct contact, wrist angle or viewpoint."
    if d.get("depth_available") and any(
        feedback.repeats_empty_site(request, dict(skill="grasp", args=pose))
        for r in d["regions"] for pose in r.get("grasp_hypotheses", [])
    ):
        return "An unmeasured pinch closed empty here. Change the contact or inspect again."
    if receipt.get("skill") == "grasp" and receipt.get("status") in {"blocked", "timeout"}:
        return "A reach failed. Compare a different approach with a change of view."
    history = request["history"][-2:]
    if receipt.get("status") != "reached" or any(
        not h.get("before", {}).get("xyz_mm") or math.dist(h["before"]["xyz_mm"], d["xyz_mm"]) > 5
        for h in history
    ):
        return None
    if receipt.get("skill") == "close" and d["opening_mm"] <= 5:
        return "The jaw closed in place with no load confirmed. A jaw command does not move the hand."
    if (
        len(history) == 2 and not d.get("depth_available")
        and all(h["action"]["skill"] in {"open", "wait", "close"} for h in history)
    ):
        return "The hand stayed in place twice. Consider a new view or contact instead of another dwell."
    return None


def recovery_option(request, choices):
    """Reserve a checked, non-descending view alternative after a failed reach."""
    if not recovery_hint(request):
        return None
    if "enter_workspace" in choices:
        return "enter_workspace"
    d = request["view"]["data"]
    here = d["xyz_mm"]
    blocked = compact.stationary_move(request) or (d.get("execution") or {}).get("error_mm")
    candidates = []
    for name, action in choices.items():
        if action["skill"] != "move":
            continue
        a = action["args"]
        if a["z"] < 0 or (here[2] < 150 and a["z"] == 0):
            continue
        goal = [p + a[k] for p, k in zip(here, "xyz", strict=True)]
        if any(
            h.get("before", {}).get("xyz_mm") and math.dist(goal, h["before"]["xyz_mm"]) <= 10
            for h in request["history"][-2:]
        ):
            continue
        # Above the table, prefer an orthogonal view change over pushing
        # into the failed path. At low clearance only a retreat is eligible.
        projection = sum(a[k] * v for k, v in zip("xyz", blocked, strict=True)) if blocked else 0
        if projection > 0:
            continue
        candidates.append(((a["z"] == 0, projection), name))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else None


def visual_option(request, choices):
    """One additional semantic hypothesis. It cannot replace a model proposal."""
    if "memory" not in request:
        return None
    if "enter_workspace" in choices:
        return "enter_workspace"
    if probe := recovery_option(request, choices):
        return probe
    d = request["view"]["data"]
    candidates = []
    for role, skill in (("subject", "grasp"), ("destination", "release")):
        match = d.get("matches", {}).get(role, {})
        if match.get("status") != "candidate" or match.get("best_id") is None:
            continue
        for key, action in choices.items():
            if action["skill"] == skill and key.endswith("_" + str(match["best_id"])):
                candidates.append((match["margin_milli"], key))
                break
    if "grasp_previous_site" in choices:
        last = request["history"][-1].get("prior_match")
        if last and not any(r.get("prior_region") == last["region"] for r in d["regions"]):
            # A single-frame occlusion can invalidate the current best match.
            # Compete on the same score margin. Never replace either proposal.
            candidates.append((last["margin_milli"], "grasp_previous_site"))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else None


def pick_contrast(data, names, branches):
    """Expose a conflict between a weak pinch and a different visible subject.

    Geometry cannot establish identity. Never use it to break a semantic tie,
    remove an action or replace the model's selection.
    """
    matches = data.get("matches", {})
    match = matches.get("subject", {})
    key = match.get("best_id")
    if (
        match.get("status") != "candidate" or key is None
        or key == matches.get("destination", {}).get("best_id")
        or data.get("carried")
    ):
        return None
    supported, conflicts = [], []
    for name, branch in zip(names, branches, strict=True):
        if branch["action"]["skill"] != "grasp":
            continue
        same = name == "contact_refined" or name.endswith("_" + str(key))
        if same and branch["score"] >= 0:
            supported.append(name)
        elif not same and branch["score"] <= -2 and name.rsplit("_", 1)[-1].isdigit():
            conflicts.append(name)
    if supported and conflicts:
        return dict(subject_region=key, plausible_picks=supported, weak_alternatives=conflicts)
    return None


def prepare(stage, request, *, refined=None):
    if refined is not None and request["view"]["data"].get("depth_available"):
        raise ValueError("unregistered refinement in a depth frame")
    choices, evidence = menu(request)
    data = request["view"]["data"]
    context = dict(
        goal=data["instruction"],
        load=compact.hold_state(data),
        gap_mm=data["opening_mm"],
        previous=data.get("execution", {}).get("status", "none"),
        remaining=data["remaining"],
    )
    if (data.get("execution") or {}).get("label_conflict") or any(
        r.get("label_conflict") for r in data["regions"]
    ):
        context["previous"] = "different printed label at the last grasp, inspect another object"
    if request["history"]:
        context["last_action"] = request["history"][-1]["action"]
    if "memory" in request:
        if "enter_workspace" in choices:
            context["enter_workspace"] = dict(
                reason="hand above reachable hover range", dz_mm=choices["enter_workspace"]["args"]["z"]
            )
        receipt = feedback.explain(request)
        if receipt:
            context["last_motion"] = receipt
        changed = [r["id"] for r in data["regions"] if r.get("unmatched_number")]
        if changed:
            context["unmatched_region_numbers"] = changed
        if "grasp_previous_site" in choices:
            context["grasp_previous_site"] = "measured closure point, current occupancy unknown"
            if previous := request["history"][-1].get("prior_match"):
                context["previous_frame_subject_match"] = previous
        context["visible_phrases"] = data.get("language", {})
        context["CLIP_region_ranking"] = evidence
        if data.get("relation"):
            context["spatial_match"] = dict(
                relation=data["relation"],
                subject=data["matches"]["subject"]["best_id"],
                destination=data["matches"]["destination"].get("best_id"),
            )
        if data.get("aligned_destination"):
            context["observed_placement_candidate"] = "release_" + str(data["aligned_destination"])
        tip = visual_option(request, choices)
        if tip:
            context["visual_candidate"] = tip
        context["appearance"] = data.get("identity", {}).get("status", "unknown")
        m = request["memory"]
        context["failures"] = [e["suspect"] for e in m["failures"]]
        if hint := recovery_hint(request):
            context["recovery"] = hint
        if feedback.narrow_stop(data):
            context["previous"] = "transport_gap_unverified"
        context["recalled"] = m["recalled"]
    keys = ["first", "second"] if stage == "proposal" else ["first"]
    if stage == "selection":
        if refined is not None:
            choices["contact_refined"] = refined
            context["contact_refined"] = "new local pinch on the matched subject after geometry checks"
        comparison = request["comparison"]
        proposed = request["proposed"]
        names = [next(k for k, a in choices.items() if a == action) for action in proposed]
        if context.get("visual_candidate") not in names:
            context.pop("visual_candidate", None)
        if comparison is not None:
            alts = comparison["branches"]
            if [b["action"] for b in alts] != proposed:
                raise ValueError("comparison and proposed actions disagree")
            context["estimates"] = [
                dict(name=n, geometry=b["score"], cost=b["duration_steps"], note=b["outcome"])
                for b, n in zip(alts, names, strict=True)
            ]
            if "memory" in request:
                contrast = pick_contrast(data, names, alts)
                if contrast:
                    context["pick_comparison"] = contrast
    else:
        names = list(choices)
    context["shapes_by_id"] = {str(r["id"]): r["kind"] for r in data["regions"]}
    context["actions"] = names
    system = (
        "Robot. Image IDs are current regions. Choose the most useful action for the goal. "
        "grasp_N lifts item N, angle1_N and angle2_N try alternative grips. release_N transports and drops the current load at N. "
        "rim actions pinch just the edge of a wide region. open/close act in place. "
        "move shifts 60 mm. Grip open 77, empty 0 mm. "
        "Rankings are uncertain. No sequence. Return JSON only."
    )
    if stage == "selection":
        system += (
            " Evaluate the visual candidate alongside the other choices. Geometry scores "
            "do not measure identity. Choose for the named object and the observed load."
        )
        if "pick_comparison" in context:
            system += (
                " Weak alternatives target a different region AND have poor grasp geometry. "
                "Prefer a plausible pick on the subject unless stronger evidence contradicts it."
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


def expand(stage, request, reply, *, refined=None):
    if refined is not None and request["view"]["data"].get("depth_available"):
        raise ValueError("unregistered refinement in a depth frame")
    obj = protocol.parse(reply)
    vocabulary = actions(request)
    if stage == "selection" and refined is not None and refined in request.get("proposed", []):
        vocabulary["contact_refined"] = refined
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
        extra = visual_option(request, vocabulary)
        if extra and vocabulary[extra] not in chosen:
            chosen.append(vocabulary[extra])
        if len(chosen) == 2 and "wait" in vocabulary and vocabulary["wait"] not in chosen:
            from . import recovery

            d = request["view"]["data"]
            if all(recovery.nominal_cost(d, a) > d["remaining"] for a in chosen):
                chosen.append(vocabulary["wait"])
        return json.dumps(dict(options=chosen))
    if stage == "selection":
        return json.dumps(dict(selected=request["proposed"].index(chosen[0]), reason=obj["first"]))
    if stage != "direct":
        raise ValueError("unknown stage")
    return json.dumps(chosen[0])
