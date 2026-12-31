"""Public evidence for reconsidering visual queries in multi-part requests."""

import re


def first_clause(instruction):
    """Hide later independent steps from the initial visual text encoder."""
    parts = re.split(r"\b(?:then|afterwards|finally)\b", instruction, maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return instruction
    head, tail = parts
    # A co-referential continuation can supply the only destination.
    if re.search(r"\b(?:it|them|this|those|these)\b", tail, re.I):
        return instruction
    head = re.sub(r"\band$", "", head.strip(" ,;."), flags=re.I).strip()
    return head if len(head.split()) >= 2 else instruction


def released(held, current):
    """An open jaw after a supported transfer is still no task verdict."""
    m = current.get("execution") or {}
    return (
        held
        and m.get("skill") == "release"
        and m.get("stage") == "open"
        and m.get("status") == "reached"
        and m.get("grip_changed") is True
        and not m.get("transport_gap_lost")
        and not m.get("contact_only")
        and m.get("opening_mm") == current["opening_mm"] >= 70
        and m.get("steps", 0) > 0
    )


def remaining_text(instruction, attempts):
    """Remove only previously named arguments for the optional language pass."""
    text = instruction
    for phrase in attempts:
        head = first_clause(text)
        if head != text and phrase in head.lower():
            text = re.split(r"\b(?:then|afterwards|finally)\b", text, maxsplit=1, flags=re.I)[1]
            continue
        # Consume a conjunction only when it immediately follows the referent.
        pattern = (
            r"(?<!\w)(?:both\s+)?(?:(?:a|an|the)\s+)?"
            + re.escape(phrase)
            + r"(?!\w)(?:\s*,\s*|\s+and\s+)?"
        )
        text = re.sub(pattern, " ", text, count=1, flags=re.I)
    return " ".join(text.split())


class TransferFocus:
    """Each recorded attempt is episode-local and can trigger one language pass."""

    def __init__(self, instruction):
        self.instruction = instruction
        self.enabled = bool(
            re.search(r"\b(?:and|then|both|afterwards|finally)\b|[;,]", instruction, re.I)
        )
        self.pending = False
        self.attempts = []

    def remember(self, action, data):
        self.pending = (
            action["skill"] == "release"
            and 5 < data["opening_mm"] < 70
            and (data.get("identity") or {}).get("status") == "supported"
            and not (data.get("execution") or {}).get("contact_only")
        )

    def update(self, data, phrases, model):
        pending, self.pending = self.pending, False
        did_release = released(pending, data)
        if getattr(model, "task_plan", None) is not None:
            revised = model.review_plan(data, released=did_release)
            if revised:
                return revised
        if not did_release or not self.enabled:
            return None
        subject = phrases.get("subject", "")
        if not subject or subject in self.attempts or len(self.attempts) >= 4:
            return None
        self.attempts.append(subject)
        # A single referent followed by a pronoun normally describes one
        # transfer. A new visual hypothesis still needs an independent noun.
        if not independent_object(self.instruction, subject, phrases.get("destination", "")):
            return None
        try:
            new = model.reconsider(self.instruction, tuple(self.attempts))
        except ValueError:
            # Reconsideration is optional. Preserve the last grounded query.
            return None
        candidate = new.get("subject", "")
        if (
            not candidate
            or candidate in self.attempts
            or candidate == phrases.get("destination")
            or candidate == new.get("destination")
            or candidate not in self.instruction.lower()
            or candidate in {"it", "them", "this", "those", "these"}
            or any(candidate in prior or prior in candidate for prior in self.attempts)
        ):
            return None
        if getattr(model, "task_plan", None) is not None:
            new = model.accept_focus(new)
        return new


def independent_object(instruction, subject, destination):
    clauses = re.split(r"\b(?:and|then)\b|[;,]", instruction, flags=re.I)
    if len(clauses) == 2 and re.match(r"\s*\w+\s+(?:it|them)\b", clauses[1], re.I):
        return False
    words = instruction.lower().replace(subject, " ")
    if destination:
        words = words.replace(destination, " ")
    words = re.sub(
        r"\b(?:a|an|the|it|them|this|these|those|both|all|and|then|onto|into|to|on|in|at|of|up)\b",
        " ",
        words,
    )
    return len(words.split()) >= 2
