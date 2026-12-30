"""Local model transport for the existing grounded RUA proposal/selection protocol."""

import json
import os
import time
import uuid
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from agent_harness.manipulation import contact_proposal, grounding

MAX_RESPONSE = 262144


class _NoRedirect(HTTPRedirectHandler):
    """An inference endpoint cannot choose a second destination for this client."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalModel:
    def __init__(self, log, usage=None, *, interface="menu"):
        if interface not in ("menu", "metric"):
            raise ValueError("unknown RUA control interface")
        self.interface = interface
        self._plan = None
        self.refine_enabled = os.getenv("RUA_CONTACT_REFINEMENT", "1") == "1"
        self.url = os.environ.get("RUA_MODEL_URL", "http://127.0.0.1:18875/v1/chat/completions")
        uri = urlsplit(self.url)
        if (
            uri.scheme != "http"
            or uri.hostname not in ("127.0.0.1", "localhost", "::1")
            or uri.username is not None
            or uri.port == 0
            or uri.netloc.endswith(":")
            or any(char.isspace() for char in self.url)
        ):
            raise ValueError("the local evaluator accepts only a loopback model")
        self.client = build_opener(ProxyHandler({}), _NoRedirect())
        self.model = os.environ.get("RUA_MODEL_NAME", "Qwen2.5-3B-Instruct")
        self.log = log
        self.usage = usage
        self._contact = None

    def call(self, stage, system, payload, schema):
        user = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
        body = dict(
            model=self.model,
            temperature=0,
            max_tokens=80,
            messages=[dict(role="system", content=system), dict(role="user", content=user)],
            response_format=dict(type="json_schema", json_schema=dict(name=stage, schema=schema)),
        )
        started = time.monotonic()
        request = Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            return self._response(request, stage, started)
        except Exception as error:
            self.log("inference_error", stage=stage, kind=type(error).__name__)
            raise

    def _response(self, request, stage, started):
        with self.client.open(request, timeout=150) as response:
            data = response.read(MAX_RESPONSE + 1)
        if len(data) > MAX_RESPONSE:
            raise ValueError("model response exceeds the byte limit")
        doc = json.loads(data)
        if (
            not isinstance(doc, dict)
            or not isinstance(doc.get("model"), str)
            or not doc["model"].strip()
        ):
            raise ValueError("missing model identity")
        counts = doc.get("usage")
        if not isinstance(counts, dict) or any(
            type(counts.get(key)) is not int or counts[key] < 0
            for key in ("prompt_tokens", "completion_tokens")
        ):
            raise ValueError("invalid model token counts")
        receipt = dict(
            request_id=uuid.uuid4().hex,
            model=doc["model"],
            module="planner",
            stage=stage,
            input_tokens=counts["prompt_tokens"],
            output_tokens=counts["completion_tokens"],
        )
        if self.usage:
            self.usage(**receipt)
        # Preserve valid provider usage even when the answer is unusable.
        choices = doc.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("missing model choice")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError("missing model text")
        self.log("inference", seconds=round(time.monotonic() - started, 4), **receipt)
        return content

    def phrases(self, instruction):
        from . import focus

        if self.interface != "metric":
            prompt, text, schema = grounding.language_request(instruction)
            return grounding.queries(instruction, self.call("language", prompt, text, schema))
        return self._metric_phrases(focus.first_clause(instruction))

    def reconsider(self, instruction, attempts):
        from . import focus

        remaining = focus.remaining_text(instruction, attempts)
        updated = self._metric_phrases(focus.first_clause(remaining))
        # Removing one span can concatenate unrelated parts of the instruction.
        for role in ("subject", "destination"):
            if updated[role] not in instruction.lower():
                updated[role] = ""
        return updated

    def _metric_phrases(self, instruction):
        from . import protocol

        prompt, text, schema = grounding.language_request(instruction)
        prompt = (
            'Choose how the hand should first interact with the subject. '
            'Use "lift" to pick up, carry, put or place a loose item at a destination. '
            'Use "pull" to open, "push" to close or slide, "rotate" for twisting, '
            '"other" if unclear. Examples of operation labels only. '
            'Open a panel -> pull. Shut a panel -> push. Close a compartment -> push. '
            'Turn a knob -> rotate. Put a loose item in a container -> lift. '
        ) + prompt
        schema["properties"] = {
            "operation": {"type": "string", "enum": ["lift", "pull", "push", "rotate", "other"]},
            **schema["properties"],
        }
        if os.getenv("RUA_SIM_PRESS") == "1":
            prompt += (
                ' Use "press" only for pushing down on the top of a surface. '
                'Use "push" for sliding sideways. The contact point on the subject '
                'is not a separate destination.'
            )
            schema["properties"]["operation"]["enum"].append("press")
        schema["required"].insert(0, "operation")
        result = protocol.parse(self.call("language", prompt, text, schema))
        if not isinstance(result, dict):
            raise ValueError("malformed mention extraction")
        intent = result.pop("operation", "other")
        if intent not in schema["properties"]["operation"]["enum"]:
            raise ValueError("unknown contact intent")
        query = grounding.queries(instruction, json.dumps(result))
        if "," in query["destination"] and " and " in query["destination"]:
            # A sequence of names is not one localizable receiving surface.
            query["destination"] = ""
        return dict(query, intent=intent)

    def _refine(self, data, result):
        region = contact_proposal.opportunity(data)
        if region is None:
            return result
        batch = json.loads(result)
        options = batch["options"]
        if len(options) == 3 and options[2]["skill"] != "grasp":
            return result
        system, context, schema = contact_proposal.describe(data, region)
        choices = grounding.actions(data)
        for attempt in range(2):
            raw = self.call("contact", system, context, schema)
            try:
                action = contact_proposal.resolve(data, raw, choices)
                break
            except ValueError as error:
                if attempt or not isinstance(error, contact_proposal.RetryContact):
                    self.log("contact_proposal", accepted=False, reason=str(error)[:80])
                    return result
                self.log("contact_retry", reason=str(error))
                context = dict(context, rejected=error.params, reason=str(error))
                system += " Revise the bearing to clear the obstruction or avoid the rejected site."
        # Preserve both planner choices. Only the optional visual slot can
        # be filled by a new contact. It must also win the normal comparison.
        self._contact = (data["view"], region["id"], action)
        self.log("contact_proposal", accepted=True, region=region["id"])
        return json.dumps(dict(options=[*options[:2], action]))

    def contact_region(self, seq, action):
        if self._contact is not None:
            view, region, proposal = self._contact
            if seq == view["seq"] and action == proposal:
                return region
        return None

    def transact(self, stage, data):
        from . import metric_policy

        if self.interface == "metric" and "memory" in data:
            data = dict(data, require_pick_evidence=True)
        refined = None
        if stage == "proposal":
            self._contact = None
            self._plan = None
            if self.interface == "metric" and "memory" in data:
                self._plan = metric_policy.propose(self, data)
                if self._plan:
                    return json.dumps(dict(options=self._plan.options))
                self.log("tool_fallback", reason="invalid_arguments")
        elif stage == "selection" and self._plan is not None:
            plan, self._plan = self._plan, None
            index = metric_policy.select(self, data, plan)
            action = plan.options[index]
            if action["skill"] == "grasp" and plan.ids[index] is not None:
                self._contact = (plan.view, plan.ids[index], action)
            return json.dumps(dict(selected=index, reason="physical comparison"))
        elif stage == "selection" and self._contact is not None:
            view, _, action = self._contact
            if data["view"] is view and action in data["proposed"]:
                refined = action
        system, context, schema = grounding.prepare(stage, data, refined=refined)
        for attempt in range(2):
            response = self.call(stage, system, context, schema)
            try:
                result = grounding.expand(stage, data, response, refined=refined)
            except (ValueError, KeyError):
                if attempt:
                    raise
                self.log("format_retry", stage=stage)
                system += " Give two different valid actions when asked for two. Use only the allowed keys."
            else:
                self.log(
                    "decision",
                    stage=stage,
                    choice=json.loads(response),
                    candidates=context.get("actions"),
                    comparisons=context.get("estimates"),
                )
                if stage == "proposal" and os.getenv("RUA_CONTACT_REFINEMENT", "1") == "1":
                    return self._refine(data, result)
                return result
        raise RuntimeError("unreachable")
