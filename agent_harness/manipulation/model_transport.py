"""Local model transport for the existing grounded RUA proposal/selection protocol."""

import json
import os
import time
import uuid
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from agent_harness.manipulation import grounding

MAX_RESPONSE = 262144


class _NoRedirect(HTTPRedirectHandler):
    """An inference endpoint cannot choose a second destination for this client."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalModel:
    def __init__(self, log, usage=None):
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
        return grounding.queries(
            instruction, self.call("language", *grounding.language_request(instruction))
        )

    def transact(self, stage, data):
        system, context, schema = grounding.prepare(stage, data)
        for attempt in range(2):
            response = self.call(stage, system, context, schema)
            try:
                result = grounding.expand(stage, data, response)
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
                return result
        raise RuntimeError("unreachable")
