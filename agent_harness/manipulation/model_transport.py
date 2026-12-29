"""Local model transport for the existing grounded RUA proposal/selection protocol."""

import json
import os
import time
import uuid
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from agent_harness.manipulation import grounding


class LocalModel:
    def __init__(self, log, usage=None):
        self.url = os.environ.get("RUA_MODEL_URL", "http://127.0.0.1:18875/v1/chat/completions")
        uri = urlsplit(self.url)
        if (
            uri.scheme != "http"
            or uri.hostname not in ("127.0.0.1", "localhost", "::1")
            or uri.username
        ):
            raise ValueError("the local evaluator accepts only a loopback model")
        self.client = build_opener(ProxyHandler({}))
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
        with self.client.open(request, timeout=150) as response:
            doc = json.loads(response.read(262144))
        counts = doc["usage"]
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
        self.log("inference", seconds=round(time.monotonic() - started, 4), **receipt)
        return doc["choices"][0]["message"]["content"]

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
