"""Loopback-only CPU inference with existing local Qwen weights and JSON grammars.

Optional server dependencies are independent of the robot environment. Provide
a pre-provisioned model directory. No simulator, assets or policy code are read.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def grammar(tokenizer, schema, offset):
    """Restrict names to the exact live menu with a token trie. No action priorities."""
    if "oneOf" in schema:
        outputs = (
            {"first": obj["properties"]["first"]["enum"][0], "second": second}
            for obj in schema["oneOf"]
            for second in obj["properties"]["second"]["enum"]
        )
    elif "first" in schema["properties"]:
        outputs = ({"first": key} for key in schema["properties"]["first"]["enum"])
    else:
        return None
    prefixes = {}
    for obj in outputs:
        ids = tokenizer.encode(json.dumps(obj, separators=(",", ":")), add_special_tokens=False)
        for i, token in enumerate(ids + [tokenizer.eos_token_id]):
            prefixes.setdefault(tuple(ids[:i]), set()).add(token)
    return lambda batch, sequence: sorted(prefixes[tuple(sequence[offset:].tolist())])


def load(folder, threads):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16
    ).eval()

    @torch.inference_mode()
    def answer(body):
        messages = body["messages"]
        schema = body["response_format"]["json_schema"]["schema"]
        if "subject" in schema.get("properties", {}):
            messages[0]["content"] += ' Return only JSON {"subject":"...","destination":"..."}.'
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt")
        n = inputs["input_ids"].shape[1]
        if n > 8192 or len(messages) != 2:
            raise ValueError("request too large")
        # Constrain only response format and current action vocabulary. The
        # existing grounding.expand function independently checks the pair.
        fn = grammar(tokenizer, schema, n)
        ids = model.generate(
            **inputs,
            max_new_tokens=min(96, body.get("max_tokens", 64)),
            prefix_allowed_tokens_fn=fn,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )[0, n:]
        output = tokenizer.decode(ids, skip_special_tokens=True)
        return {
            "model": "Qwen2.5-3B-Instruct",
            "choices": [{"message": {"role": "assistant", "content": output}}],
            "usage": {
                "prompt_tokens": n,
                "completion_tokens": len(ids),
                "total_tokens": n + len(ids),
            },
        }

    return answer


def serve(folder, threads=6, port=18875):
    answer = load(folder, threads)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 262144:
                return self.send_error(413)
            try:
                start = time.monotonic()
                response = answer(json.loads(self.rfile.read(length)))
                print(response["usage"], round(time.monotonic() - start, 2), flush=True)
                data = json.dumps(response).encode()
            except Exception:
                import traceback

                traceback.print_exc()
                return self.send_error(422)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print("ready", port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--port", type=int, default=18875)
    serve(**vars(p.parse_args()))
