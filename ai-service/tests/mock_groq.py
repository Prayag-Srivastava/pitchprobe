"""
A tiny OpenAI-compatible stand-in for the Groq API, for tests that exercise the
REAL live code path (ChatGroq, bind_tools, with_structured_output, create_agent,
callbacks, rate limiter) without an API key.

Behaviour per request:
  * tools offered and no tool result yet -> call a "research" tool once
    (list_available_pitch_decks / search_web / check_citations ...)
  * otherwise, if a tool looks like a structured-output schema -> call it with
    arguments generated from its JSON schema
  * response_format json_schema -> JSON content generated from the schema
  * else plain text
Usage counts are returned so CostTracker sees tokens.
"""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RESEARCH_TOOLS = ("list_available_pitch_decks", "search_web", "search_pitch_deck", "check_citations",
                  "execute_python")


def sample(schema: dict, defs: dict, name: str = "x"):
    if "$ref" in schema:
        return sample(defs[schema["$ref"].split("/")[-1]], defs, name)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"] or schema[key]
            return sample(options[0], defs, name)
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if t == "object" or "properties" in schema:
        props = schema.get("properties", {})
        return {k: sample(v, defs, k) for k, v in props.items()}
    if t == "array":
        return [sample(schema.get("items", {"type": "string"}), defs, name)]
    if t == "integer":
        return max(schema.get("minimum", 7), min(schema.get("maximum", 7), 7))
    if t == "number":
        return 1.0
    if t == "boolean":
        return False
    if "url" in name or "source" in name:
        return "https://example.com/evidence"
    return f"mock {name}"


class Handler(BaseHTTPRequestHandler):
    requests: list = []
    # Knobs for live-only failure modes (reset them in tests):
    tpm_limit: int | None = None          # 413 when input + max_tokens is above this, like Groq's TPM check
    chars_per_token: float = 4.0          # how the mock counts input tokens
    always_413: set = set()               # models that always answer 413
    no_final_answer: set = set()          # structured tools the model "forgets" to call unless forced
    daily_limited: set = set()            # models whose daily token quota (TPD) is used up -> 429
    minute_limited: dict = {}             # model -> how many per-minute (TPM) 429s to send before answering
    unavailable: set = set()              # models this account can't use -> 404 model_not_found
    bad_tool_args: set = set()            # models whose structured tool call misses a required field

    @classmethod
    def reset(cls) -> None:
        cls.requests.clear()
        cls.tpm_limit, cls.chars_per_token = None, 4.0
        cls.always_413, cls.no_final_answer = set(), set()
        cls.daily_limited, cls.minute_limited = set(), {}
        cls.unavailable = set()
        cls.bad_tool_args = set()

    @classmethod
    def input_tokens(cls, body: dict) -> int:
        chars = len(json.dumps(body.get("messages", []))) + len(json.dumps(body.get("tools") or []))
        return int(chars / cls.chars_per_token)

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests.append(body)
        msgs = body.get("messages", [])
        tools = body.get("tools") or []
        names = [t["function"]["name"] for t in tools]
        had_tool_result = any(m.get("role") == "tool" for m in msgs)
        message: dict = {"role": "assistant", "content": None}

        research = next((n for n in names if n in RESEARCH_TOOLS), None)
        structured = next((t["function"] for t in tools if t["function"]["name"] not in RESEARCH_TOOLS), None)
        rf = body.get("response_format") or {}
        if tools and rf.get("type") in ("json_object", "json_schema"):
            # Same rejection as the real Groq API (seen live with openai/gpt-oss-120b).
            return self._error(400, "json mode cannot be combined with tool/function calling")
        requested = Handler.input_tokens(body) + int(body.get("max_tokens") or 0)
        model = body.get("model")
        if model in Handler.always_413 or (Handler.tpm_limit and requested > Handler.tpm_limit):
            limit = Handler.tpm_limit or 8000
            return self._error(413, (
                f"Request too large for model `{model}` in organization `org_mock` service tier "
                f"`on_demand` on tokens per minute (TPM): Limit {limit}, Requested "
                f"{max(requested, limit + 1)}, please reduce your message size and try again."),
                type_="tokens", code="rate_limit_exceeded")
        if model in Handler.unavailable:
            return self._error(404, f"The model `{model}` does not exist or you do not have access to it.",
                               code="model_not_found")
        if model in Handler.daily_limited:
            return self._error(429, (
                f"Rate limit reached for model `{model}` in organization `org_mock` service tier "
                "`on_demand` on tokens per day (TPD): Limit 200000, Used 199818, Requested 1906. "
                "Please try again in 12m26.4s. Need more tokens? Upgrade to Dev Tier today."),
                type_="tokens", code="rate_limit_exceeded")
        if Handler.minute_limited.get(model, 0) > 0:
            Handler.minute_limited[model] -= 1
            return self._error(429, (
                f"Rate limit reached for model `{model}` in organization `org_mock` service tier "
                "`on_demand` on tokens per minute (TPM): Limit 8000, Used 7200, Requested 1500. "
                "Please try again in 1.2s."), type_="tokens", code="rate_limit_exceeded")
        if structured and model in Handler.bad_tool_args:
            # Groq validates the model's tool call against the schema; seen live from the debate judge.
            msg = (f"tool call validation failed: parameters for tool {structured['name']} did not match "
                   "schema: errors: [missing properties: 'winner']")
            if body.get("stream"):  # the stream opens, then fails once the tool call is complete
                return self._stream_error(body, msg)
            return self._error(400, msg, code="tool_use_failed")
        forced = isinstance(body.get("tool_choice"), dict)
        if structured and structured["name"] in Handler.no_final_answer and had_tool_result and not forced:
            # gpt-oss sometimes ends with prose instead of the structured tool call.
            structured = None
            tools = []
        if research and not had_tool_result:
            fn = next(t["function"] for t in tools if t["function"]["name"] == research)
            args = sample(fn.get("parameters", {}), fn.get("parameters", {}).get("$defs", {}))
            if research == "execute_python":
                args = {"code": "2+2"}
            message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                                      "function": {"name": research, "arguments": json.dumps(args)}}]
        elif structured:
            params = structured.get("parameters", {})
            message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                                      "function": {"name": structured["name"],
                                                   "arguments": json.dumps(sample(params, params.get("$defs", {})))}}]
        elif rf.get("type") == "json_schema":
            schema = rf["json_schema"]["schema"]
            message["content"] = json.dumps(sample(schema, schema.get("$defs", {})))
        else:
            message["content"] = "Mock narrative paragraph about the startup."

        resp = {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 0, "model": body.get("model"),
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
        if body.get("stream"):
            return self._stream(resp, message)
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


    def _error(self, status: int, message: str, type_: str = "invalid_request_error",
               code: str | None = None) -> None:
        err = {"message": message, "type": type_}
        err.update({"code": code} if code else {"param": "response_format"})
        data = json.dumps({"error": err}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, resp: dict, message: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        base = {k: resp[k] for k in ("id", "object", "created", "model")}
        base["object"] = "chat.completion.chunk"
        delta: dict = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(message["tool_calls"])]
        chunks = [
            {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": resp["choices"][0]["finish_reason"]}],
             "x_groq": {"usage": resp["usage"]}, "usage": resp["usage"]},
        ]
        for c in chunks:
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


    def _stream_error(self, body: dict, message: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        first = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": 0, "model": body.get("model"),
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
        self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
        err = {"error": {"message": message, "type": "invalid_request_error", "code": "tool_use_failed"}}
        self.wfile.write(f"data: {json.dumps(err)}\n\n".encode())
        self.wfile.flush()


def start() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"
