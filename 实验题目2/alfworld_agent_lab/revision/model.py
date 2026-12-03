"""One schema and inference configuration for all scheduling policies."""
import json
import os
import re
import time
from pathlib import Path

from llm import LLMClient

TEMPLATE = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")


def decode(raw, actions, length_limited):
    """Salvage only complete JSON fields from a token-limited response."""
    try:
        return json.loads(raw), "complete"
    except json.JSONDecodeError:
        if not length_limited:
            raise
    # Decode top-level keys in order, stopping at the first incomplete value.
    # No string search across arbitrary thought text or partially written actions.
    dec = json.JSONDecoder()
    partial = {}
    pos = re.match(r"\s*\{\s*", raw)
    if not pos:
        raise ValueError("Truncated JSON without a top-level object")
    i = pos.end()
    while i < len(raw):
        try:
            key, i = dec.raw_decode(raw, i)
            colon = re.match(r"\s*:\s*", raw[i:])
            if not isinstance(key, str) or not colon:
                break
            value, i = dec.raw_decode(raw, i + colon.end())
            partial[key] = value
            comma = re.match(r"\s*,\s*", raw[i:])
            if not comma:
                break
            i += comma.end()
        except json.JSONDecodeError:
            break
    action = partial.get("action")
    if action not in actions:
        raise ValueError("No complete model-selected action before token cap")
    partial.setdefault("plan", [action])
    partial.setdefault("search_list", [])
    return partial, "token_cap_complete_fields"


class Planner(LLMClient):
    def __init__(self):
        super().__init__(base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))

    def propose(self, prompt, actions, locations):
        properties = {
            "thought": {"type": "string", "maxLength": 125},
            "action": {"type": "string", "enum": actions},
            "plan": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6},
            "search_list": {"type": "array", "minItems": min(4,len(locations)), "maxItems": 8,
                            "items": {"type": "string", **({"enum": locations} if locations else {})}},
        }
        if not locations:
            properties["search_list"] = {"const": []}
        schema = {"type": "object", "properties": properties, "required": list(properties),
                  "additionalProperties": False}
        call_start_input = self.prompt_tokens
        call_start_output = self.completion_tokens
        start = time.perf_counter()
        for attempt in range(1, 4):
            self.call_count += 1
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=[{"role":"user","content":prompt}],
                    temperature=self.temperature, seed=42, max_tokens=self.max_tokens,
                    response_format={"type":"json_schema","json_schema":{"name":"plan","strict":True,"schema":schema}},
                )
                raw = response.choices[0].message.content or ""
                usage = response.usage
                if usage is None:
                    raise RuntimeError("Missing token counts")
                self.prompt_tokens += usage.prompt_tokens
                self.completion_tokens += usage.completion_tokens
                info, parse_status = decode(raw, actions, response.choices[0].finish_reason == 'length')
                if not isinstance(info.get("action"), str) or info["action"] not in actions:
                    raise ValueError("Model did not return a current candidate")
                if not all(isinstance(info.get(k),list) and all(isinstance(x,str) for x in info[k])
                           for k in ["plan","search_list"]):
                    raise ValueError("Malformed plan or search list")
                if len(info["plan"])>6 or len(info["search_list"])>8:
                    raise ValueError("Overlong structured plan")
                elapsed = time.perf_counter()-start
                self.total_latency += elapsed
                return info, dict(raw_output=raw, parse_status=parse_status, latency=elapsed, attempts=attempt,
                                  prompt_tokens=self.prompt_tokens-call_start_input,
                                  completion_tokens=self.completion_tokens-call_start_output)
            except Exception:
                self.failed_attempts += 1
                if attempt == 3:
                    raise
                time.sleep(attempt * 0.5)

