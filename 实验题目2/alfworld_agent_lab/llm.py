"""Measured local/API inference; every request attempt is counted explicitly."""
from __future__ import annotations
import time

class LLMClient:
    def __init__(self,base_url="http://localhost:11434/v1",api_key="ollama",model="qwen2.5:7b-instruct",temperature=0.0,max_tokens=256):
        from openai import OpenAI
        self.client=OpenAI(base_url=base_url,api_key=api_key,max_retries=0,timeout=180)
        self.model=model; self.temperature=temperature; self.max_tokens=max_tokens
        self.call_count=0; self.total_latency=0.; self.failed_attempts=0
        self.prompt_tokens=0; self.completion_tokens=0; self.last_usage={}
    def chat(self,prompt,allowed_actions=None):
        start=time.perf_counter(); self.last_usage={}
        options={}
        if allowed_actions:
            schema={"type":"object","properties":{
                "thought":{"type":"string","maxLength":160},
                "action":{"type":"string","enum":list(allowed_actions)},
                "plan":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":6}},
                "required":["thought","action","plan"],"additionalProperties":False}
            options['response_format']={"type":"json_schema","json_schema":{"name":"household_plan","strict":True,"schema":schema}}
        try:
            for attempt in range(3):
                self.call_count+=1
                try:
                    response=self.client.chat.completions.create(model=self.model,
                        messages=[{"role":"user","content":prompt}],temperature=self.temperature,
                        max_tokens=self.max_tokens,seed=42,**options)
                    text=response.choices[0].message.content or ""
                    usage=response.usage
                    self.last_usage={"prompt_tokens":usage.prompt_tokens if usage else 0,
                                     "completion_tokens":usage.completion_tokens if usage else 0}
                    self.prompt_tokens+=self.last_usage['prompt_tokens']; self.completion_tokens+=self.last_usage['completion_tokens']
                    return text.strip(),time.perf_counter()-start
                except Exception:
                    self.failed_attempts+=1
                    if attempt==2: raise
                    time.sleep(.5*(attempt+1))
        finally: self.total_latency+=time.perf_counter()-start
    def stats(self):
        return dict(call_count=self.call_count,total_latency=self.total_latency,
                    avg_latency=self.total_latency/self.call_count if self.call_count else 0,
                    failed_attempts=self.failed_attempts,prompt_tokens=self.prompt_tokens,completion_tokens=self.completion_tokens)


class ScriptLLMClient:
    """Mock backend that replays a hand-written oracle policy heuristically.

    It does NOT solve ALFWorld; it produces legal-looking actions so the whole
    pipeline (env, strategies, parsing, metrics) can be smoke-tested without a
    GPU. Success rates with this backend are meaningless.
    """

    def __init__(self):
        self.call_count = 0
        self.total_latency = 0.0

    def chat(self, prompt: str) -> tuple[str, float]:
        self.call_count += 1
        # naive but deterministic: pick the first admissible-looking command
        # mentioned in the prompt's "admissible commands" section
        action = "look"
        if "admissible commands:" in prompt.lower():
            section = prompt.lower().rsplit("admissible commands:", 1)[1]
            line = section.strip().splitlines()[0]
            commands = [cmd.strip() for cmd in line.split(",") if cmd.strip()]
            if commands:
                action = commands[0]
        if "PLAN:" in prompt or "plan" in prompt[:200].lower():
            return f"Thought: I should follow a simple plan.\nPlan:\n1. {action}\n", 0.01
        return f"Thought: proceed with the next legal action.\nAction: {action}\n", 0.01

    def stats(self) -> dict:
        return {
            "call_count": self.call_count,
            "total_latency": self.total_latency,
            "avg_latency": 0.0,
        }
