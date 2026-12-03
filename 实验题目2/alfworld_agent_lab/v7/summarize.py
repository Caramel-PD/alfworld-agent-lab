"""Quick per-condition summary of v7 traces: success, calls, steps, latency, tokens, by task type.

Usage: python -m v7.summarize v7/runs/prompt/prompt
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(root):
    out = {}
    for trace in sorted(Path(root).glob("*/trace.jsonl")):
        eps = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines()]
        n = len(eps)
        by = defaultdict(lambda: [0, 0])
        for e in eps:
            by[e["task_type"]][0] += e["success"]
            by[e["task_type"]][1] += 1
        mean = lambda k: sum(e[k] for e in eps) / n
        out[trace.parent.name] = dict(
            n=n, wins=sum(e["success"] for e in eps), calls=round(mean("llm_calls"), 2),
            steps=round(mean("steps"), 2), latency=round(mean("llm_latency_total"), 1),
            tokens_in=round(mean("prompt_tokens")), shadow=round(mean("shadow_calls"), 2),
            by_type={k[:12]: f"{v[0]}/{v[1]}" for k, v in sorted(by.items())})
    return out


if __name__ == "__main__":
    for name, s in summarize(sys.argv[1]).items():
        print(name, json.dumps(s, ensure_ascii=False))
