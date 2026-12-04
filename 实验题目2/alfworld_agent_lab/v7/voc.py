"""Workflow step 6 (H6): counterfactual value of computation on held-out train games.

For a sampled decision point t in a collect episode, rebuild the exact public state by replaying the
recorded prefix (the simulator is deterministic and no model call is needed), then run two branches to
the end with the same continuation policy (fixed k=3 with executor):
  A: call the model now;  B: keep executing the cached plan now.
VoC = success(A) - success(B); when both succeed, also record steps(B) - steps(A).

Usage: python -m v7.voc --port 18601 --points 240
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from agent_base import AlfworldEnv
from v7.agent import V7Agent
from v7.prompting import Planner

OUT = Path("v7/analysis")


class ReplayThenLive:
    """Planner wrapper: replays the recorded outputs for the prefix, then calls the live model."""

    def __init__(self, live, recorded):
        self.live, self.recorded = live, list(recorded)
        self.call_count = 0

    def propose(self, prompt, actions, locations):
        if self.recorded:
            out = self.recorded.pop(0)
            return out, dict(raw_output="", parse_status="replay", latency=0., attempts=0,
                             prompt_tokens=0, completion_tokens=0)
        before = self.live.call_count
        out, usage = self.live.propose(prompt, actions, locations)
        self.call_count += self.live.call_count - before
        return out, usage


def sample_points(examples, partitions, n, seed=42):
    """Stratify held-out decision points by learned score tercile (plan step 6.1)."""
    rows = [r for r in examples if partitions[r["game"]] == "test"]
    rows.sort(key=lambda r: r["score"])
    k = len(rows) // 3
    bands = {"low": rows[:k], "mid": rows[k:2 * k], "high": rows[2 * k:]}
    rng = random.Random(seed)
    picked = []
    for band, pool in bands.items():
        for r in rng.sample(pool, min(n // 3, len(pool))):
            picked.append({**r, "band": band})
    return picked


def run_branch(game, prefix, t, call_now, port):
    """Replay the recorded prefix (steps 1..t-1) with its recorded model outputs, then branch at step t."""
    env = AlfworldEnv("revision/environment.yaml", split="train", game_files=[game])
    env.reset_next()
    recorded = [json.loads(r["raw_output"]) for r in prefix if r["llm_called"]]
    planner = ReplayThenLive(Planner(f"http://127.0.0.1:{port}/v1"), recorded)
    agent = V7Agent(env, planner, variant="B")
    agent.branch = dict(step=t, call=call_now, calls=[r["llm_called"] for r in prefix],
                        obs=[r["observation"] for r in prefix])
    try:
        ep = agent.run("voc_branch")
    finally:
        env.close()
    ep["live_calls"] = planner.call_count
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--points", type=int, default=240)
    ap.add_argument("--trace", nargs="+", default=[f"v7/runs/collect/train_s{i}/collect/trace.jsonl" for i in range(4)])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    examples = [json.loads(l) for l in Path("v7/training/examples.jsonl").read_text().splitlines()]
    partitions = json.loads(Path("v7/training/partitions.json").read_text())
    episodes = {}
    for t in a.trace:
        for l in Path(t).read_text().splitlines():
            e = json.loads(l)
            episodes[e["game_file"]] = e
    points = sample_points(examples, partitions, a.points)
    done_path = OUT / "voc_points.jsonl"
    done = {(d["game"], d["step"]) for d in map(json.loads, done_path.read_text().splitlines())} if done_path.exists() else set()
    with done_path.open("a") as f:
        for p in points:
            if (p["game"], p["step"]) in done:
                continue
            ep = episodes[p["game"]]
            prefix = ep["records"][:p["step"] - 1]
            res = {}
            for call_now in (True, False):
                try:
                    b = run_branch(p["game"], prefix, p["step"], call_now, a.port)
                    res["A" if call_now else "B"] = dict(success=b["success"], steps=b["steps"],
                                                         live_calls=b["live_calls"], replay_ok=b["replay_ok"])
                except Exception as exc:  # e.g. a token-capped recorded output that is not valid JSON
                    res["A" if call_now else "B"] = dict(success=False, steps=0, live_calls=0,
                                                         replay_ok=False, error=repr(exc)[:200])
            f.write(json.dumps(dict(game=p["game"], step=p["step"], band=p["band"], score=p["score"],
                                    label=p["label"], **res)) + "\n")
            f.flush()
    rows = [json.loads(l) for l in done_path.read_text().splitlines()]
    ok = [r for r in rows if r["A"]["replay_ok"] and r["B"]["replay_ok"]]
    summary = defaultdict(dict)
    for band in ("low", "mid", "high"):
        rs = [r for r in ok if r["band"] == band]
        if rs:
            voc = [int(r["A"]["success"]) - int(r["B"]["success"]) for r in rs]
            both = [r["B"]["steps"] - r["A"]["steps"] for r in rs if r["A"]["success"] and r["B"]["success"]]
            summary[band] = dict(n=len(rs), mean_voc=sum(voc) / len(rs),
                                 saved_rescued=sum(v == 1 for v in voc), lost=sum(v == -1 for v in voc),
                                 mean_steps_saved_when_both_win=(sum(both) / len(both)) if both else None)
    result = dict(points=len(rows), replay_consistent=len(ok), dropped=len(rows) - len(ok), bands=summary,
                  H6_holds=bool(summary.get("high") and summary.get("low")
                                and summary["high"]["mean_voc"] > summary["low"]["mean_voc"]))
    (OUT / "voc.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
