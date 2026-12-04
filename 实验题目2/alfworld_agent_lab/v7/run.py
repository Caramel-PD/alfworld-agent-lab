"""Run one (manifest, policy) condition against one vLLM server. Resumable and source-stamped.

Usage:
  python -m v7.run --manifest v7/manifests/dev.json --policy react --label dev --port 8000
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from agent_base import AlfworldEnv
from v7.agent import POLICIES, V7Agent
from v7.prompting import MODEL_NAME, Planner

RUNTIME = ["agent_base.py", "agent_loop.py", "action_parser.py", "memory.py", "llm.py",
           "strategies/base.py", "strategies/event_triggered.py", "revision/model.py",
           "v7/agent.py", "v7/prompting.py", "v7/prompt.txt", "v7/examples.py", "v7/run.py",
           "revision/environment.yaml"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def served_model(port):
    with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
        data = json.load(r)["data"]
    return [m["id"] for m in data]


def completed_games(trace):
    done = []
    if not trace.exists():
        return done
    with trace.open("rb+") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                (trace.parent / f"partial_{offset}.bin").write_bytes(line)
                handle.seek(offset)
                handle.truncate()
                break
            done.append(json.loads(line)["game_file"])
    return done


def run(manifest, policy, label, port, variant, trigger_path, verbose, root="v7/runs"):
    spec = json.loads(Path(manifest).read_text(encoding="utf-8"))
    spec["game_files"] = [os.path.expandvars(g) for g in spec["game_files"]]
    out = Path(root) / label / spec["name"] / (policy if variant == "B" else f"{policy}@{variant}")
    out.mkdir(parents=True, exist_ok=True)
    needs_trigger = policy.startswith("learn_")
    files = [*RUNTIME, manifest] + ([trigger_path] if needs_trigger else [])
    models = served_model(port)
    if MODEL_NAME not in models:
        raise RuntimeError(f"vLLM on port {port} serves {models}, expected {MODEL_NAME}")
    identity = dict(policy=policy, variant=variant, hashes={f: digest(f) for f in files}, model=MODEL_NAME,
                    weights_sha256=os.environ.get("WEIGHTS_SHA256", ""), temperature=0.0, max_tokens=256,
                    max_steps=50, seed=42)
    meta, trace = out / "metadata.json", out / "trace.jsonl"
    if meta.exists():
        if json.loads(meta.read_text())["identity"] != identity:
            raise RuntimeError(f"Source or inputs changed since this run started. Use a new label: {out}")
    else:
        atomic(meta, dict(identity=identity, started=stamp(), host=os.uname().nodename,
                          gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""), port=port))
    ids = spec["game_files"]
    done = completed_games(trace)
    if done != ids[:len(done)]:
        raise RuntimeError("Trace order differs from manifest")
    if (out / "COMPLETE.json").exists() and done == ids:
        return out
    trigger = json.loads(Path(trigger_path).read_text()) if needs_trigger else None
    pending = ids[len(done):]
    env = AlfworldEnv("revision/environment.yaml", split=spec["split"], game_files=pending)
    planner = Planner(f"http://127.0.0.1:{port}/v1")
    hygiene = policy != "learn_balanced_nohygiene"
    agent = V7Agent(env, planner, variant=variant, hygiene=hygiene)
    try:
        with trace.open("ab") as handle:
            while env.reset_next():
                before = planner.call_count
                t0 = time.perf_counter()
                ep = agent.run(policy, trigger, verbose)
                used = planner.call_count - before
                if ep["llm_calls"] + sum(r["shadow"]["attempts"] for r in ep["records"] if r["shadow"] and not r["shadow"]["adopted"]) != used:
                    raise AssertionError("Call accounting mismatch")
                handle.write((json.dumps(ep, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                handle.flush()
                os.fsync(handle.fileno())
                done.append(ep["game_file"])
                print(f"{out}: {len(done)}/{len(ids)} success={ep['success']} calls={ep['llm_calls']} "
                      f"steps={ep['steps']} {time.perf_counter()-t0:.0f}s", flush=True)
    finally:
        env.close()
    atomic(out / "COMPLETE.json", dict(finished=stamp(), games=len(ids), trace_sha256=digest(trace)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--policy", nargs="+", choices=POLICIES, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--variant", choices=["A", "B", "C"], default="B")
    p.add_argument("--trigger", default="v7/trigger.json")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    for policy in a.policy:
        run(a.manifest, policy, a.label, a.port, a.variant, a.trigger, a.verbose)


if __name__ == "__main__":
    main()
