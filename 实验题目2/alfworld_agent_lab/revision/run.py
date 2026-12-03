"""Run a resumable, source-identified real-model experiment in the course container."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile

from agent_base import AlfworldEnv
from revision.episode import RevisedAgent
from revision.model import Planner

RUNTIME = ["agent_base.py", "agent_loop.py", "action_parser.py", "memory.py", "llm.py",
           "strategies/base.py", "strategies/event_triggered.py", "revision/policy.py",
           "revision/episode.py", "revision/model.py", "revision/run.py", "revision/prompt.txt",
           "revision/environment.yaml", "revision/design.json", "revision/__init__.py"]
POLICIES = ["react","fixed3","fixed5","rule","learn_economy","learn_balanced","learn_safe",
            "no_list","fixed5_repair","collect"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def api(path, data=None):
    server = os.environ.get("LLM_BASE_URL","http://localhost:11434/v1").removesuffix("/v1")
    req = Request(server+path, data=json.dumps(data).encode() if data is not None else None,
                  headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def run(split, policy, label, verbose=False):
    manifest = Path(f"revision/manifests/{split}.json")
    spec = json.loads(manifest.read_text())
    out = Path("revision/runs") / label / split / policy
    out.mkdir(parents=True, exist_ok=True)
    model_path = Path("revision/trigger.json")
    files = [*RUNTIME, manifest.as_posix()] + ([model_path.as_posix()] if policy.startswith("learn_") else [])
    hashes = {f:digest(f) for f in files}
    old = json.loads(Path("configs/protocol_frozen_v5.json").read_text())
    server = api("/api/version")
    matches = [m for m in api("/api/tags")["models"] if m["name"] == old["model"]["name"]]
    if server != old["model_server"] or len(matches)!=1 or matches[0]["digest"]!=old["model"]["digest"]:
        raise RuntimeError("Model identity or server version differs from the frozen configuration")
    identity = dict(policy=policy, hashes=hashes, model=matches[0]["digest"], server=server,
                    seed=42, temperature=0., max_tokens=256, max_steps=50)
    meta = out/"metadata.json"
    trace = out/"trace.jsonl"
    if meta.exists():
        if json.loads(meta.read_text())["identity"] != identity:
            raise RuntimeError(f"Source or input changed. Choose a new output label: {out}")
    else:
        api("/api/generate",{"model":matches[0]["name"],"keep_alive":"30m"})
        with zipfile.ZipFile(out/"sources.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f,f)
        atomic(meta, dict(identity=identity, started=stamp(), loaded=api("/api/ps"), warmup="load only"))
    ids = spec["game_files"]
    completed = []
    if trace.exists():
        with trace.open("rb+") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    # Preserve any interrupted last write for audit, then rerun just that game.
                    (out/f"partial_{offset}.bin").write_bytes(line)
                    handle.seek(offset)
                    handle.truncate()
                    break
                completed.append(json.loads(line)["game_file"])
    if completed != ids[:len(completed)]:
        raise RuntimeError("Trace game order differs from manifest")
    mark = out/"COMPLETE.json"
    if mark.exists():
        if completed != ids or digest(trace) != json.loads(mark.read_text())["trace_sha256"]:
            raise RuntimeError("Completed trace changed")
        return
    trigger = json.loads(model_path.read_text()) if policy.startswith("learn_") else None
    pending = ids[len(completed):]
    if pending:
        env = AlfworldEnv("revision/environment.yaml",split=spec["split"],game_files=pending)
        planner = Planner()
        agent = RevisedAgent(env,planner)
        try:
            with trace.open("ab") as handle:
                while env.reset_next():
                    before = planner.call_count
                    try:
                        ep = agent.run(policy, trigger, verbose)
                    except Exception as exc:
                        atomic(out/f"incident_{len(completed)}_{int(datetime.now().timestamp())}.json",
                               dict(game=env.game_file,step=env.moves,attempts=planner.call_count-before,
                                    error=repr(exc),when=stamp()))
                        raise
                    assert ep["llm_calls"]+ep["shadow_calls"]==planner.call_count-before
                    handle.write((json.dumps(ep,ensure_ascii=False,separators=(",",":"))+"\n").encode())
                    handle.flush()
                    os.fsync(handle.fileno())
                    completed.append(ep["game_file"])
                    print(f"{label}/{split}/{policy}: {len(completed)}/{len(ids)} completed",flush=True)
        finally:
            env.close()
    assert completed == ids
    atomic(mark,dict(finished=stamp(),games=len(ids),trace_sha256=digest(trace),meta_sha256=digest(meta)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["demo","dev","train","seen","unseen","ablation"], required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES,required=True)
    parser.add_argument("--label",required=True)
    parser.add_argument("--verbose",action="store_true")
    args = parser.parse_args()
    for policy in args.policies:
        run(args.split,policy,args.label,args.verbose)


if __name__=="__main__":
    main()
