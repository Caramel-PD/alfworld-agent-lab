"""Replay measured model outputs in the official environment and verify every recorded decision."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import json
from pathlib import Path
from agent_base import AlfworldEnv
from revision.episode import RevisedAgent
from revision.model import decode
from revision.run import RUNTIME, atomic, digest

class RecordedPlanner:
    def __init__(self,records):
        self.replies=deque(r if r["llm_called"] else r["shadow"] for r in records if r["llm_called"] or r["shadow"])

    def propose(self,prompt,actions,locations):
        if not self.replies:
            raise ValueError("Replay requested an unrecorded model decision")
        step=self.replies.popleft()
        result,_=decode(step["raw_output"],actions,step.get("parse_status")=="token_cap_complete_fields")
        if result["action"] not in actions:
            raise ValueError("Model action absent from freshly reconstructed candidate set")
        # Non-enumerated model entries are filtered by the same recorded executor.
        usage={k:step[k] for k in ("raw_output","attempts","latency","prompt_tokens","completion_tokens")}
        assert usage["latency"]>0 and usage["attempts"]>0 and usage["completion_tokens"]>0
        return result,usage


def verify_condition(job):
    label,split,policy=job
    root=Path("revision/runs")/label/split/policy
    trace=root/"trace.jsonl"
    stamp=json.loads((root/"COMPLETE.json").read_text())
    assert stamp["trace_sha256"]==digest(trace) and stamp["meta_sha256"]==digest(root/"metadata.json")
    spec=json.loads(Path(f"revision/manifests/{split}.json").read_text())
    env=AlfworldEnv("revision/environment.yaml",split=spec["split"],game_files=spec["game_files"])
    model_path="revision/supplement.json" if label=="random40_v6" else "revision/trigger.json"
    model=json.loads(Path(model_path).read_text()) if policy.startswith("learn_") else None
    counts=Counter()
    try:
        with trace.open(encoding="utf8") as f:
            for game,line in zip(spec["game_files"],f,strict=True):
                expected=json.loads(line)
                assert env.reset_next() and env.game_file==game==expected["game_file"]
                replay=RecordedPlanner(expected["records"])
                actual=RevisedAgent(env,replay).run(policy,model)
                assert not replay.replies and actual["success"]==expected["success"]
                for a,b in zip(actual["records"],expected["records"],strict=True):
                    for key in ("step","phase","features","hard","soft","risk","cached_action","cached_origin","action",
                                "requested_action","validation","observation","effect_ok","cycle_after","env_failed",
                                "llm_called","trigger","origin","plan_before","route_before","plan_remaining",
                                "search_remaining","plan_version","events"):
                        if a[key]!=b[key]:
                            raise ValueError(f"{root}: {game}, step {b['step']}, {key}: {a[key]!r} vs {b[key]!r}")
                    assert (a["shadow"] is None)==(b["shadow"] is None)
                for key in ("task_desc","task_type","steps","llm_calls","shadow_calls","prompt_tokens","completion_tokens"):
                    assert actual[key]==expected[key],(game,key)
                counts.update(games=1,steps=actual["steps"],recorded_requests=actual["llm_calls"]+actual["shadow_calls"])
    finally:
        env.close()
    key=f"{label}/{split}/{policy}"
    result=dict(counts,trace_sha256=stamp["trace_sha256"])
    print("Verified official replay:",key,counts["games"],flush=True)
    return key,result


def audit(workers=1, resume=False):
    out=Path("revision/analysis")
    out.mkdir(exist_ok=True)
    design=json.loads(Path("revision/design.json").read_text())
    work=[("pilot2","dev",k) for k in ("react","rule")]+[("collected_v6","train","collect"),("dev_model_v6","dev","learn_balanced")]
    for split in ("seen","unseen","ablation"):
        work.extend(("formal_v6",split,k) for k in design["formal"][split])
    work.append(("random40_v6","ablation","learn_balanced"))
    checkpoints=Path("revision/qa/replay_checkpoints")
    checkpoints.mkdir(parents=True,exist_ok=True)
    common={str(f):digest(f) for f in [*RUNTIME,__file__]}
    common.update(alfworld=version("alfworld"),textworld=version("textworld"))
    results={}
    sources={}
    pending=[]
    for job in work:
        label,split,policy=job
        key="/".join(job)
        root=Path("revision/runs")/key
        paths=[root/"trace.jsonl",root/"metadata.json",root/"COMPLETE.json",Path(f"revision/manifests/{split}.json")]
        if policy.startswith("learn_"):
            paths.append(Path("revision/supplement.json" if label=="random40_v6" else "revision/trigger.json"))
        sources[key]={**common,**{str(p):digest(p) for p in paths}}
        path=checkpoints/("_".join(job)+".json")
        if resume and path.is_file():
            prior=json.loads(path.read_text(encoding="utf8"))
            if prior["sources"]==sources[key]:
                results[key]=prior["result"]
                continue
        pending.append(job)

    # Each process owns an independent environment. Only the parent writes completed receipts.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(verify_condition,job) for job in pending]
        for future in as_completed(futures):
            key,result=future.result()
            results[key]=result
            atomic(checkpoints/(key.replace("/","_")+".json"),dict(sources=sources[key],result=result))
    ordered={"/".join(job):results["/".join(job)] for job in work}
    atomic(out/"official_replay.json",dict(runs=ordered,games=sum(v["games"] for v in ordered.values()),
           steps=sum(v["steps"] for v in ordered.values()),new_model_requests=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=range(1,5),default=1)
    parser.add_argument("--resume",action="store_true",help="Reuse completed condition receipts with matching source and trace hashes")
    args=parser.parse_args()
    audit(args.workers,args.resume)
