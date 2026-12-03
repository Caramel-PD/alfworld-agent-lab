"""CPU-only timing of online scheduling logic, excluding feature reconstruction and inference."""
import json
import platform
from pathlib import Path
import statistics
from time import perf_counter_ns
from revision.policy import decide
from revision.run import atomic


def main():
    root=Path("revision/training")
    model=json.loads(Path("revision/trigger.json").read_text())
    trace=Path("revision/runs/collected_v6/train/collect/trace.jsonl")
    states=[(r["hard"],r["soft"],r["features"],"0"*64+":"+str(r["step"]))
            for line in trace.read_text(encoding="utf8").splitlines() for r in json.loads(line)["records"]]
    result={}
    for policy in ("rule","learn_balanced","fixed5"):
        samples=[]
        for rep in range(10):
            start=perf_counter_ns()
            for hard,soft,features,key in states:
                decide(policy,hard,soft,features,key,model)
            per_state=(perf_counter_ns()-start)/len(states)/1000
            if rep:  # first pass warms the interpreter and data pages
                samples.append(per_state)
        result[policy]=dict(median_us=statistics.median(samples),min_us=min(samples),max_us=max(samples))
    atomic(root/"trigger_cost.json",dict(cpu=platform.processor(),system=platform.platform(),python=platform.python_version(),
           states=len(states),rounds=9,microseconds_per_state=result,
           scope="Control decision only, cached pre-action features. Same length public key surrogate. No environment steps or LLM requests."))
if __name__=="__main__":
    main()
