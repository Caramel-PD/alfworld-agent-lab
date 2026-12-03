"""Recount the previous report's search-cost hypothesis from its original raw traces."""
from collections import Counter
import json
from pathlib import Path
from action_parser import canonical_action

def read(policy):
    path, = Path(f"results/final_seen/{policy}").glob("trace_*.jsonl")
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]

def main():
    counts=Counter()
    for game in read("event"):
        taken=False
        previous=None
        for step in game["records"]:
            phase="delivery" if taken else "pre_take"
            counts[phase+"_steps"]+=1
            counts[phase+"_calls"]+=int(step["llm_called"])
            if previous and previous["action"].startswith("go to ") and "is closed" in previous["observation"].lower() and step["action"]=="open "+previous["action"][6:] and step["llm_called"]:
                counts["call_open_immediately_after_arrival_closed"]+=1
                counts[phase+"_call_open_after_closed"]+=1
            taken |= step["action"].startswith("take ") and "you pick up" in step["observation"].lower()
            previous=step
    agreement=Counter()
    for game in read("react"):
        taken=False
        previous_tail=[]
        for idx,step in enumerate(game["records"]):
            phase="delivery" if taken else "pre_take"
            if idx:
                agreement[phase+"_transitions"]+=1
                if previous_tail:
                    agreement[phase+"_available"]+=1
                    same=previous_tail[0]==canonical_action(step["action"])
                    agreement[phase+"_same"]+=int(same)
                    if not same and previous_tail[0].startswith("go to ") and step["action"].startswith("go to "):
                        agreement[phase+"_different_destination"]+=1
            raw=json.loads(step["raw_output"])
            plan=[canonical_action(x) for x in raw["plan"]]
            previous_tail=plan[1:] if plan and plan[0]==canonical_action(raw["action"]) else plan
            taken |= step["action"].startswith("take ") and "you pick up" in step["observation"].lower()
    out=dict(event=dict(counts),react_agreement=dict(agreement),
             phase="pre_take includes first successful take; raw ReAct plan tails evaluated only where available; absent tails separately counted")
    Path("revision/legacy_diagnosis.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out)
if __name__=="__main__":
    main()
