"""Audit two-step counterfactual continuations on held-out TRAIN games with no LLM."""
import json
from pathlib import Path
from collections import Counter
from agent_base import AlfworldEnv
from agent_loop import Agent
from strategies.base import AgentState
from memory import ObservationMemory
from action_parser import guard_action
from revision.policy import Buffer, cycle, search_phase
from revision.run import atomic


def audit():
    root=Path("revision/training")
    parts=json.loads((root/"partitions.json").read_text())
    es=[json.loads(x) for x in Path("revision/runs/collected_v6/train/collect/trace.jsonl").read_text().splitlines()]
    examples={(r["game"],r["step"]):r for r in (json.loads(x) for x in (root/"examples.jsonl").read_text().splitlines())}
    held=[e for e in es if parts[e["game_file"]]=="test"]
    additional=[]
    env=AlfworldEnv("revision/environment.yaml",split="train",game_files=[e["game_file"] for e in es])
    guard=Agent.__new__(Agent)
    guard.env=env
    checked=[]
    try:
        for ep in es:
            game=ep["game_file"]
            rs=ep["records"]
            for i,step in enumerate(rs):
                if step["hard"] or (parts[game]!="test" and not step["soft"]):
                    continue
                # Use the official reset & action interface. No file, hidden state or expert action is read.
                env._load_game(game)
                m=ObservationMemory(env.task_desc)
                state=AgentState(task_desc=env.task_desc,memory=m)
                m.observe("",env.obs,env.admissible_commands)
                old_search=False
                for prior in rs[:i]:
                    if prior["llm_called"]:
                        old_search=(prior["phase"]=="search")
                    cmd=prior["action"]
                    obs,done,_=env.step(cmd)
                    if obs!=prior["observation"] or done:
                        raise ValueError(f"Nonreproducible prefix: {game} step {prior['step']}")
                    m.observe(cmd,obs,env.admissible_commands)
                    state.history.append((cmd,obs))
                b=Buffer(list(step["plan_before"]),list(step["route_before"]),old_search)
                # Separate semantic opportunity measure, recorded before the branch.
                available=set(env.admissible_commands)
                here=m.location
                targets=[obj for obj,place in m.targets.items() if place==here and obj not in m.completed_objects()
                         and f"take {obj} from {here}" in available and m.holding=="nothing"]
                lamps=[obj for obj,place in m.lamps.items() if place==here and m.light_task and m.holding!="nothing"
                       and "use "+obj in available]
                leaves_known_opportunity=bool(targets or lamps) and step["cached_action"].startswith("go to ") and step["cached_action"][6:]!=here
                sequence=[]
                outcome=None
                reason="empty_before_two_steps"
                for j in range(2):
                    legal=set(env.admissible_commands)
                    proposed,origin=b.next(state,legal,True,True)
                    if j==0 and (proposed,origin)!=(step["cached_action"],step["cached_origin"]):
                        raise ValueError("Replayed cached candidate differs")
                    if not proposed:
                        break
                    if proposed not in legal:
                        outcome,reason=1,"next_inadmissible"
                        break
                    action,fix=guard_action(proposed,env.admissible_commands)
                    if guard._goal_violation(action,state):
                        action,fix="look","rejected_goal_contract"
                    b.consume(proposed,origin)
                    obs,done,win=env.step(action)
                    m.observe(action,obs,env.admissible_commands)
                    state.history.append((action,obs))
                    sequence.append(dict(candidate=proposed,action=action,observation=obs,origin=origin))
                    if fix.startswith("rejected") or env.action_failed(obs) or cycle(state.history):
                        outcome,reason=1,"rejection_failure_or_cycle"
                        break
                    if done:
                        outcome=0 if win or j==1 else None
                        reason="win" if win else "timeout"
                        break
                    next_action,_=b.next(state,set(env.admissible_commands),True,True)
                    if next_action and next_action not in env.admissible_commands:
                        outcome,reason=1,"next_inadmissible"
                        break
                    if j==1:
                        outcome,reason=0,"two_steps_observed"
                original=examples[game,i+1]
                group=checked if parts[game]=="test" else additional
                group.append(dict(game=game,step=i+1,soft=step["soft"],called=step["llm_called"],
                               role=parts[game],passes_visible_target=leaves_known_opportunity,factual_action=step["action"],
                               factual=original["label"],counterfactual=outcome,reason=reason,replay=sequence))
            print("Replay audit (train only):",es.index(ep)+1,"/",len(es),flush=True)
    finally:
        env.close()
    (root/"replay_examples.jsonl").write_text("".join(json.dumps(r)+"\n" for r in checked),encoding="utf8")
    all_soft=[r for r in checked+additional if r["soft"]]
    (root/"replay_soft_all.jsonl").write_text("".join(json.dumps(r)+"\n" for r in all_soft),encoding="utf8")
    by_rule={}
    for name in ("discovery","contract","effect_mismatch","no_progress","stale_route"):
        sub=[r for r in all_soft if name in r["soft"]]
        known=[r for r in sub if r["counterfactual"] is not None]
        by_rule[name]=dict(fires=len(sub),known=len(known),bad=sum(r["counterfactual"] for r in known),
                           walks_away=sum(r["passes_visible_target"] for r in sub))
    atomic(root/"rule_replay_all.json",dict(total_soft=len(all_soft),counts=by_rule,
           check="all 102 training games, descriptive only, counts overlap if rules cofire"))
    both=[r for r in checked if r["factual"] is not None and r["counterfactual"] is not None]
    rule=[r for r in checked if r["soft"] and r["counterfactual"] is not None]
    atomic(root/"replay_metrics.json",dict(games=len(held),eligible=len(checked),paired=len(both),
            agreement=sum(r["factual"]==r["counterfactual"] for r in both),soft_observed=len(rule),
            soft_bad=sum(r["counterfactual"] for r in rule),labels=dict(Counter(str(r["counterfactual"]) for r in checked)),
            llm_calls=0))

if __name__=="__main__":
    audit()
