"""Verify source identity, episode order and measured totals before paired analysis."""
from collections import Counter
import csv
import json
from math import sqrt
from pathlib import Path
import zipfile
import hashlib
import numpy as np

from revision.run import RUNTIME, digest
from revision.pipeline import validate_manifests, FORMAL

ROOT=Path("revision")
NAMES={"react":"逐步重规划","fixed3":"固定 k=3","fixed5":"固定 k=5","rule":"搜索清单与手写规则",
       "learn_economy":"学习触发 20%","learn_balanced":"学习触发 40%","learn_safe":"学习触发 60%",
       "no_list":"移除搜索清单","fixed5_repair":"固定 k=5 加同款执行器"}
TASKS={"pick_and_place_simple":"普通放置","pick_two_obj_and_place":"双物品放置",
       "look_at_obj_in_light":"灯下查看","pick_clean_then_place_in_recep":"清洁",
       "pick_heat_then_place_in_recep":"加热","pick_cool_then_place_in_recep":"冷却"}

def verify_task_balance():
    from agent_base import AlfworldEnv
    expected={"train":17,"dev":2,"seen":10,"unseen":5,"ablation":5}
    split_types={}
    for name,per_type in expected.items():
        manifest=ROOT/"manifests"/f"{name}.json"
        spec=json.loads(manifest.read_text(encoding="utf8"))
        counts=Counter(AlfworldEnv._infer_task_type(g) for g in spec["game_files"])
        if counts != {t:per_type for t in TASKS}:
            raise ValueError(f"Unexpected task mix in {name}: {counts}")
        split_types[name]=dict(games=len(spec["game_files"]),per_type=dict(sorted(counts.items())),
                               manifest_sha256=digest(manifest))
    return split_types


def verify_configuration(meta, policy, split):
    identity=meta["identity"]
    reference=json.loads(Path("configs/protocol_frozen_v5.json").read_text(encoding="utf8"))
    expected={"policy":policy, "server":reference["model_server"], "model":reference["model"]["digest"],
              "seed":42, "temperature":0.0, "max_tokens":256, "max_steps":50}
    for key,value in expected.items():
        if identity.get(key)!=value:
            raise ValueError(f"Run identity differs for {key}: {identity.get(key)}")
    expected_files=set(RUNTIME)|{f"revision/manifests/{split}.json"}
    if policy.startswith("learn_"):
        expected_files.add("revision/trigger.json")
    if set(identity["hashes"])!=expected_files:
        raise ValueError("Incomplete or inconsistent run snapshot")
    loaded=meta["loaded"]["models"]
    if not any(m["name"]==reference["model"]["name"] and m["digest"]==expected["model"] for m in loaded):
        raise ValueError("Loaded Ollama model differs from frozen weights")


def read_games(split,policy,label=FORMAL):
    out=ROOT/"runs"/label/split/policy
    complete=json.loads((out/"COMPLETE.json").read_text())
    trace=out/"trace.jsonl"
    assert complete["trace_sha256"]==digest(trace) and complete["meta_sha256"]==digest(out/"metadata.json")
    meta=json.loads((out/"metadata.json").read_text())
    verify_configuration(meta,policy,split)
    with zipfile.ZipFile(out/"sources.zip") as z:
        for f,sha in meta["identity"]["hashes"].items():
            assert sha==hashlib.sha256(z.read(f)).hexdigest()
            if label==FORMAL:
                assert sha==digest(f)
    episodes=[json.loads(x) for x in trace.read_text(encoding="utf8").splitlines()]
    games=json.loads((ROOT/"manifests"/f"{split}.json").read_text())["game_files"]
    assert games==[e["game_file"] for e in episodes] and len(games)==complete["games"]
    for e in episodes:
        r=e["records"]
        assert e["error"]=="" and len(r)==e["steps"]<=50 and e["steps"]>=1
        assert [s["step"] for s in r]==list(range(1,len(r)+1))
        for k,k2 in (("llm_calls","attempts"),("prompt_tokens","prompt_tokens"),("completion_tokens","completion_tokens")):
            assert sum(s[k2] for s in r)==e[k]
        assert abs(sum(s["latency"] for s in r)-e["llm_latency_total"])<.0001
        for step in r:
            assert bool(step["raw_output"])==step["llm_called"]
            assert (step["attempts"]>0)==step["llm_called"]
            assert (step["latency"]>0)==step["llm_called"]
            if step["llm_called"]:
                assert step["prompt_tokens"]>0 and step["completion_tokens"]>0
            else:
                assert step["prompt_tokens"]==step["completion_tokens"]==0
        if policy!="collect":
            assert not any(s["shadow"] for s in r) and e["shadow_calls"]==0
        else:
            assert sum(s["shadow"]["attempts"] for s in r if s["shadow"])==e["shadow_calls"]
    return episodes

def wilson(win,n):
    z=1.959963984540054
    p=win/n
    denom=1+z*z/n
    half=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    mid=(p+z*z/(2*n))/denom
    return [max(0.,mid-half),min(1.,mid+half)]

def measures(e):
    rs=e["records"]
    return dict(success=int(e["success"]),calls=e["llm_calls"],steps=e["steps"],inference=e["llm_latency_total"],
                wall=e["wall_seconds"],tokens_in=e["prompt_tokens"],tokens_out=e["completion_tokens"],
                search_calls=sum(s["attempts"] for s in rs if s["phase"]=="search"),
                search_steps=sum(s["phase"]=="search" for s in rs),
                delivery_calls=sum(s["attempts"] for s in rs if s["phase"]!="search"),
                local_open=sum(s["origin"]=="local_open" for s in rs),
                route_actions=sum(s["origin"]=="search_list" for s in rs),
                retries=e["llm_calls"]-sum(s["llm_called"] for s in rs))

def summary(es):
    ms=[measures(e) for e in es]
    all_steps=[s for e in es for s in e["records"]]
    elig=[s for s in all_steps if not s["hard"]]
    return dict(n=len(es),wins=sum(e["success"] for e in es),ci=wilson(sum(e["success"] for e in es),len(es)),
                mean={k:float(np.mean([m[k] for m in ms])) for k in ms[0]},
                eligible=len(elig),eligible_rate=sum(s["llm_called"] for s in elig)/len(elig) if elig else None,
                triggers=dict(Counter(s["trigger"] for s in all_steps if s["llm_called"])),
                events=dict(Counter(ev for s in all_steps for ev in s["events"])),
                task={k:[sum(e["success"] for e in es if e["task_type"]==k),sum(e["task_type"]==k for e in es)] for k in TASKS})

def paired(a,b):
    assert [e["game_file"] for e in a]==[e["game_file"] for e in b]
    x,y=[list(map(measures,arr)) for arr in (a,b)]
    same=[i for i in range(len(a)) if a[i]["success"] and b[i]["success"]]
    rng=np.random.default_rng(42)
    ix=rng.integers(0,len(a),size=(10000,len(a)))
    res={}
    for k in ("success","calls","steps","inference","tokens_in","tokens_out","search_calls"):
        diff=np.array([p[k]-q[k] for p,q in zip(x,y)])
        res[k]=dict(delta=float(diff.mean()),ci=[float(v) for v in np.quantile(diff[ix].mean(axis=1),[.025,.975])])
    # Jobs in the same numbered ALFRED scene can share a floor plan.
    # One resampling draw selects whole rooms with replacement, preserving episode weights.
    room_ids=[Path(ep["game_file"]).parent.parent.name.rsplit("-",1)[-1] for ep in a]
    assert all(r.isdigit() for r in room_ids)
    rooms=sorted(set(room_ids))
    index={k:i for i,k in enumerate(rooms)}
    clusters=np.array([index[k] for k in room_ids])
    sizes=np.bincount(clusters,minlength=len(rooms))
    room_draws=rng.integers(0,len(rooms),size=(10000,len(rooms)))
    denominator=sizes[room_draws].sum(axis=1)
    res["room_clusters"]=len(rooms)
    for k in ("calls","success"):
        values=np.array([p[k]-q[k] for p,q in zip(x,y)])
        totals=np.bincount(clusters,weights=values,minlength=len(rooms))
        estimates=totals[room_draws].sum(axis=1)/denominator
        res[k]["room_ci"]=[float(v) for v in np.quantile(estimates,[.025,.975])]
    res["both_won"]=len(same)
    res["discordant"]=[sum(p["success"] and not q["success"] for p,q in zip(a,b)),
                       sum(q["success"] and not p["success"] for p,q in zip(a,b))]
    res["calls_on_both_won"]=float(np.mean([x[i]["calls"]-y[i]["calls"] for i in same])) if same else None
    return res

def matched_examples(policy_pairs):
    """Select cases while both policies still have exactly the same public observation history."""
    examples={"same_action":[], "missed_call":[]}
    for label,left,right in policy_pairs:
        for a,b in zip(left,right,strict=True):
            assert a["game_file"]==b["game_file"]
            for x,y in zip(a["records"],b["records"]):
                if x["llm_called"]!=y["llm_called"]:
                    call,keep=(x,y) if x["llm_called"] else (y,x)
                    caller,reuser=(a,b) if x["llm_called"] else (b,a)
                    record=dict(pair=label,game=a["game_file"],task=a["task_desc"],step=x["step"],
                                caller=label[0] if x["llm_called"] else label[1],
                                reuser=label[1] if x["llm_called"] else label[0],
                                caller_won=caller["success"],reuser_won=reuser["success"],
                                caller_action=call["action"],cached_action=keep["action"],
                                cached_source=keep["origin"],trigger=call["trigger"],soft=call["soft"],
                                prior_observation=a["records"][x["step"]-2]["observation"] if x["step"]>1 else "",
                                caller_observation=call["observation"],reuser_observation=keep["observation"],
                                rank=int(call["action"].startswith("take ") and keep["action"].startswith("go to ")))
                    if call["action"]==keep["action"] and call["cached_action"]==keep["cached_action"] and not call["hard"]:
                        examples["same_action"].append(record)
                    if call["action"]!=keep["action"] and caller["success"] and not reuser["success"] and not keep["hard"]:
                        examples["missed_call"].append(record)
                if x["action"]!=y["action"] or x["observation"]!=y["observation"]:
                    break
    result={}
    for kind,records in examples.items():
        best=next(iter(sorted(records,key=lambda r:(-r["rank"] if kind=="missed_call" else 0,
                          not bool(r["soft"]),r["pair"],r["game"],r["step"]))),None)
        result[kind]=dict(opportunities=len(records),distinct_games=len({r["game"] for r in records}),case=best)
    return result


def analyze():
    validate_manifests()
    frozen=json.loads((ROOT/"formal_freeze.json").read_text())
    assert all(sha==digest(f) for f,sha in frozen["sha256"].items())
    assert frozen["snapshot_sha256"]==digest(ROOT/"formal_freeze.zip")
    design=json.loads((ROOT/"design.json").read_text())
    out=ROOT/"analysis"
    out.mkdir(exist_ok=True)
    (out/"splits.json").write_text(json.dumps(verify_task_balance(),indent=2),encoding="utf8")
    summaries={}
    pairs={}
    episode_rows=[]
    loaded={}
    for split in ("seen","unseen","ablation"):
        loaded[split]={p:read_games(split,p) for p in design["formal"][split]}
        if split=="ablation":
            ids=json.loads((ROOT/"manifests/ablation.json").read_text())["game_files"]
            for p in design["formal"]["matched_ablation_comparators"]:
                byid={e["game_file"]:e for e in loaded["seen"][p]}
                loaded[split][p]=[byid[i] for i in ids]
        summaries[split]={p:summary(es) for p,es in loaded[split].items()}
        for p,es in loaded[split].items():
            for e in es:
                episode_rows.append(dict(split=split,policy=p,source="matched_seen" if split=="ablation" and p in design["formal"]["matched_ablation_comparators"] else "fresh",
                                         game=e["game_file"],task=e["task_type"],**measures(e)))
        comps=([("rule","react"),("rule","fixed5"),("learn_balanced","rule"),("learn_balanced","fixed5")] if split!="ablation"
               else [("rule","no_list"),("rule","fixed5_repair"),("fixed5_repair","fixed5"),("learn_balanced","rule")])
        pairs[split]={f"{p}-{q}":paired(loaded[split][p],loaded[split][q]) for p,q in comps}
    with (out/"episodes.csv").open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(episode_rows[0]))
        w.writeheader()
        w.writerows(episode_rows)
    (out/"results.json").write_text(json.dumps(dict(summaries=summaries,paired=pairs),indent=2,ensure_ascii=False),encoding="utf8")
    case_pairs=[(("rule","learn_balanced"),loaded["seen"]["rule"],loaded["seen"]["learn_balanced"]),
                (("rule","fixed5_repair"),loaded["ablation"]["rule"],loaded["ablation"]["fixed5_repair"])]
    (out/"matched_examples.json").write_text(json.dumps(matched_examples(case_pairs),indent=2,ensure_ascii=False),encoding="utf8")
    return loaded

if __name__=="__main__":
    analyze()
