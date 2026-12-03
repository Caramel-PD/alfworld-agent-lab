"""Fit and evaluate the trigger exclusively on grouped official train games."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from action_parser import canonical_action
from revision.policy import score_tree


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")


def parts(episodes):
    groups = defaultdict(list)
    for e in episodes:
        groups[e["task_type"]].append(e["game_file"])
    if len(groups)!=6 or any(len(g)!=17 for g in groups.values()):
        raise ValueError("Expected 17 official training games per task type")
    roles = {}
    rng = random.Random(20261130)
    for name in sorted(groups):
        ids = sorted(groups[name])
        rng.shuffle(ids)
        for ix, game in enumerate(ids):
            roles[game] = "fit" if ix<11 else "cal" if ix<14 else "test"
    return roles


def continuation_prob(step):
    return .30 if step["soft"] else 1.


def hindsight(ep,i):
    records=ep["records"]
    weight=1.
    for j in range(i,min(i+2,len(records))):
        s=records[j]
        if s["llm_called"]:
            return None, "replanned", weight
        weight/=continuation_prob(s)
        if s["validation"].startswith("rejected"):
            return 1,"rejected",weight
        if s["env_failed"]:
            return 1,"simulator_failure",weight
        if s["cycle_after"]:
            return 1,"two_cycle",weight
        if j+1<len(records) and "inadmissible" in records[j+1]["hard"]:
            return 1,"next_inadmissible",weight
        if j==len(records)-1:
            if ep["success"]:
                return 0,"win",weight
            if j==i:
                return None,"timeout",weight
    return 0,"two_steps_observed",weight


def dataset(eps,roles):
    rows=[]
    for ep in eps:
        for i,s in enumerate(ep["records"]):
            if s["hard"]:
                continue
            y,reason,w=hindsight(ep,i)
            shadow=s["shadow"]
            rows.append(dict(game=ep["game_file"],step=i+1,role=roles[ep["game_file"]],
                             features=s["features"],soft=s["soft"],label=y,label_reason=reason,
                             weight=w,called=s["llm_called"],shadow=shadow is not None,
                             disagrees=(canonical_action(shadow["action"])!=canonical_action(s["cached_action"])) if shadow else None))
    return rows


def weighted_mean(values,weights):
    return float(np.average(values,weights=weights))


def extract(tree, names, ix=0):
    t=tree.tree_
    if t.children_left[ix]==t.children_right[ix]:
        classes=tree.classes_.tolist()
        dist=t.value[ix,0]
        return dict(risk=float(dist[classes.index(1)]/dist.sum()) if 1 in classes else 0.,
                    rows=int(t.n_node_samples[ix]),weight=float(t.weighted_n_node_samples[ix]))
    return dict(feature=str(names[t.feature[ix]]),threshold=float(t.threshold[ix]),
                left=extract(tree,names,t.children_left[ix]),right=extract(tree,names,t.children_right[ix]))


def gate(scores, fraction):
    for value in sorted(set(scores),reverse=True):
        above=sum(s>value for s in scores)
        tied=scores.count(value)
        if above+tied>=len(scores)*fraction:
            return dict(threshold=value,tie_fraction=(len(scores)*fraction-above)/tied,target=fraction)
    raise ValueError("Empty calibration split")


def metrics(y, p, w):
    if len(y)==0:
        return {}
    out=dict(brier=float(brier_score_loss(y,p,sample_weight=w)),average_risk=weighted_mean(p,w),
             fraction_positive=weighted_mean(y,w))
    if len(set(y))==2:
        out.update(ap=float(average_precision_score(y,p,sample_weight=w)),
                   roc_auc=float(roc_auc_score(y,p,sample_weight=w)))
    return out


def rule_counts(rows):
    res={}
    for name in ["any","discovery","no_progress","contract","effect_mismatch","stale_route"]:
        hits=[r for r in rows if (bool(r["soft"]) if name=="any" else name in r["soft"])]
        sample=[r for r in rows if r["label"] is not None]
        pred=np.array([bool(r["soft"]) if name=="any" else name in r["soft"] for r in sample],dtype=bool)
        y=np.array([r["label"] for r in sample],dtype=bool)
        w=np.array([r["weight"] for r in sample])
        tp=float(w[pred & y].sum())
        denom_pos=float(w[y].sum())
        denom_hit=float(w[pred].sum())
        denom_quiet=float(w[~pred].sum())
        res[name]=dict(eligible_fires=len(hits),observed_fires=int(pred.sum()),
                       observed_bad_fires=int((pred & y).sum()),positive_precision=tp/denom_hit if denom_hit else None,
                       missed_fraction=float(w[~pred & y].sum())/denom_pos if denom_pos else None,
                       bad_among_quiet=float(w[~pred & y].sum())/denom_quiet if denom_quiet else None)
    return res


def rule_intervals(rows):
    """Resample whole held-out games, retaining their internal dependence."""
    ids=sorted({r["game"] for r in rows})
    rng=np.random.default_rng(20261130)
    base=rule_counts(rows)
    by_game={g:[r for r in rows if r["game"]==g] for g in ids}
    draws=defaultdict(list)
    for _ in range(500):
        sample=[r for g in rng.choice(ids,len(ids),replace=True) for r in by_game[g]]
        for name,stats in rule_counts(sample).items():
            for k in ("positive_precision","missed_fraction","bad_among_quiet"):
                if stats[k] is not None:
                    draws[name,k].append(stats[k])
    for (name,k), values in draws.items():
        base[name][k+"_ci95"]=[float(x) for x in np.quantile(values,[.025,.975])] if len(values)>=400 else None
    return base


def fit(trace):
    done=json.loads((trace.parent/"COMPLETE.json").read_text())
    sha=hashlib.sha256(trace.read_bytes()).hexdigest()
    assert done["trace_sha256"]==sha and done["games"]==102
    eps=[json.loads(x) for x in trace.read_text(encoding="utf8").splitlines()]
    assert [e["game_file"] for e in eps]==json.loads(Path("revision/manifests/train.json").read_text())["game_files"]
    roles=parts(eps)
    rows=dataset(eps,roles)
    out=Path("revision/training")
    out.mkdir(exist_ok=True)
    write(out/"partitions.json",roles)
    (out/"examples.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    by={role:[r for r in rows if r["role"]==role] for role in ("fit","cal","test")}
    observed={role:[r for r in rr if r["label"] is not None] for role,rr in by.items()}
    train=observed["fit"]
    vec=DictVectorizer(sparse=False)
    X=vec.fit_transform([r["features"] for r in train])
    y=[r["label"] for r in train]
    w=np.array([r["weight"] for r in train])
    tree=DecisionTreeClassifier(max_depth=4,min_samples_leaf=10,random_state=42).fit(X,y,sample_weight=w)
    model=dict(tree=extract(tree,vec.get_feature_names_out()),training_trace_sha256=sha,sklearn=sklearn.__version__)
    check=[score_tree(model,r["features"]) for r in train]
    pos=tree.classes_.tolist().index(1) if 1 in tree.classes_ else None
    assert np.allclose(check,tree.predict_proba(X)[:,pos] if pos is not None else np.zeros(len(train)))
    cal=[score_tree(model,r["features"]) for r in by["cal"]]
    model["gates"]={k:gate(cal,f) for k,f in [("economy",.2),("balanced",.4),("safe",.6)]}
    write("revision/trigger.json",model)
    (out/"decision_tree.txt").write_text(export_text(tree,feature_names=list(vec.get_feature_names_out())),encoding="utf8")
    if len(set(y))>1:
        scaler=StandardScaler().fit(X,sample_weight=w)
        logistic=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(scaler.transform(X),y,sample_weight=w)
        write(out/"logistic.json",dict(features=list(vec.get_feature_names_out()),mean=scaler.mean_.tolist(),
              scale=scaler.scale_.tolist(),coefficient=logistic.coef_[0].tolist(),intercept=float(logistic.intercept_[0])))
    stats={}
    for role in by:
        rr=observed[role]
        labels=[r["label"] for r in rr]
        weights=[r["weight"] for r in rr]
        predictions={"tree":[score_tree(model,r["features"]) for r in rr],
                     "rule":[float(bool(r["soft"])) for r in rr],"always":[1.]*len(rr),"never":[0.]*len(rr),
                     "prevalence":[weighted_mean(y,w)]*len(rr)}
        if len(set(y))>1 and rr:
            features=vec.transform([r["features"] for r in rr])
            predictions["logistic"]=logistic.predict_proba(scaler.transform(features))[:,1].tolist()
        both=[r for r in rr if r["shadow"]]
        stats[role]=dict(games=sum(v==role for v in roles.values()),eligible=len(by[role]),
            observed=len(rr),positives=sum(labels),label_reasons=dict(Counter(r["label_reason"] for r in by[role])),
            weighted={k:metrics(labels,p,weights) for k,p in predictions.items()},
            unweighted={k:metrics(labels,p,[1]*len(rr)) for k,p in predictions.items()},
            shadow_count=sum(r["shadow"] for r in by[role]),shadow_observed=len(both),
            shadow_cross=dict(Counter(f'label{r["label"]}_disagree{int(r["disagrees"])}' for r in both)),
            rules=rule_intervals(by[role]) if role=="test" else rule_counts(by[role]))
    write(out/"metrics.json",dict(parts=stats,training_calls=sum(e["llm_calls"] for e in eps),
          shadow_calls=sum(e["shadow_calls"] for e in eps),gates=model["gates"],sklearn=sklearn.__version__,
          source_sha=sha,exploration_eligible=sum(bool(r["soft"]) for r in rows),
          exploration_continued=sum(bool(r["soft"]) and not r["called"] for r in rows)))
    print({k:(v["observed"],v["positives"]) for k,v in stats.items()},model["gates"])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("trace",type=Path)
    fit(parser.parse_args().trace)
