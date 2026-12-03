"""Paired uncertainty for two fitted classifiers on the held-out official training rooms."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss

from revision.policy import score_tree
from revision.run import atomic


def vector_value(name, features):
    key, marker, value=name.partition("=")
    return float(features[key]==value) if marker else float(features[key])


def compare():
    root=Path("revision/training")
    rows=[r for r in (json.loads(x) for x in (root/"examples.jsonl").read_text(encoding="utf8").splitlines())
          if r["role"]=="test" and r["label"] is not None]
    model=json.loads(Path("revision/trigger.json").read_text())
    lr=json.loads((root/"logistic.json").read_text())
    matrix=np.array([[vector_value(k,r["features"]) for k in lr["features"]] for r in rows])
    logit=((matrix-np.array(lr["mean"]))/np.array(lr["scale"]))@lr["coefficient"]+lr["intercept"]
    probabilities={"tree":np.array([score_tree(model,r["features"]) for r in rows]),
                   "logistic":1/(1+np.exp(-logit))}
    y=np.array([r["label"] for r in rows])
    w=np.array([r["weight"] for r in rows])
    functions={"ap":average_precision_score,"brier":brier_score_loss}
    expected=json.loads((root/"metrics.json").read_text())["parts"]["test"]["weighted"]
    for name,probs in probabilities.items():
        for metric,fn in functions.items():
            assert np.isclose(fn(y,probs,sample_weight=w), expected[name][metric])
    roles=json.loads((root/"partitions.json").read_text())
    games=sorted(g for g,role in roles.items() if role=="test")
    labels=np.array([games.index(r["game"]) for r in rows])
    gen=np.random.default_rng(20261130)
    draws={k:[] for k in functions}
    for multiplicity in gen.multinomial(len(games),np.ones(len(games))/len(games),size=2000):
        weights=w*multiplicity[labels]
        keep=weights>0
        for metric,fn in functions.items():
            if metric=="ap" and len(set(y[keep]))<2:
                continue
            scores={k:float(fn(y[keep],v[keep],sample_weight=weights[keep])) for k,v in probabilities.items()}
            draws[metric].append(scores["tree"]-scores["logistic"])
    report={k:dict(tree_minus_logistic=expected["tree"][k]-expected["logistic"][k],
              ci95=np.quantile(values,[.025,.975]).tolist(),valid_draws=len(values)) for k,values in draws.items()}
    atomic(root/"classifier_intervals.json",dict(games=len(games),states=len(rows),positives=int(sum(y)),
           unit="whole held-out train episode",seed=20261130,draws=2000,paired=report))
    print(report)

if __name__=="__main__":
    compare()
