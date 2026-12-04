"""Workflow step 4: build intent-change labels from the collect trace, fit the trigger, test H3, set gates.

Plan reference: 改进方案2.0.md sections 3.2, 4.3, 5.2, 5.4 (H3).
Usage: python -m v7.learn --trace v7/runs/collect/train/collect/trace.jsonl
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text

from action_parser import canonical_action

SEED = 20261205
RATES = {"economy": 0.15, "balanced": 0.30, "safe": 0.45}
OUT = Path("v7/training")


def intent_label(cached, origin, fresh, route_before, searched):
    """Plan section 3.2: 1 when a fresh call would change the intent of the cached next step."""
    fresh = canonical_action(fresh)
    if fresh == cached:
        return 0
    if fresh.split(" ")[0] != cached.split(" ")[0]:
        return 1
    if origin == "search_list" and fresh.startswith("go to "):
        remaining = [p for p in route_before if p not in searched]
        return int(fresh[6:] not in remaining)
    return 1


def rows_from(traces):
    rows = []
    lines = [l for t in traces for l in Path(t).read_text(encoding="utf-8").splitlines()]
    for line in lines:
        ep = json.loads(line)
        searched = set()
        for r in ep["records"]:
            if r["shadow"] is not None and not r["hard"]:
                y = intent_label(r["cached_action"], r["cached_origin"], r["shadow"]["action"],
                                 r["route_before"], searched)
                rows.append(dict(game=ep["game_file"], task=ep["task_type"], step=r["step"],
                                 features=r["features"], label=y, soft=r["soft"], phase=r["phase"]))
            if r["action"].startswith("go to "):
                searched.add(r["action"][6:])
    return rows


def split_games(rows):
    by = defaultdict(set)
    for r in rows:
        by[r["task"]].add(r["game"])
    role, rng = {}, random.Random(SEED)
    for t in sorted(by):
        games = sorted(by[t])
        rng.shuffle(games)
        n = len(games)
        for i, g in enumerate(games):
            role[g] = "fit" if i < round(0.6 * n) else "cal" if i < round(0.8 * n) else "test"
    return role


def topk_precision(score, y, rate, rng=None):
    k = max(1, int(round(rate * len(y))))
    idx = rng.permutation(len(y))[:k] if rng is not None else np.argsort(-score, kind="stable")[:k]
    return y[idx].mean(), y[idx].sum() / max(1, y.sum())


def bootstrap_gain(score, y, groups, rate, n=2000, seed=42):
    """Grouped bootstrap of (learned precision - prevalence) at a fixed trigger rate."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    gains = []
    for _ in range(n):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq))])
        p, _ = topk_precision(score[pick], y[pick], rate)
        gains.append(p - y[pick].mean())
    return float(np.mean(gains)), [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", nargs="+", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows_from(a.trace)
    role = split_games(rows)
    for r in rows:
        r["role"] = role[r["game"]]
    vec = DictVectorizer(sparse=False)
    X = vec.fit_transform([r["features"] for r in rows])
    y = np.array([r["label"] for r in rows])
    roles = np.array([r["role"] for r in rows])
    groups = np.array([r["game"] for r in rows])
    phase = np.array([r["phase"] for r in rows])
    fit, cal, test = roles == "fit", roles == "cal", roles == "test"

    mean = X[fit].mean(0)
    scale = X[fit].std(0)
    scale[scale == 0] = 1.0
    Z = (X - mean) / scale
    logit = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0).fit(Z[fit], y[fit])
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced",
                                  random_state=0).fit(X[fit], y[fit])
    s_logit = logit.predict_proba(Z)[:, 1]
    s_tree = tree.predict_proba(X)[:, 1]

    # Gates: thresholds that give the target trigger rate on the calibration games (plan 4.3).
    gates = {name: float(np.quantile(s_logit[cal], 1 - rate)) for name, rate in RATES.items()}

    rng = np.random.default_rng(0)
    report = dict(sklearn=sklearn.__version__, seed=SEED, n_rows=len(y),
                  games={k: int(len(set(groups[roles == k]))) for k in ("fit", "cal", "test")},
                  rows={k: int((roles == k).sum()) for k in ("fit", "cal", "test")},
                  positive_rate={k: float(y[roles == k].mean()) for k in ("fit", "cal", "test")},
                  positive_by_phase={p: float(y[test & (phase == p)].mean()) for p in ("search", "delivery")
                                     if (test & (phase == p)).any()},
                  gates=gates, H3={}, models={})
    phase_only = (phase == "delivery").astype(float) + rng.random(len(y)) * 1e-6
    for name, s in [("logistic", s_logit), ("tree", s_tree), ("delivery_only", phase_only)]:
        m = dict(ap=float(average_precision_score(y[test], s[test])), auc=float(roc_auc_score(y[test], s[test])))
        for rname, rate in RATES.items():
            p, rec = topk_precision(s[test], y[test], rate)
            m[rname] = dict(precision=float(p), recall=float(rec))
        report["models"][name] = m
    for rname, rate in RATES.items():
        gain, ci = bootstrap_gain(s_logit[test], y[test], groups[test], rate)
        realized = float((s_logit[test] >= gates[rname]).mean())
        report["H3"][rname] = dict(rate=rate, gain_over_random=gain, ci95=ci, holds=ci[0] > 0,
                                   realized_rate_on_test=realized)
    report["H3_holds"] = all(v["holds"] for v in report["H3"].values())

    names = list(vec.feature_names_)
    trigger = dict(kind="logistic", names=names, mean=mean.tolist(), scale=scale.tolist(),
                   coef=logit.coef_[0].tolist(), intercept=float(logit.intercept_[0]), gates=gates,
                   sklearn=sklearn.__version__, traces=list(a.trace))
    Path("v7/trigger.json").write_text(json.dumps(trigger, indent=1) + "\n", encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (OUT / "partitions.json").write_text(json.dumps(role, indent=1) + "\n", encoding="utf-8")
    (OUT / "tree.txt").write_text(export_text(tree, feature_names=names), encoding="utf-8")
    coefs = sorted(zip(names, logit.coef_[0]), key=lambda t: -abs(t[1]))
    (OUT / "logistic_coefs.txt").write_text("\n".join(f"{c:+.3f}  {n}" for n, c in coefs) + "\n", encoding="utf-8")
    with (OUT / "examples.jsonl").open("w", encoding="utf-8") as f:
        for r, sl in zip(rows, s_logit):
            f.write(json.dumps({**r, "score": float(sl)}) + "\n")
    print(json.dumps({k: report[k] for k in ("rows", "positive_rate", "gates", "H3", "H3_holds")}, indent=1))
    print(json.dumps(report["models"], indent=1))


if __name__ == "__main__":
    main()
