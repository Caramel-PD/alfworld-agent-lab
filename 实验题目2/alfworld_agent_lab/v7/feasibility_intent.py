"""Offline feasibility check (CPU only, no LLM): can public features predict that a
fresh LLM call would change the intent of the cached plan?

Data: formal v6 ReAct traces, which call the model every step and store the cached
plan/search list that a reuse policy would have followed. This uses test-split traces,
so it is only a learnability check. The real trigger must be trained on the train split.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from action_parser import canonical_action  # noqa: E402

TRACES = ["revision/runs/formal_v6/seen/react/trace.jsonl",
          "revision/runs/formal_v6/unseen/react/trace.jsonl"]
VERBS = ("take", "move", "heat", "cool", "clean", "use")


def target_object(task):
    m = re.search(r"(?:put|examine|find|look at)\s+(?:a|an|the|two|some)?\s*(?:hot|cool|clean|cold|heated)?\s*(\w+)", task)
    return (m.group(1).rstrip("s") if m else "")


def place_type(place):
    return place.split(" ")[0]


def cached_choice(rec, searched, here, closed_here):
    plan = rec["plan_before"]
    if plan:
        return canonical_action(plan[0]), "plan"
    if rec["phase"] == "search" and closed_here:
        return "open " + here, "local_open"
    for p in rec["route_before"]:
        if p != here and p not in searched:
            return "go to " + p, "search_list"
    return "", "empty"


def episode_rows(ep):
    rows = []
    obj = target_object(ep["task_desc"])
    searched, history = set(), []
    here, closed_here = "", False
    empty_streak = same_type_streak = since_progress = 0
    last_type = ""
    for i, r in enumerate(ep["records"]):
        cached, origin = cached_choice(r, searched, here, closed_here)
        fresh = canonical_action(r["action"])
        if cached:
            remaining = [p for p in r["route_before"] if p not in searched and p != here]
            if fresh == cached:
                label = 0
            elif fresh.split(" ")[0] != cached.split(" ")[0]:
                label = 1  # action type changed: intent change
            elif fresh.startswith("go to ") and origin == "search_list":
                label = int(fresh[6:] not in remaining)  # left the list = new intent
            else:
                label = 1  # different object/receptacle in delivery
            last = history[-1] if history else ""
            f = {
                "phase=" + r["phase"]: 1,
                "origin=" + origin: 1,
                "cached_verb=" + cached.split(" ")[0]: 1,
                "last_verb=" + (last.split(" ")[0] if last else "none"): 1,
                "just_subgoal": int(last.startswith(VERBS)),
                "plan_left": len(r["plan_before"]),
                "route_left": len(remaining),
                "empty_streak": empty_streak,
                "same_type_streak": same_type_streak,
                "since_progress": since_progress,
                "target_visible": int(bool(obj) and obj in (r_prev_obs := (ep["records"][i-1]["observation"].lower() if i else ""))),
                "repeat_last": int(len(history) >= 2 and history[-1] == history[-2]),
                "cycle2": int(len(history) >= 4 and history[-4:-2] == history[-2:]),
                "step": i,
                "rejected_prev": int(i > 0 and "Nothing happens" in ep["records"][i-1]["observation"]),
            }
            rows.append((f, label, ep["game_file"], r["phase"]))
        # update public state after executing the real action
        obs = r["observation"].lower()
        history.append(fresh)
        if fresh.startswith("go to "):
            here = fresh[6:]
            searched.add(here)
            closed_here = "is closed" in obs
            t = place_type(here)
            same_type_streak = same_type_streak + 1 if t == last_type else 1
            last_type = t
        else:
            closed_here = False
        found = bool(obj) and obj in obs
        if fresh.startswith(("go to", "open")):
            empty_streak = 0 if found else empty_streak + 1
        progress = fresh.startswith(VERBS) and "nothing happens" not in obs
        since_progress = 0 if progress else since_progress + 1
    return rows


def precision_at(scores, y, rate, rng=None):
    k = max(1, int(round(rate * len(y))))
    if rng is not None:
        idx = rng.permutation(len(y))[:k]
    else:
        idx = np.argsort(-scores, kind="stable")[:k]
    return y[idx].mean(), y[idx].sum() / max(1, y.sum())


def main():
    rows = []
    for t in TRACES:
        for line in (ROOT / t).read_text(encoding="utf8").splitlines():
            rows.extend(episode_rows(json.loads(line)))
    X_dicts = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])
    groups = np.array([r[2] for r in rows])
    phases = np.array([r[3] for r in rows])
    print(f"decision points {len(y)}, games {len(set(groups))}, positive rate {y.mean():.3f}")
    for ph in ("search", "delivery"):
        m = phases == ph
        print(f"  {ph}: n={m.sum()}, positive rate {y[m].mean():.3f}")

    vec = DictVectorizer(sparse=False)
    X = vec.fit_transform(X_dicts)
    models = {
        "tree_d4": lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=0),
        "logistic": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    }
    oof = {name: np.zeros(len(y)) for name in models}
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        for name, make in models.items():
            m = make().fit(X[tr], y[tr])
            oof[name][te] = m.predict_proba(X[te])[:, 1]

    rng = np.random.default_rng(0)
    print(f"\nrandom baseline: AP = prevalence = {y.mean():.3f}, AUC = 0.5")
    for name, s in oof.items():
        print(f"{name}: AP {average_precision_score(y, s):.3f}, AUC {roc_auc_score(y, s):.3f}")
        for rate in (0.2, 0.3, 0.4):
            p, r = precision_at(s, y, rate)
            rp = np.mean([precision_at(None, y, rate, rng)[0] for _ in range(200)])
            print(f"  trigger rate {rate:.0%}: precision {p:.3f} (random {rp:.3f}), recall {r:.3f} (random {rate:.3f})")
        for ph in ("search", "delivery"):
            m = phases == ph
            print(f"  {ph}: AUC {roc_auc_score(y[m], s[m]):.3f}")

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced", random_state=0).fit(X, y)
    from sklearn.tree import export_text
    print("\ndepth-3 tree on all data (for reading only):")
    print(export_text(tree, feature_names=list(vec.feature_names_)))
    print("label by origin:", Counter((r[0].get("origin=plan", 0), r[1]) for r in rows))


if __name__ == "__main__":
    main()
