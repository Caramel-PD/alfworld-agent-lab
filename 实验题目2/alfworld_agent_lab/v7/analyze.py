"""Workflow step 7: main tables, preregistered hypotheses H1-H6, trigger statistics, cost-success figure.

Usage: python -m v7.analyze            (reads v7/runs/formal, v7/training, v7/analysis/voc.json)
Outputs: v7/analysis/results.json, v7/analysis/episodes.csv, v7/analysis/tradeoff.png, printed tables.
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RUNS = Path("v7/runs/formal")
OUT = Path("v7/analysis")
SEEN = ["react", "fixed3", "fixed5", "fixedx2", "fixedx3", "fixedx5", "fixedx8", "rule",
        "random_economy", "random_balanced", "random_safe", "learn_economy", "learn_balanced", "learn_safe"]
UNSEEN = ["react", "fixed3", "fixedx3", "rule", "random_balanced", "learn_balanced"]
TIERS = ["economy", "balanced", "safe"]
B = 10000


def load(split):
    eps = defaultdict(dict)
    for shard in sorted(RUNS.glob(f"{split}_s*")):
        for trace in shard.glob("*/trace.jsonl"):
            for line in trace.read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                eps[trace.parent.name][e["game_file"]] = e
    return eps


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def summary(eps):
    v = list(eps.values())
    n = len(v)
    m = lambda f: float(np.mean([f(e) for e in v]))
    return dict(n=n, wins=sum(e["success"] for e in v), success=m(lambda e: e["success"]),
                ci=wilson(sum(e["success"] for e in v), n), calls=m(lambda e: e["llm_calls"]),
                steps=m(lambda e: e["steps"]), latency=m(lambda e: e["llm_latency_total"]),
                tokens_in=m(lambda e: e["prompt_tokens"]), tokens_out=m(lambda e: e["completion_tokens"]),
                by_type={t: [sum(e["success"] for e in v if e["task_type"] == t), sum(e["task_type"] == t for e in v)]
                         for t in sorted({e["task_type"] for e in v})})


def paired(a, b, key, games, seed=42):
    """Mean of (a - b) over games with a 95% paired bootstrap interval."""
    x = np.array([float(a[g][key]) - float(b[g][key]) for g in games])
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return dict(delta=float(x.mean()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def reduction(a, b, key, games, seed=42):
    """Relative reduction 1 - mean(a)/mean(b) with a paired bootstrap interval."""
    xa = np.array([float(a[g][key]) for g in games])
    xb = np.array([float(b[g][key]) for g in games])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(games), (B, len(games)))
    boot = 1 - xa[idx].mean(1) / xb[idx].mean(1)
    return dict(reduction=float(1 - xa.mean() / xb.mean()),
                ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def pooled_tiers(eps, games, seed=42):
    """H4: learned minus random success, pooled over the three tiers, paired by game."""
    x = np.array([[float(eps[f"learn_{t}"][g]["success"]) - float(eps[f"random_{t}"][g]["success"]) for t in TIERS]
                  for g in games]).mean(1)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    calls = {t: [float(np.mean([eps[f"learn_{t}"][g]["llm_calls"] for g in games])),
                 float(np.mean([eps[f"random_{t}"][g]["llm_calls"] for g in games]))] for t in TIERS}
    return dict(delta=float(x.mean()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                calls_learn_vs_random=calls)


def trigger_stats(eps):
    out = {}
    for pol, games in eps.items():
        c, soft = Counter(), Counter()
        steps = 0
        for e in games.values():
            for r in e["records"]:
                steps += 1
                if r["llm_called"]:
                    c[r["trigger"].split("+")[0]] += 1
                for s in r["soft"]:
                    soft[s] += 1
        out[pol] = dict(call_reasons=dict(c.most_common()), soft_events=dict(soft.most_common()),
                        calls_per_100_steps=100 * sum(c.values()) / steps)
    return out


def figure(seen_sum, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.6))
    groups = [("fixed k + executor", ["fixedx8", "fixedx5", "fixedx3", "fixedx2"], "tab:gray", "s-"),
              ("standard fixed k", ["fixed5", "fixed3"], "tab:brown", "D--"),
              ("random trigger", [f"random_{t}" for t in TIERS], "tab:blue", "o-"),
              ("learned trigger", [f"learn_{t}" for t in TIERS], "tab:red", "^-")]
    for label, pols, color, style in groups:
        xs = [seen_sum[p]["calls"] for p in pols]
        ys = [100 * seen_sum[p]["success"] for p in pols]
        ax.plot(xs, ys, style, color=color, label=label)
    for p, mk, color, label in [("react", "*", "k", "ReAct (every step)"), ("rule", "P", "tab:green", "hand-written rules")]:
        ax.plot(seen_sum[p]["calls"], 100 * seen_sum[p]["success"], mk, color=color, markersize=13, label=label)
    ax.set_xlabel("LLM calls per episode")
    ax.set_ylabel("success rate (%)")
    ax.set_title("valid_seen, 128 tasks, Qwen2.5-7B-Instruct")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen, unseen, abl = load("seen"), load("unseen"), load("ablation")
    for split, pols, eps in [("seen", SEEN, seen), ("unseen", UNSEEN, unseen)]:
        sets = [set(eps[p]) for p in pols]
        assert all(s == sets[0] for s in sets), f"{split}: policies cover different games"
    g_seen = sorted(next(iter(seen.values())))
    g_unseen = sorted(next(iter(unseen.values())))
    res = dict(seen={p: summary(seen[p]) for p in SEEN}, unseen={p: summary(unseen[p]) for p in UNSEEN},
               ablation={p: summary(abl[p]) for p in abl})
    g_abl = sorted(abl["learn_balanced_nohygiene"])
    res["ablation"]["learn_balanced_same_games"] = summary({g: seen["learn_balanced"][g] for g in g_abl})
    res["ablation_paired"] = {k: paired({g: seen["learn_balanced"][g] for g in g_abl}, abl["learn_balanced_nohygiene"], k, g_abl)
                              for k in ("success", "llm_calls", "steps")}

    def hyp(eps, games, ev="learn_balanced"):
        h = {}
        h["H1"] = dict(success=paired(eps[ev], eps["react"], "success", games),
                       calls=reduction(eps[ev], eps["react"], "llm_calls", games),
                       latency=reduction(eps[ev], eps["react"], "llm_latency_total", games))
        h["H1"]["holds"] = (h["H1"]["success"]["ci"][0] >= -0.05 and h["H1"]["calls"]["reduction"] >= 0.5
                            and h["H1"]["latency"]["reduction"] >= 0.5)
        fixed = [p for p in ("fixed3", "fixed5") if p in eps]
        h["H2"] = {p: paired(eps[ev], eps[p], "success", games) for p in fixed}
        h["H2"]["holds"] = all(h["H2"][p]["ci"][0] > 0 for p in fixed)
        return h

    res["hypotheses_seen"] = hyp(seen, g_seen)
    res["hypotheses_seen"]["H4"] = pooled_tiers(seen, g_seen)
    res["hypotheses_seen"]["H4"]["holds"] = res["hypotheses_seen"]["H4"]["ci"][0] > 0 and res["hypotheses_seen"]["H4"]["delta"] > 0
    lb = res["seen"]["learn_balanced"]["calls"]
    nearest = min(["fixedx2", "fixedx3", "fixedx5", "fixedx8"], key=lambda p: abs(res["seen"][p]["calls"] - lb))
    res["hypotheses_seen"]["H5"] = dict(nearest_fixed=nearest, success=paired(seen["learn_balanced"], seen[nearest], "success", g_seen),
                                        calls=paired(seen["learn_balanced"], seen[nearest], "llm_calls", g_seen))
    res["hypotheses_seen"]["H5"]["holds"] = res["hypotheses_seen"]["H5"]["success"]["ci"][0] > 0
    res["hypotheses_seen"]["rule_as_event"] = hyp(seen, g_seen, ev="rule")
    res["hypotheses_unseen"] = hyp(unseen, g_unseen)
    res["hypotheses_unseen"]["rule_as_event"] = hyp(unseen, g_unseen, ev="rule")
    res["H3"] = json.loads(Path("v7/training/metrics.json").read_text())["H3"]
    voc = Path("v7/analysis/voc.json")
    res["H6"] = json.loads(voc.read_text()) if voc.exists() else None
    res["triggers_seen"] = trigger_stats(seen)
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")

    with (OUT / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "policy", "game", "task_type", "success", "calls", "steps", "latency", "tokens_in", "tokens_out"])
        for split, eps in [("seen", seen), ("unseen", unseen), ("ablation", abl)]:
            for p, games in eps.items():
                for g, e in sorted(games.items()):
                    w.writerow([split, p, g.split("json_2.1.1/")[-1], e["task_type"], int(e["success"]), e["llm_calls"],
                                e["steps"], round(e["llm_latency_total"], 2), e["prompt_tokens"], e["completion_tokens"]])
    figure(res["seen"], OUT / "tradeoff.png")

    for split in ("seen", "unseen"):
        print(f"\n== {split}")
        print(f"{'policy':18s} {'wins':>8s} {'calls':>6s} {'steps':>6s} {'lat(s)':>7s} {'tok_in':>7s}")
        for p, s in res[split].items():
            print(f"{p:18s} {s['wins']:3d}/{s['n']:<4d} {s['calls']:6.2f} {s['steps']:6.2f} {s['latency']:7.1f} {s['tokens_in']:7.0f}")
    print("\nablation", {k: (v['wins'], v['n'], round(v['calls'], 2)) for k, v in res["ablation"].items()})
    h = res["hypotheses_seen"]
    print("\nH1 seen", json.dumps(h["H1"]))
    print("H2 seen", json.dumps(h["H2"]))
    print("H4 seen", json.dumps(h["H4"]))
    print("H5 seen", json.dumps(h["H5"]))
    print("rule H1", json.dumps(h["rule_as_event"]["H1"]["holds"]), "rule H2", json.dumps(h["rule_as_event"]["H2"]["holds"]))
    print("H1 unseen", json.dumps(res["hypotheses_unseen"]["H1"]))
    print("H2 unseen", json.dumps(res["hypotheses_unseen"]["H2"]))
    print("H3", {t: v["holds"] for t, v in res["H3"].items()}, "H6", res["H6"] and res["H6"]["H6_holds"])


if __name__ == "__main__":
    main()
