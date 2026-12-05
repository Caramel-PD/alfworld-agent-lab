"""Offline checks for the acceptance demo. CPU only, no model, no ALFWorld data.

  python -m v7.verify refit   retrain the trigger from the saved 240 collect games and compare with v7/trigger.json
  python -m v7.verify stats   recompute every table and hypothesis test from the saved traces and compare with
                              v7/analysis/results.json

Both write into a temporary folder, so the committed files are never touched.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def close(a, b, path="", tol=1e-9, diffs=None):
    """Recursively compare two JSON values; collect paths whose numbers or values differ."""
    diffs = [] if diffs is None else diffs
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: only in {'new' if k in a else 'committed'}")
            else:
                close(a[k], b[k], f"{path}/{k}", tol, diffs)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{path}[{i}]", tol, diffs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > tol * max(1.0, abs(b)):
            diffs.append(f"{path}: {b} -> {a}")
    elif a != b:
        diffs.append(f"{path}: {str(b)[:60]} -> {str(a)[:60]}")
    return diffs


def refit():
    committed = json.loads((ROOT / "v7/trigger.json").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "v7/training/metrics.json").read_text(encoding="utf-8"))
    traces = [str(ROOT / t) for t in committed["traces"]]
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
        subprocess.run([sys.executable, "-m", "v7.learn", "--trace", *traces], cwd=tmp, env=env, check=True,
                       stdout=subprocess.DEVNULL)
        new = json.loads((Path(tmp) / "v7/trigger.json").read_text(encoding="utf-8"))
        new_metrics = json.loads((Path(tmp) / "v7/training/metrics.json").read_text(encoding="utf-8"))
    new["traces"] = committed["traces"]
    m = new_metrics["models"]["logistic"]
    print(f"决策点 {new_metrics['n_rows']}，留出检验 AUC {m['auc']:.3f}")
    for tier, rate in (("economy", "15%"), ("balanced", "30%"), ("safe", "45%")):
        h = new_metrics["H3"][tier]
        print(f"  触发率 {rate}: 学习命中率 {m[tier]['precision']:.3f}，随机 {new_metrics['positive_rate']['test']:.3f}，"
              f"阈值 {new['gates'][tier]:.3f}，H3 {'成立' if h['holds'] else '不成立'}")
    diffs = close(new, committed, "trigger", tol=1e-6) + close(new_metrics, metrics, "metrics", tol=1e-6)
    return report(diffs, "重训得到的触发器与正式实验使用的 v7/trigger.json")


def stats():
    import v7.analyze as A
    committed = json.loads((ROOT / "v7/analysis/results.json").read_text(encoding="utf-8"))
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        A.OUT = Path(tmp)
        A.main()
        new = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
    return report(close(new, committed, "results", tol=1e-9), "\n重新计算的统计结果与 v7/analysis/results.json")


def report(diffs, what):
    if diffs:
        print(f"{what} 有 {len(diffs)} 处不同：")
        for d in diffs[:20]:
            print("  ", d)
        print("常见原因是 scikit-learn/numpy 版本不同，正式版本见 v7/requirements-offline.txt。")
        return 1
    print(f"{what} 完全一致。")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("refit", "stats"):
        sys.exit(__doc__)
    sys.exit(refit() if cmd == "refit" else stats())
