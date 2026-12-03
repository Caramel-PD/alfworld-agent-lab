#!/usr/bin/env python3
"""Aggregate summary_*.json files in results/ into a comparison table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", default=None, help="markdown table output path")
    args = p.parse_args()

    rows = []
    for f in sorted(Path(args.results_dir).glob("summary_*.json")):
        rows.append(json.loads(f.read_text()))
    if not rows:
        print("no summary files found")
        return

    header = ["strategy", "backend", "episodes", "success_rate",
              "llm_calls_avg", "steps_avg", "latency_avg_per_episode"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for r in rows:
        lines.append("| " + " | ".join([
            str(r.get("strategy", "")),
            str(r.get("backend", "")),
            str(r.get("episodes", "")),
            f"{r.get('success_rate', 0):.3f}",
            f"{r.get('llm_calls_avg', 0):.1f}",
            f"{r.get('steps_avg', 0):.1f}",
            f"{r.get('latency_avg_per_episode', 0):.1f}",
        ]) + " |")
    table = "\n".join(lines)
    print(table)
    out = args.out or str(Path(args.results_dir) / "comparison.md")
    Path(out).write_text("# Strategy Comparison\n\n" + table + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
