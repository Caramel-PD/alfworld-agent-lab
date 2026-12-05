"""Live demo: one task, several policies, same model and prompt. Not part of the formal results.

Usage (inside the course container, Ollama Q4 model):
  python -m v7.demo                                  # default task, react vs fixed3 vs learn_economy
  python -m v7.demo --policies react learn_safe --game Fork-None-Drawer-8

Prints every step, then a table next to the formal bf16 numbers for the same task.
Traces go to output/v7_demo/ (ignored by git). The local model is a 4-bit quantized copy,
so step-by-step behaviour can differ from the formal runs on the A40.
"""
import argparse
import csv
import json
import os
import time
import unicodedata
from pathlib import Path

from agent_base import AlfworldEnv
from v7.agent import POLICIES, V7Agent
from v7.prompting import Planner

DEFAULT_GAME = "pick_clean_then_place_in_recep-Fork-None-Drawer-8"
NAMES = {"react": "ReAct 每步问", "fixed3": "固定 k=3", "fixed5": "固定 k=5", "fixedx3": "固定 k=3+执行器",
         "rule": "手写规则触发", "random_balanced": "随机触发 30%", "learn_economy": "学习触发 省钱档",
         "learn_balanced": "学习触发 均衡档", "learn_safe": "学习触发 稳妥档"}


def pad(text, width):
    """Left-align text to a display width; CJK characters take two terminal columns."""
    shown = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(0, width - shown)


def find_game(key):
    games = [os.path.expandvars(g) for g in json.loads(Path("v7/manifests/seen.json").read_text())["game_files"]]
    hits = [g for g in games if key in g]
    if len(hits) != 1:
        raise SystemExit(f"'{key}' matches {len(hits)} seen tasks; give a more specific part of the name")
    return hits[0]


def formal_reference(game):
    tail = game.split("json_2.1.1/")[-1]
    ref = {}
    with open("v7/analysis/episodes.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["split"] == "seen" and r["game"] == tail:
                ref[r["policy"]] = r
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default=DEFAULT_GAME, help="any unique part of a valid_seen task name")
    ap.add_argument("--policies", nargs="+", default=["react", "fixed3", "learn_economy"],
                    choices=[p for p in POLICIES if p != "collect"])
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    game = find_game(a.game)
    trigger = json.loads(Path("v7/trigger.json").read_text())
    out = Path("output/v7_demo") / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    planner = Planner(os.environ.get("LLM_BASE_URL"))
    print(f"模型 {planner.model} @ {planner.client.base_url}\n任务 {game.split('json_2.1.1/')[-1]}")
    results = {}
    for policy in a.policies:
        env = AlfworldEnv("revision/environment.yaml", split="eval_in_distribution", game_files=[game])
        try:
            env.reset_next()
            if policy == a.policies[0]:
                print(f"目标 {env.task_desc}")
            print(f"\n===== {NAMES.get(policy, policy)} ({policy}) =====")
            ep = V7Agent(env, planner, variant="B").run(policy, trigger, verbose=not a.quiet)
        finally:
            env.close()
        results[policy] = ep
        (out / f"{policy}.json").write_text(json.dumps(ep, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"--> {'成功' if ep['success'] else '失败'}  步数 {ep['steps']}  调用 {ep['llm_calls']}  "
              f"推理 {ep['llm_latency_total']:.1f}s")

    ref = formal_reference(game)
    print("\n" + pad("", 18) + pad("本次演示（本机 4-bit 模型）", 30) + "正式实验（A40 bf16，同一任务）")
    print(pad("策略", 18) + "结果  步数  调用  推理秒    结果  步数  调用")
    for p, ep in results.items():
        r = ref.get(p)
        formal = (f"{'成功' if r['success'] == '1' else '失败'}  {r['steps']:>4s}  {r['calls']:>4s}" if r else "—")
        print(pad(NAMES.get(p, p), 18) + f"{'成功' if ep['success'] else '失败'}  {ep['steps']:4d}  {ep['llm_calls']:4d}  "
              f"{ep['llm_latency_total']:6.1f}    {formal}")
    print(f"\n逐步记录已保存到 {out}。单个任务只用来讲解过程，结论以 128+134 局正式结果为准。")


if __name__ == "__main__":
    main()
