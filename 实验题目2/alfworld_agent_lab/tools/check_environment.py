"""Check real ALFWorld reset/step and (optionally) real model inference."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_base import AlfworldEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true")
    args = parser.parse_args()
    report = {"python": sys.version.split()[0], "packages": {}}
    for package in ("alfworld", "textworld", "openai", "PyYAML", "pytest"):
        report["packages"][package] = importlib.metadata.version(package)
    env = AlfworldEnv(max_games=2, seed=42)
    tasks = []
    try:
        while env.reset_next():
            assert env.admissible_commands
            obs, done, won = env.step("look")
            assert obs and env.moves == 1
            tasks.append({"file": env.game_file, "task": env.task_desc,
                          "task_type": env.task_type,
                          "commands": len(env.admissible_commands)})
    finally:
        env.close()
    assert len(tasks) == 2 and tasks[0]["file"] != tasks[1]["file"]
    report["environment"] = "passed: two distinct real games reset and stepped"
    report["tasks"] = tasks
    if args.model:
        import os
        from llm import LLMClient
        llm = LLMClient(base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
        reply, latency = llm.chat("Reply with exactly: ready")
        assert reply
        report["model"] = {"name": llm.model, "reply": reply, "seconds": latency}
    target = Path("results/setup")
    target.mkdir(parents=True, exist_ok=True)
    (target / "environment_check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
