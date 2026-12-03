"""Fix episode identities before running the revised model; called in the lab container."""
import collections
import json
import random
from pathlib import Path

from agent_base import AlfworldEnv

ROOT = Path("revision/manifests")
SEED = 20261130


def write(name, split, games, **extra):
    obj = dict(name=name, split=split, game_files=games, seed=SEED, **extra)
    path = ROOT / (name + ".json")
    encoded = json.dumps(obj, indent=2) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError(f"Existing manifest differs: {path}")
    path.write_text(encoded, encoding="utf-8")


def sample(pool, per_type):
    groups = collections.defaultdict(list)
    for game in sorted(pool):
        groups[AlfworldEnv._infer_task_type(game)].append(game)
    if len(groups) != 6 or min(map(len, groups.values())) < per_type:
        raise ValueError({key: len(group) for key, group in groups.items()})
    rng = random.Random(SEED)
    chosen = [game for key in sorted(groups) for game in rng.sample(groups[key], per_type)]
    rng.shuffle(chosen)
    return chosen


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    old = {p.stem: json.loads(p.read_text()) for p in Path("configs/manifests").glob("*.json")}
    for name, source in [("dev","dev"),("seen","seen_test"),("ablation","seen_ablation"),("demo","demo")]:
        v = old[source]
        write(name, v["split"], v["game_files"], origin=f"Original {source} paired replication")
    for name, split, n in [("unseen","eval_out_of_distribution",5), ("train","train",17)]:
        env = AlfworldEnv(split=split)
        pool = sorted(set(env.game_files) - {g for m in old.values() for g in m["game_files"]})
        chosen = sample(pool, n)
        write(name, split, chosen, eligible=len(pool), per_type=n)
        if name == "train":
            env.game_files = chosen[:1]
            assert env.reset_next()
            obs, _, _ = env.step(env.admissible_commands[0])
            print("Real train reset/step:", env.task_desc, obs[:160], flush=True)
        env.close()


if __name__ == "__main__":
    main()

