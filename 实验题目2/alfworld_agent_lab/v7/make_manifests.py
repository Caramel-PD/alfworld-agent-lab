"""Write fixed task lists for every v7 stage (plan section 5.1). Run once, then commit the JSON files.

Games are listed by their path inside the container/server data root (/data/alfworld or $ALFWORLD_DATA),
so the same manifests work on any machine with the official data.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.path.expandvars("$ALFWORLD_DATA")) / "json_2.1.1"
PREFIX = "$ALFWORLD_DATA/json_2.1.1"
TYPES = ["pick_and_place_simple", "pick_two_obj_and_place", "look_at_obj_in_light",
         "pick_clean_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep"]
SEED = 20261203


LOADER_SPLIT = {"train": "train", "valid_seen": "eval_in_distribution", "valid_unseen": "eval_out_of_distribution"}


def loadable(split):
    """Games the official loader accepts (it drops a few train games it cannot solve)."""
    import os
    from alfworld.agents.environment import get_environment
    import yaml
    config = yaml.safe_load((ROOT / "revision" / "environment.yaml").read_text())
    loader = get_environment("AlfredTWEnv")(config, train_eval=LOADER_SPLIT[split])
    root = os.path.expandvars("$ALFWORLD_DATA/json_2.1.1")
    return {g.replace(root, PREFIX) for g in loader.game_files}


def games(split):
    ok = loadable(split)
    by = defaultdict(list)
    for g in sorted(DATA.joinpath(split).glob("*/*/game.tw-pddl")):
        t = g.parts[-3].split("-")[0]
        name = f"{PREFIX}/{split}/{g.parts[-3]}/{g.parts[-2]}/game.tw-pddl"
        if t in TYPES and name in ok:
            by[t].append(name)
    return by


def write(name, split, files):
    out = ROOT / "v7" / "manifests" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(name=name, split=split, seed=SEED, game_files=files), indent=1) + "\n", encoding="utf-8")
    print(name, len(files))


def main():
    rng = random.Random(SEED)
    train = games("train")
    prompt, collect = [], []
    for t in TYPES:
        # The official loader skips some unsolvable games; oversample is avoided by checking at load time.
        picked = rng.sample(train[t], 46)
        prompt += picked[:6]
        collect += picked[6:]
    write("prompt", "train", prompt)
    write("train", "train", collect)

    v6_dev = json.loads((ROOT / "revision" / "manifests" / "dev.json").read_text())["game_files"]
    dev = [g.replace("/data/alfworld/json_2.1.1", PREFIX) for g in v6_dev]
    write("dev", "eval_in_distribution", dev)
    by_seen = games("valid_seen")
    seen = [g for t in TYPES for g in by_seen[t] if g not in set(dev)]
    # Interleave task types so that partial progress and GPU assignment stay balanced.
    rng.shuffle(seen)
    write("seen", "eval_in_distribution", seen)
    unseen = [g for t in TYPES for g in games("valid_unseen")[t]]
    rng.shuffle(unseen)
    write("unseen", "eval_out_of_distribution", unseen)
    ablation = []
    for t in TYPES:
        pool = [g for g in seen if f"/{t}-" in g]
        ablation += rng.sample(pool, 10)
    write("ablation", "eval_in_distribution", ablation)


if __name__ == "__main__":
    main()
