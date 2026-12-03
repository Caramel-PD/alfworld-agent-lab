"""ALFWorld environment wrapper for the event-triggered reasoning lab.

Uses alfworld's official text interface (TextWorld), without 3D rendering.
Each game provides: task description, admissible commands, step/reset, and a
success flag. The wrapper records the trajectory for later analysis.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepRecord:
    step: int
    thought: str
    action: str
    observation: str
    llm_called: bool
    trigger: str = ""          # for event-triggered strategy: which rule fired
    latency: float = 0.0
    raw_output: str = ""
    requested_action: str = ""
    validation: str = ""
    plan_version: int = 0
    plan_remaining: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class EpisodeResult:
    game_file: str
    task_type: str
    task_desc: str
    success: bool
    steps: int
    llm_calls: int
    llm_latency_total: float
    records: list[StepRecord] = field(default_factory=list)
    trigger_counts: dict[str, int] = field(default_factory=dict)
    event_counts: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    validation_counts: dict[str, int] = field(default_factory=dict)
    error: str = ""


class AlfworldEnv:
    """Loads ALFWorld text games and replays them one action at a time."""

    def __init__(self, config_path: str = "configs/base_config.yaml",
                 split: str = "eval_in_distribution", max_games: int | None = None,
                 seed: int = 42, game_files: list[str] | None = None):
        os.environ.setdefault("ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld"))
        import yaml
        from alfworld.agents.environment import get_environment

        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        self.config = config
        self.split = split
        self.max_steps = config.get("env", {}).get("max_steps", 50)

        self._loader = get_environment("AlfredTWEnv")(config, train_eval=split)
        # Sample official, solvable games; do not bypass task-type filtering.
        available = sorted(self._loader.game_files)
        selected = game_files
        game_files = available
        if selected is not None:
            missing = set(selected)-set(available)
            if missing: raise ValueError(f"Manifest contains unavailable/filtered games: {sorted(missing)[:3]}")
            if len(selected)!=len(set(selected)): raise ValueError("Duplicate games in manifest")
            game_files = list(selected)
        if not game_files:
            raise FileNotFoundError("No ALFWorld games found. Run the data download first.")
        rng = random.Random(seed)
        if max_games is not None and selected is None:
            if max_games < 1:
                raise ValueError("max_games must be positive")
            game_files = rng.sample(game_files, min(max_games, len(game_files)))
        self.game_files = game_files
        self.seed = seed
        self._game_idx = -1
        self._env = None

        self.env = None            # textworld env for the current game
        self.obs = ""
        self.task_desc = ""
        self.admissible_commands: list[str] = []
        self.won = False
        self.moves = 0

    # ------------------------------------------------------------------
    # game control
    # ------------------------------------------------------------------
    @property
    def num_games(self) -> int:
        return len(self.game_files)

    def reset_next(self) -> bool:
        """Advance to the next game. Returns False when exhausted."""
        self._game_idx += 1
        if self._game_idx >= len(self.game_files):
            self.close()
            return False
        game_file = self.game_files[self._game_idx]
        self.env = self._load_game(game_file)
        return True

    def _load_game(self, game_file: str):
        """Start one specific game file through the batch env."""
        self.close()
        # The current batch reset API does not accept game_files. Register
        # one sampled game at a time to guarantee identical episode order.
        self._loader.game_files = [game_file]
        self._env = self._loader.init_env(batch_size=1)
        self._env.seed(self.seed)
        obs, infos = self._env.reset()
        self.obs = obs[0] if isinstance(obs, (list, tuple)) else obs
        self._after_reset(infos)
        self.game_file = game_file
        self.task_type = self._infer_task_type(game_file)
        return self._env

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None

    def _after_reset(self, infos: dict[str, Any]):
        def first(x):
            return x[0] if isinstance(x, (list, tuple)) else x
        self.task_desc = first(infos.get("task_desc", "")) or self._extract_task(self.obs)
        self.admissible_commands = list(first(infos.get("admissible_commands", [])))
        self.won = False
        self.moves = 0
        self.game_file = first(infos.get("extra.gamefile", infos.get("game_file", "")))
        self.task_type = self._infer_task_type(self.game_file or self.task_desc)

    @staticmethod
    def _extract_task(obs: str) -> str:
        marker = "Your task is to:"
        if marker in obs:
            return obs.split(marker, 1)[1].strip().split("\n")[0].strip()
        return obs.strip().split("\n")[-1].strip()

    @staticmethod
    def _infer_task_type(game_file: str) -> str:
        name = game_file
        for t in ("pick_two_obj_and_place", "pick_and_place_simple",
                  "look_at_obj_in_light", "pick_clean_then_place_in_recep",
                  "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep"):
            if t in name:
                return t
        return "unknown"

    # ------------------------------------------------------------------
    # stepping
    # ------------------------------------------------------------------
    def step(self, action: str) -> tuple[str, bool, bool]:
        """Execute one action. Returns (observation, done, won)."""
        obs, scores, dones, infos = self._env.step([action])
        self.obs = obs[0] if isinstance(obs, (list, tuple)) else obs
        self.moves += 1
        self.won = bool((infos.get("won", [False])[0]))
        done = bool(dones[0] if isinstance(dones, (list, tuple)) else dones)
        if self.moves >= self.max_steps:
            done = True
        self.admissible_commands = list(infos.get("admissible_commands", [[]])[0])
        return self.obs, done, self.won

    # ------------------------------------------------------------------
    # helpers for trigger rules
    # ------------------------------------------------------------------
    def action_failed(self, observation: str) -> bool:
        neg = observation.strip().lower()
        return (neg.startswith("nothing happens")
                or "you can't" in neg
                or neg.startswith("nothing") is False and "nothing happens" in neg)

    def action_admissible(self, action: str) -> bool:
        return action in self.admissible_commands
