"""Unit tests for the v7 scheduler on a scripted toy environment. No ALFWorld, no GPU.

Run: python -m pytest v7/test_v7.py -q
"""
import json

import pytest

from v7.agent import FIXED_EXEC, RANDOM_RATES, V7Agent, learned_risk
from v7.examples import BY_TYPE, examples_for, rules_for
from v7.prompting import TEMPLATE

ROOMS = {
    "countertop 1": ("open", ["mug 1"]),
    "cabinet 1": ("closed", []),
    "cabinet 2": ("closed", []),
    "microwave 1": ("closed", []),
}


class ToyEnv:
    """Find a mug in a closed cabinet and put it on the countertop."""

    def __init__(self, mug_in="cabinet 2", task="put some mug in countertop."):
        self.task_desc = task
        self.task_type = "pick_and_place_simple"
        self.game_file = "toy/" + mug_in
        self.mug_in = mug_in
        self.loc = None
        self.opened = set()
        self.holding = None
        self.placed = False
        self.moves = 0
        self.obs = "You are in the middle of a room. Your task is to: " + task
        self.admissible_commands = self._adm()

    def _items(self, place):
        items = ["mug 1"] if (place == self.mug_in and self.holding is None and not self.placed) else []
        if place == "countertop 1" and self.placed:
            items = ["mug 1"]
        return items

    def _adm(self):
        cmds = ["look", "inventory"] + [f"go to {p}" for p in ROOMS]
        p = self.loc
        if p:
            closed = ROOMS[p][0] == "closed" and p not in self.opened
            if closed:
                cmds.append(f"open {p}")
            else:
                cmds += [f"take {i} from {p}" for i in self._items(p) if self.holding is None]
                if self.holding:
                    cmds.append(f"move {self.holding} to {p}")
        return cmds

    def step(self, action):
        self.moves += 1
        won = False
        if action.startswith("go to "):
            self.loc = action[6:]
            if ROOMS[self.loc][0] == "closed" and self.loc not in self.opened:
                obs = f"You arrive at {self.loc}. The {self.loc} is closed."
            else:
                its = self._items(self.loc)
                obs = f"You arrive at {self.loc}. On the {self.loc}, you see " + (", ".join("a " + i for i in its) or "nothing") + "."
        elif action.startswith("open "):
            self.opened.add(self.loc)
            its = self._items(self.loc)
            obs = f"You open the {self.loc}. The {self.loc} is open. In it, you see " + (", ".join("a " + i for i in its) or "nothing") + "."
        elif action.startswith("take "):
            self.holding = "mug 1"
            obs = f"You pick up the mug 1 from the {self.loc}."
        elif action.startswith("move ") and self.loc == "countertop 1":
            self.holding, self.placed, won = None, True, True
            obs = "You move the mug 1 to the countertop 1."
        else:
            obs = "Nothing happens."
        self.obs = obs
        self.admissible_commands = self._adm()
        done = won or self.moves >= 30
        return obs, done, won

    def action_failed(self, obs):
        return obs.startswith("Nothing")


class ScriptPlanner:
    """Returns a sensible search list, then a take/go/move plan once the mug is visible."""

    def __init__(self):
        self.call_count = 0
        self.prompts = []

    def propose(self, prompt, actions, locations):
        self.call_count += 1
        self.prompts.append(prompt)
        take = [a for a in actions if a.startswith("take mug")]
        move = [a for a in actions if a.startswith("move mug")]
        opens = [a for a in actions if a.startswith("open ")]
        if move:
            out = dict(thought="", action=move[0], plan=[move[0]], search_list=[])
        elif take:
            out = dict(thought="", action=take[0], plan=[take[0], "go to countertop 1", "move mug 1 to countertop 1"], search_list=[])
        elif opens:
            out = dict(thought="", action=opens[0], plan=[opens[0]], search_list=[p for p in locations if p != opens[0][5:]])
        elif locations:
            route = [p for p in ["cabinet 1", "cabinet 2", "countertop 1", "microwave 1"] if p in locations]
            first = next(("go to " + p for p in route if "go to " + p in actions), actions[0])
            out = dict(thought="", action=first, plan=[first], search_list=route)
        else:
            go = [a for a in actions if a.startswith("go to")]
            out = dict(thought="", action=go[0], plan=[go[0]], search_list=[])
        return out, dict(raw_output=json.dumps(out), parse_status="complete", latency=0.01, attempts=1,
                         prompt_tokens=100, completion_tokens=10)


def play(policy, trigger=None, **kw):
    env = ToyEnv(**kw)
    planner = ScriptPlanner()
    ep = V7Agent(env, planner, variant="C").run(policy, trigger)
    return ep, planner


def test_react_calls_every_step():
    ep, planner = play("react")
    assert ep["success"]
    assert all(r["llm_called"] for r in ep["records"])
    assert ep["llm_calls"] == ep["steps"] == planner.call_count


def test_executor_auto_opens_and_follows_search_list():
    ep, _ = play("rule")
    assert ep["success"]
    origins = [r["origin"] for r in ep["records"]]
    assert "auto_open" in origins and "search_list" in origins
    assert ep["llm_calls"] < ep["steps"]


def test_standard_fixed_interval_never_auto_opens():
    ep, _ = play("fixed5")
    assert "auto_open" not in [r["origin"] for r in ep["records"]]


def test_fixed_interval_calls_when_k_steps_elapsed():
    ep, _ = play("fixedx2")
    for r in ep["records"]:
        if not r["hard"] and r["features"]["since_call"] >= FIXED_EXEC["fixedx2"]:
            assert r["llm_called"]
        if not r["hard"] and r["features"]["since_call"] < FIXED_EXEC["fixedx2"]:
            assert not r["llm_called"]


def test_random_trigger_reproducible():
    a, _ = play("random_balanced")
    b, _ = play("random_balanced")
    assert [r["llm_called"] for r in a["records"]] == [r["llm_called"] for r in b["records"]]


def test_hard_trigger_always_calls():
    for policy in ["fixedx8", "random_economy", "rule"]:
        ep, _ = play(policy)
        for r in ep["records"]:
            if r["hard"]:
                assert r["llm_called"], (policy, r)


def test_collect_shadow_calls_not_counted_as_policy_calls():
    ep, planner = play("collect")
    adopted = sum(1 for r in ep["records"] if r["llm_called"])
    shadows = sum(1 for r in ep["records"] if r["shadow"] and not r["shadow"]["adopted"])
    assert ep["llm_calls"] == adopted
    assert ep["shadow_calls"] == shadows
    assert planner.call_count == adopted + shadows


def test_learned_policy_uses_threshold():
    model = dict(names=["just_subgoal"], mean=[0.0], scale=[1.0], coef=[5.0], intercept=-2.0,
                 gates=dict(economy=0.9, balanced=0.5, safe=0.1))
    assert learned_risk(model, {"just_subgoal": 1}) > 0.9
    ep, _ = play("learn_balanced", trigger=model)
    for r in ep["records"]:
        if not r["hard"]:
            assert r["llm_called"] == (r["risk"] >= 0.5)


def test_trigger_reason_written_into_prompt():
    _, planner = play("rule")
    assert "WHY YOU ARE ASKED NOW: The task has just started." in planner.prompts[0]


class StuckPlanner(ScriptPlanner):
    """Always repeats 'look' while it is allowed, like the v6 'use desklamp' loop."""

    def propose(self, prompt, actions, locations):
        if "look" in actions:
            self.call_count += 1
            self.prompts.append(prompt)
            out = dict(thought="", action="look", plan=["look"], search_list=[])
            return out, dict(raw_output="", parse_status="complete", latency=0.0, attempts=1,
                             prompt_tokens=1, completion_tokens=1)
        return super().propose(prompt, actions, locations)


def test_repeat_blocking_breaks_loops():
    env = ToyEnv()
    agent = V7Agent(env, StuckPlanner(), variant="C")
    agent._candidate_actions = lambda state: list(env.admissible_commands)
    ep = agent.run("react")
    looks = [r["action"] for r in ep["records"]][:6]
    assert looks[:3] == ["look"] * 3
    assert ep["records"][3]["blocked"] == ["look"]
    assert ep["records"][3]["action"] != "look"
    assert "removed from the candidates" in ep["records"][3]["note"]


def test_pingpong_blocking():
    from v7.agent import oscillation, stuck_actions
    h = [("go to shelf 1", ""), ("go to desk 1", ""), ("go to bed 1", ""), ("go to desk 1", ""), ("go to bed 1", "")]
    assert oscillation(h) == 4
    assert stuck_actions(h, steps_since_progress=4) == {"go to desk 1"}
    assert stuck_actions(h, steps_since_progress=0) == set()
    assert stuck_actions(h[:3], steps_since_progress=5) == set()


def test_no_hygiene_variant_hides_reasons():
    env = ToyEnv()
    planner = ScriptPlanner()
    V7Agent(env, planner, variant="C", hygiene=False).run("rule")
    assert all("WHY YOU ARE ASKED NOW: Routine progress check." in p for p in planner.prompts)


def test_every_task_type_has_an_example():
    for t in BY_TYPE:
        text = examples_for("C", t)
        assert text.count('{"thought"') == 2
    assert rules_for("B") and not rules_for("A") and not rules_for("C")
    assert "{examples}" in TEMPLATE and "{note}" in TEMPLATE


def test_voc_branch_replays_prefix_exactly():
    from v7.voc import ReplayThenLive
    ep, _ = play("collect")
    t = next(r["step"] for r in ep["records"] if r["step"] > 3 and not r["hard"])
    prefix = ep["records"][:t - 1]
    recorded = [json.loads(r["raw_output"]) for r in prefix if r["llm_called"]]
    for call_now in (True, False):
        env = ToyEnv()
        live = ScriptPlanner()
        agent = V7Agent(env, ReplayThenLive(live, recorded), variant="C")
        agent.branch = dict(step=t, call=call_now, calls=[r["llm_called"] for r in prefix],
                            obs=[r["observation"] for r in prefix])
        b = agent.run("voc_branch")
        assert b["replay_ok"]
        assert [r["action"] for r in b["records"][:t - 1]] == [r["action"] for r in prefix]
        assert b["records"][t - 1]["llm_called"] == call_now


def test_random_rates_match_plan():
    assert RANDOM_RATES == {"random_economy": 0.15, "random_balanced": 0.30, "random_safe": 0.45}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
