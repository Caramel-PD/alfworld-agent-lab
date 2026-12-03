# -*- coding: utf-8 -*-
"""Unit tests for the three reasoning strategies (env stubbed, no ALFWorld)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from strategies import build_strategy
from strategies.base import AgentState


class FakeEnv:
    """Minimal env surface the strategies touch."""
    def __init__(self, admissible=("look",)):
        self._admissible = list(admissible)

    def action_failed(self, observation: str) -> bool:
        return observation.strip().lower().startswith("nothing happens")

    def action_admissible(self, action: str) -> bool:
        return action in self._admissible


# ----------------------------------------------------------------------
# ReAct
# ----------------------------------------------------------------------
def test_react_always_calls_llm():
    s = build_strategy("react")
    state = AgentState(task_desc="t")
    env = FakeEnv()
    for _ in range(5):
        d = s.decide(state, env)
        assert d.call_llm and d.prompt_kind == "step"


# ----------------------------------------------------------------------
# fixed interval
# ----------------------------------------------------------------------
def test_fixed_interval_initial_plan_then_follow():
    s = build_strategy("fixed", k=2)
    state = AgentState(task_desc="t")
    env = FakeEnv(admissible=["a1", "a2", "a3"])

    d = s.decide(state, env)               # initial planning call
    assert d.call_llm and d.prompt_kind == "plan"
    state.plan = ["a1", "a2", "a3"]
    state.plan_idx = 1                      # first action consumed by the planner
    state.history.append(("a1", "ok"))

    d = s.decide(state, env)               # inside interval: follow plan
    assert not d.call_llm and d.fallback_action == "a2"

    state.steps_since_llm = 2              # interval reached
    d = s.decide(state, env)
    assert d.call_llm and d.prompt_kind == "step"


def test_fixed_interval_replan_when_plan_exhausted():
    s = build_strategy("fixed", k=5)
    state = AgentState(task_desc="t")
    state.history.append(("a1", "ok"))
    state.plan = ["a1"]
    state.plan_idx = 1
    d = s.decide(state, FakeEnv())
    assert d.call_llm


# ----------------------------------------------------------------------
# event triggered
# ----------------------------------------------------------------------
def test_event_initial_plan():
    s = build_strategy("event")
    d = s.decide(AgentState(task_desc="t"), FakeEnv())
    assert d.call_llm and d.prompt_kind == "plan" and d.trigger == "initial_plan"


def test_event_t1_action_failed():
    s = build_strategy("event")
    state = AgentState(task_desc="t")
    state.history.append(("take mug 1 from countertop 1", "ok"))
    state.plan = ["go to microwave 1"]
    state.last_action = "heat mug 1 with microwave 1"
    state.last_observation = "Nothing happens."
    d = s.decide(state, FakeEnv())
    assert d.call_llm and d.trigger == "T1_action_failed"


def test_event_t5_not_admissible():
    s = build_strategy("event")
    state = AgentState(task_desc="t")
    state.history.append(("go to countertop 1", "ok"))
    state.plan = ["take mug 9 from countertop 1"]
    state.plan_idx = 0
    d = s.decide(state, FakeEnv(admissible=["look"]))
    assert d.call_llm and d.trigger == "T5_not_admissible"


def test_event_t4_no_progress():
    s = build_strategy("event", no_progress_limit=3)
    state = AgentState(task_desc="t")
    state.history.append(("look", "you see nothing"))
    state.plan = ["look"]
    state.steps_since_progress = 3
    d = s.decide(state, FakeEnv())
    assert d.call_llm and d.trigger == "T4_no_progress"


def test_event_follows_plan_when_quiet():
    s = build_strategy("event")
    state = AgentState(task_desc="t")
    state.history.append(("go to countertop 1", "ok"))
    state.plan = ["take mug 1 from countertop 1"]
    state.plan_idx = 0
    env = FakeEnv(admissible=["take mug 1 from countertop 1"])
    d = s.decide(state, env)
    assert not d.call_llm and d.fallback_action == "take mug 1 from countertop 1"


def test_event_progress_counter_resets_on_success():
    s = build_strategy("event")
    state = AgentState(task_desc="t")
    s.on_step_result(state, "look", "you see a mug")
    assert state.steps_since_progress == 1
    s.on_step_result(state, "take mug 1 from countertop 1", "You pick up the mug 1.")
    assert state.steps_since_progress == 0
    s.on_step_result(state, "put mug 1 in/on cabinet 1", "Nothing happens.")
    assert state.steps_since_progress == 1
