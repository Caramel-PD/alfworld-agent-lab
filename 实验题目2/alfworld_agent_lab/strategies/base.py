"""Shared state and scheduling interface. No model calls in trigger rules."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

@dataclass
class StrategyDecision:
    call_llm: bool
    prompt_kind: str = "step"
    trigger: str = ""
    fallback_action: str = ""
    events: list[str] = field(default_factory=list)

@dataclass
class AgentState:
    task_desc: str = ""
    plan: list[str] = field(default_factory=list)
    plan_idx: int = 0
    last_action: str = ""
    last_observation: str = ""
    last_llm_action: str = ""
    steps_since_llm: int = 0
    steps_since_progress: int = 0
    inventory_hint: str = ""
    history: list[tuple[str, str]] = field(default_factory=list)
    memory: Any = None
    allowed_actions: list[str] | None = None
    last_repair: str = ""
    plan_version: int = 0

class ReasoningStrategy:
    name = "base"
    def decide(self, state: AgentState, env) -> StrategyDecision:
        raise NotImplementedError
    def on_llm_result(self, state: AgentState, thought: str, action: str) -> None:
        state.last_llm_action = action
        state.steps_since_llm = 0
    def on_step_result(self, state: AgentState, action: str, observation: str) -> None:
        state.last_action = action
        state.last_observation = observation
        state.steps_since_llm += 1
        state.history.append((action, observation))
