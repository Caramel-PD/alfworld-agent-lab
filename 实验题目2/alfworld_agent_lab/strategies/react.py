"""ReAct-style step-by-step reasoning: call the LLM at every step."""
from __future__ import annotations

from strategies.base import AgentState, ReasoningStrategy, StrategyDecision


class ReactStrategy(ReasoningStrategy):
    name = "react"

    def decide(self, state: AgentState, env) -> StrategyDecision:
        return StrategyDecision(call_llm=True, prompt_kind="step")
