"""Plan then refresh every k executed environment actions."""
from strategies.base import AgentState, ReasoningStrategy, StrategyDecision

class FixedIntervalStrategy(ReasoningStrategy):
    name = "fixed"
    def __init__(self, k: int = 3):
        if k < 1: raise ValueError("k must be positive")
        self.k = k
    def decide(self, state: AgentState, env) -> StrategyDecision:
        if not state.history:
            return StrategyDecision(True, "plan", "initial_plan")
        if state.steps_since_llm >= self.k:
            return StrategyDecision(True, "step", "fixed_interval")
        if state.plan_idx >= len(state.plan):
            return StrategyDecision(True, "step", "plan_exhausted")
        action = state.plan[state.plan_idx]
        state.plan_idx += 1
        return StrategyDecision(False, fallback_action=action)
