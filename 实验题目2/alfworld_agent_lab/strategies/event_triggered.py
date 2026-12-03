"""Low-cost naive / plan-aware event schedules; no LLM inside any rule."""
from strategies.base import AgentState, ReasoningStrategy, StrategyDecision

PROGRESS_VERBS = ("take", "put", "move", "heat", "cool", "clean", "open", "use")

def failed(obs):
    s=obs.lower()
    return "nothing happens" in s or "you can't" in s or "you cannot" in s

class EventTriggeredStrategy(ReasoningStrategy):
    name = "event"
    def __init__(self, no_progress_limit=6, naive=False, disable=()):
        if no_progress_limit < 1: raise ValueError("no_progress_limit must be positive")
        self.no_progress_limit=no_progress_limit
        self.naive=naive
        self.disable=set(disable)
    def _t1_action_failed(self,state,env):
        return bool(state.last_action) and (env.action_failed(state.last_observation) or bool(state.last_repair))
    def _t2_unexpected_target(self,state,env):
        memory=state.memory
        if memory is None or not memory.new_targets: return False
        # A plan that already takes the newly observed target remains valid.
        next_action=state.plan[state.plan_idx] if state.plan_idx<len(state.plan) else ""
        expected=any(next_action.startswith("take "+obj+" from ") for obj in memory.new_targets)
        return self.naive or not expected
    def _t3_subgoal_done(self,state,env):
        success=state.last_action.startswith(PROGRESS_VERBS) and not env.action_failed(state.last_observation)
        if not success: return False
        # Enhanced schedule trusts successful effects while a legal plan remains.
        return self.naive
    def _t4_no_progress(self,state,env):
        if state.steps_since_progress>=self.no_progress_limit: return True
        if self.naive: return False
        tail=state.history[-4:]
        return len(tail)==4 and tail[:2]==tail[2:]
    def _t5_not_admissible(self,state,env):
        return state.plan_idx<len(state.plan) and not env.action_admissible(state.plan[state.plan_idx])
    def _t6_plan_contract(self,state,env):
        return (not self.naive and state.allowed_actions is not None and state.plan_idx<len(state.plan)
                and env.action_admissible(state.plan[state.plan_idx])
                and state.plan[state.plan_idx] not in state.allowed_actions)
    def decide(self,state,env):
        if not state.history and not state.plan:
            return StrategyDecision(True,"plan","initial_plan",events=["initial_plan"])
        rules=[("T1_action_failed",self._t1_action_failed),("T4_no_progress",self._t4_no_progress),
               ("T5_not_admissible",self._t5_not_admissible),("T2_target_discovered",self._t2_unexpected_target),
               ("T3_subgoal_done",self._t3_subgoal_done),("T6_plan_contract",self._t6_plan_contract)]
        events=[name for name,rule in rules if name not in self.disable and rule(state,env)]
        if state.plan_idx>=len(state.plan): events.append("plan_exhausted")
        if events: return StrategyDecision(True,"step",events[0],events=events)
        action=state.plan[state.plan_idx]; state.plan_idx+=1
        return StrategyDecision(False,fallback_action=action)
    def on_step_result(self,state,action,observation):
        super().on_step_result(state,action,observation)
        progress=action.startswith(PROGRESS_VERBS) and not failed(observation)
        if not self.naive and state.memory is not None:
            progress=progress or state.memory.novel_view
        state.steps_since_progress=0 if progress else state.steps_since_progress+1
