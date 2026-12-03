"""Uniform public-observation executor, audited plan replacement and scheduling."""
from __future__ import annotations
from pathlib import Path
from action_parser import parse_model_output, guard_action, canonical_action
from agent_base import EpisodeResult, StepRecord
from strategies.base import AgentState
from memory import ObservationMemory

class Agent:
    def __init__(self,env,llm,strategy,prompts_dir="prompts",verbose=False):
        self.env=env; self.llm=llm; self.strategy=strategy; self.verbose=verbose
        self.template=(Path(prompts_dir)/"unified.txt").read_text(encoding="utf-8")
    def _history_text(self,state,limit=8):
        return "\n".join(f"> {a}\n{o[:350]}" for a,o in state.history[-limit:]) or "(none)"
    def _goal_violation(self,action,state):
        import re
        memory=state.memory
        action=canonical_action(action)
        m=re.match(r'(heat|cool|clean) (.+) with (.+)',action)
        if m and m[1] not in memory.required_processing:
            return 'processing_not_required_by_task'
        m=re.match(r'move (.+) to (.+)',action)
        if m:
            if memory.light_task:return 'light_task_requires_holding_target'
            if memory.goal_type and m[2].rsplit(' ',1)[0]!=memory.goal_type:return 'wrong_destination_type'
            if not memory.required_processing<=memory.processed.get(m[1],set()):return 'required_processing_not_completed'
        m=re.match(r'take (.+) from (.+)',action)
        if m and m[1] in memory.completed_objects():return 'would_undo_completed_subgoal'
        return ''
    def _candidate_actions(self,state):
        import re
        memory=state.memory
        completed=memory.completed_objects()
        known_unfinished={obj:place for obj,place in memory.targets.items() if obj not in completed}
        searching=(memory.holding=='nothing' and not known_unfinished) or (memory.light_task and memory.holding!='nothing' and not memory.lamps)
        unsearched=memory.locations-memory.searched
        inspect_closed=searching and memory.location in memory.closed and ('open '+memory.location) in self.env.admissible_commands
        choices=[]
        for cmd in self.env.admissible_commands:
            if cmd in ('help','inventory') or cmd.startswith('examine '): continue
            m=re.match(r'take (.+) from ',cmd)
            if m and state.memory.target and m[1].rsplit(' ',1)[0]!=state.memory.target: continue
            if m and m[1] in completed: continue
            if cmd.startswith('go to ') and searching:
                if inspect_closed: continue
                if unsearched and cmd[6:] in memory.searched: continue
            if self._goal_violation(cmd,state):continue
            choices.append(cmd)
        if len(choices)>1 and 'look' in choices: choices.remove('look')
        return choices or ['look']
    def _llm_action(self,state,kind):
        choices=self._candidate_actions(state)
        prompt=self.template.format(task_desc=state.task_desc,memory=state.memory.render(),
            history=self._history_text(state),observation=state.last_observation[:1500],
            validation=state.last_repair or "none",admissible_commands="\n".join(choices))
        # Schema-capable real client; ScriptLLM/replay remain useful in tests.
        from llm import LLMClient
        if isinstance(self.llm,LLMClient): raw,lat=self.llm.chat(prompt,allowed_actions=choices)
        else: raw,lat=self.llm.chat(prompt)
        thought,plan,requested=parse_model_output(raw)
        if not plan: plan=[requested] if requested else []
        if plan and requested!=plan[0]: plan.insert(0,requested)
        action,validation=guard_action(requested,self.env.admissible_commands)
        if validation!='rejected_semantic_mismatch' and self._goal_violation(action,state):
            action,validation='look','rejected_goal_contract' 
        # Every refresh REPLACES the old plan, even a one-action/invalid reply.
        state.plan=plan if not validation.startswith("rejected_") else []
        state.plan_idx=1 if state.plan else 0
        state.plan_version+=1
        return thought,action,lat,raw,requested,validation
    def run_episode(self):
        env=self.env; state=AgentState(task_desc=env.task_desc)
        state.last_observation=env.obs; state.memory=ObservationMemory(env.task_desc)
        state.memory.observe("",env.obs,env.admissible_commands)
        result=EpisodeResult(getattr(env,"game_file",""),env.task_type,env.task_desc,False,0,0,0.)
        done=False
        while not done:
            state.allowed_actions=self._candidate_actions(state)
            decision=self.strategy.decide(state,env)
            before=self.llm.call_count; latency_before=self.llm.total_latency; usage={}
            if decision.call_llm:
                try:
                    thought,action,lat,raw,requested,validation=self._llm_action(state,decision.prompt_kind)
                except Exception as exc:
                    result.llm_calls+=self.llm.call_count-before
                    result.llm_latency_total+=self.llm.total_latency-latency_before
                    result.error=f"{type(exc).__name__}: {exc}"
                    break
                result.llm_calls+=self.llm.call_count-before; result.llm_latency_total+=lat
                usage=getattr(self.llm,"last_usage",{})
                self.strategy.on_llm_result(state,thought,action)
                if decision.trigger: result.trigger_counts[decision.trigger]=result.trigger_counts.get(decision.trigger,0)+1
                for event in decision.events: result.event_counts[event]=result.event_counts.get(event,0)+1
            else:
                thought,lat,raw="",0.,""; requested=decision.fallback_action
                action,validation=guard_action(requested,env.admissible_commands)
                if validation!='rejected_semantic_mismatch' and self._goal_violation(action,state):
                    action,validation='look','rejected_goal_contract' 
            state.last_repair=f"Rejected action: {requested}. {validation}: {self._goal_violation(requested,state)}. Respect current location, inventory and required processing; choose an exact current legal action." if validation.startswith("rejected_") else ""
            if validation: result.validation_counts[validation]=result.validation_counts.get(validation,0)+1
            obs,done,won=env.step(action)
            state.memory.observe(action,obs,env.admissible_commands)
            self.strategy.on_step_result(state,action,obs)
            inp=usage.get("prompt_tokens",0); out=usage.get("completion_tokens",0)
            result.prompt_tokens+=inp; result.completion_tokens+=out
            result.records.append(StepRecord(step=env.moves,thought=thought,action=action,observation=obs,
                llm_called=decision.call_llm,trigger=decision.trigger,latency=lat,raw_output=raw,
                requested_action=requested,validation=validation,plan_version=state.plan_version,
                plan_remaining=state.plan[state.plan_idx:],events=decision.events,
                prompt_tokens=inp,completion_tokens=out))
            result.success=won; result.steps=env.moves
            if self.verbose: print(f"[{env.moves:02d} {'LLM' if decision.call_llm else 'plan'} {decision.trigger}] {action}\n{obs}\n",flush=True)
        return result
