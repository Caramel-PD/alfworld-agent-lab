"""Execute a policy on a real episode and log information before and after every action."""
from collections import Counter
import hashlib
import time

from action_parser import guard_action
from agent_loop import Agent
from memory import ObservationMemory
from strategies.base import AgentState
from revision.model import TEMPLATE
from revision.policy import Buffer, assess, cycle, decide, effect, search_phase, uniform


class RevisedAgent(Agent):
    def __init__(self, env, planner):
        self.env = env
        self.llm = planner

    def run(self, policy, trigger_model=None, verbose=False):
        env = self.env
        state = AgentState(task_desc=env.task_desc, last_observation=env.obs, memory=ObservationMemory(env.task_desc))
        state.memory.observe("", env.obs, env.admissible_commands)
        buffer = Buffer()
        records = []
        progress = discovered = False
        effect_ok = True
        repair = policy not in {"react","fixed3","fixed5"}
        route_enabled = repair and policy != "no_list"
        game_key = hashlib.sha256(env.task_desc.encode()+env.obs.encode()).hexdigest()
        start = time.perf_counter()
        while True:
            step = env.moves + 1
            state.allowed_actions = self._candidate_actions(state)
            legal = set(env.admissible_commands)
            searching = search_phase(state.memory)
            candidate, origin = buffer.next(state, legal, repair, route_enabled)
            hard, soft, features = assess(state, buffer, candidate, origin, legal, effect_ok, discovered, progress)
            # Public initial observation and step fix random tie draws without using hidden task IDs.
            key = f"{game_key}:{step}"
            call, reason, risk = decide(policy, hard, soft, features, key, trigger_model)
            shadow = policy == "collect" and not call and uniform("shadow:"+key)<.10
            info = dict(raw_output="", attempts=0, latency=0., prompt_tokens=0, completion_tokens=0)
            shadow_info = None
            route_before = list(buffer.route)
            plan_before = list(buffer.plan)
            if call or shadow:
                locations = sorted(cmd[6:] for cmd in legal if cmd.startswith("go to ") and cmd[6:] not in state.memory.searched) if searching else []
                prompt = TEMPLATE.format(task_desc=env.task_desc, phase="search" if searching else "delivery",
                    memory=state.memory.render(), history=self._history_text(state), observation=state.last_observation[:1500],
                    validation=state.last_repair or "none", locations=", ".join(locations) or "(none)",
                    admissible_commands="\n".join(state.allowed_actions))
                output, usage = self.llm.propose(prompt, state.allowed_actions, locations)
                if shadow:
                    shadow_info = {**usage, "action":output["action"]}
                else:
                    info = usage
                    buffer.refresh(output, searching, locations)
                    state.steps_since_llm = 0
                    state.plan_version += 1
            if call:
                requested, executed_origin = output["action"], "model"
            else:
                requested, executed_origin = candidate, origin
                buffer.consume(candidate, origin)
            action, validation = guard_action(requested, env.admissible_commands)
            violation = self._goal_violation(action, state)
            if violation:
                action, validation = "look", "rejected_goal_contract"
            state.last_repair = f"{requested}: {validation} {violation}" if validation.startswith("rejected") else ""
            prev_processing = {k:frozenset(v) for k,v in state.memory.processed.items()}
            prev_held, prev_done = state.memory.holding, state.memory.completed_objects()
            prev_lamps = set(state.memory.lamps)
            prev_visits = set(state.memory.visits)
            obs, done, won = env.step(action)
            state.memory.observe(action, obs, env.admissible_commands)
            expected, effect_ok = effect(action, obs)
            discovered = bool(state.memory.new_targets or (state.memory.light_task and set(state.memory.lamps)-prev_lamps))
            progress = bool(state.memory.novel_view or discovered or state.memory.holding != prev_held or
                            state.memory.processed != prev_processing or state.memory.completed_objects()!=prev_done
                            or set(state.memory.visits)-prev_visits)
            state.history.append((action,obs))
            state.last_action, state.last_observation = action, obs
            state.steps_since_llm += 1
            state.steps_since_progress = 0 if progress else state.steps_since_progress+1
            record = dict(step=step,phase="search" if searching else "delivery",features=features,
                hard=hard,soft=soft,risk=risk,cached_action=candidate,cached_origin=origin,action=action,
                requested_action=requested,validation=validation,observation=obs,expected=expected,effect_ok=effect_ok,
                cycle_after=cycle(state.history),env_failed=env.action_failed(obs),llm_called=call,trigger=reason,
                origin=executed_origin,plan_before=plan_before,route_before=route_before,
                plan_remaining=list(buffer.plan),search_remaining=list(buffer.route),plan_version=state.plan_version,
                events=hard+soft,shadow=shadow_info,**info)
            records.append(record)
            if verbose:
                print(f"[{step:02d} {executed_origin:12s} {reason}] {action}\n{obs}",flush=True)
            if done:
                break
        return dict(game_file=env.game_file,task_type=env.task_type,task_desc=env.task_desc,success=bool(won),
                    steps=len(records),llm_calls=sum(r["attempts"] for r in records),
                    llm_latency_total=sum(r["latency"] for r in records),
                    prompt_tokens=sum(r["prompt_tokens"] for r in records),completion_tokens=sum(r["completion_tokens"] for r in records),
                    shadow_calls=sum(r["shadow"]["attempts"] for r in records if r["shadow"]),
                    trigger_counts=dict(Counter(r["trigger"] for r in records if r["llm_called"])),
                    event_counts=dict(Counter(e for r in records for e in r["events"])),error="",
                    wall_seconds=time.perf_counter()-start,records=records)

