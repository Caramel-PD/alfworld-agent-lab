"""v7 agent: one executor, policies that differ only in when they call the model.

Plan reference: 改进方案2.0.md, sections 4.1 to 4.3.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

from action_parser import canonical_action, guard_action
from agent_loop import Agent
from memory import ObservationMemory
from strategies.base import AgentState
from strategies.event_triggered import failed
from v7.examples import examples_for, rules_for
from v7.prompting import TEMPLATE

SUBGOAL_VERBS = ("take ", "move ", "heat ", "cool ", "clean ", "use ")
COMMAND_VERBS = {"go", "open", "close", "take", "move", "heat", "cool", "clean", "use", "slice", "look"}
NO_PROGRESS_LIMIT = 6
COLLECT_ADOPT = 0.30
RANDOM_RATES = {"random_economy": 0.15, "random_balanced": 0.30, "random_safe": 0.45}
FIXED = {"fixed3": 3, "fixed5": 5}                              # standard fixed interval, no auto-open
FIXED_EXEC = {"fixedx2": 2, "fixedx3": 3, "fixedx5": 5, "fixedx8": 8}  # fixed interval with full executor
LEARNED = ("learn_economy", "learn_balanced", "learn_safe")
POLICIES = ("react", *FIXED, *FIXED_EXEC, "rule", *RANDOM_RATES, *LEARNED, "collect", "learn_balanced_nohygiene")
INTERNAL = ("voc_branch",)


def search_phase(memory):
    unfinished = set(memory.targets) - memory.completed_objects()
    return ((memory.holding == "nothing" and not unfinished)
            or (memory.light_task and memory.holding != "nothing" and not memory.lamps))


def uniform(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


def verb(action):
    return action.split(" ", 1)[0] if action else "none"


def expected_effect(action, observation):
    prefixes = {"go": "you arrive at " + action[6:], "open": "you open", "take": "you pick up",
                "move": "you move", "heat": "you heat", "cool": "you cool", "clean": "you clean",
                "use": "you turn on"}
    expected = prefixes.get(verb(action))
    return not failed(observation) and (expected is None or expected in observation.lower())


@dataclass
class Buffer:
    """The cached plan and search list left by the most recent adopted call."""
    plan: list = field(default_factory=list)
    route: list = field(default_factory=list)
    searching_at_request: bool = False

    def refresh(self, output, searching, locations):
        head = output["action"]
        plan = [canonical_action(a) for a in output["plan"]]
        plan = plan[1:] if plan and plan[0] == head else plan
        # Keep only steps written in the game's command grammar; free text like "look inside drawer 2"
        # can never become admissible and would only cost an extra hard-trigger call later.
        self.plan = [a for a in plan if a.split(" ", 1)[0] in COMMAND_VERBS]
        self.route = list(dict.fromkeys(x for x in output["search_list"] if x in locations))
        self.searching_at_request = searching

    def next(self, memory, admissible, auto_open):
        here = memory.location
        if (auto_open and "open " + here in admissible and here in memory.closed
                and ((self.searching_at_request and search_phase(memory))
                     or (self.plan and self.plan[0].startswith("move ") and self.plan[0].endswith(" to " + here)))):
            return "open " + here, "auto_open"
        if self.plan:
            return self.plan[0], "plan"
        if self.searching_at_request:
            for place in self.route:
                if place != here and place not in memory.searched and "go to " + place in admissible:
                    return "go to " + place, "search_list"
        return "", "empty"

    def consume(self, choice, origin):
        if origin == "plan":
            self.plan.pop(0)
        elif origin == "auto_open" and self.plan and self.plan[0] == choice:
            self.plan.pop(0)
        elif origin == "search_list":
            self.route.remove(choice[6:])

    def route_left(self, memory):
        return sum(p not in memory.searched and p != memory.location for p in self.route)


@dataclass
class Tracker:
    """Public process signals used as learned-trigger features."""
    empty_streak: int = 0
    same_type_streak: int = 0
    last_type: str = ""
    just_subgoal: bool = False
    rejected_prev: bool = False
    effect_ok: bool = True
    discovered: bool = False
    progress: bool = False

    def update(self, action, obs, memory, progress, discovered, rejected):
        ok = not failed(obs) and not rejected
        if action.startswith("go to "):
            kind = action[6:].rsplit(" ", 1)[0]
            self.same_type_streak = self.same_type_streak + 1 if kind == self.last_type else 1
            self.last_type = kind
        if action.startswith(("go to ", "open ")):
            self.empty_streak = 0 if memory.new_targets else self.empty_streak + 1
        self.just_subgoal = ok and action.startswith(SUBGOAL_VERBS) and progress
        self.rejected_prev = not ok
        self.effect_ok = expected_effect(action, obs) and not rejected
        self.discovered = discovered
        self.progress = progress


def repeat_run(history):
    """Length of the trailing run of identical executed actions."""
    if not history:
        return 0
    last, n = history[-1][0], 0
    for action, _ in reversed(history):
        if action != last:
            break
        n += 1
    return n


def oscillation(history):
    """Number of trailing steps that alternate between the same two actions (A,B,A,B,...)."""
    acts = [a for a, _ in history]
    if len(acts) < 4 or acts[-1] == acts[-2]:
        return 0
    a, b, n = acts[-2], acts[-1], 0
    for i, x in enumerate(reversed(acts)):
        if x != (b if i % 2 == 0 else a):
            break
        n += 1
    return n


def stuck_actions(history, steps_since_progress):
    """Repeat blocking (plan 4.1): actions that keep being executed without any task progress.

    Either the same action 3+ times in a row, or a two-action ping-pong over 4+ steps.
    Returns the set of actions to remove from the candidates, or an empty set.
    """
    run = repeat_run(history)
    if run >= 3 and steps_since_progress >= run - 1:
        return {history[-1][0]}
    osc = oscillation(history)
    if osc >= 4 and steps_since_progress >= osc - 1:
        # Remove the place we would go back to; going on to anything else breaks the loop.
        return {history[-2][0]}
    return set()


def features(state, buffer, candidate, origin, searching, tracker, soft, step):
    last = state.history[-1][0] if state.history else ""
    hist = [a for a, _ in state.history]
    f = {
        "phase=" + ("search" if searching else "delivery"): 1,
        "origin=" + origin: 1,
        "cand_verb=" + verb(candidate): 1,
        "last_verb=" + verb(last): 1,
        "just_subgoal": int(tracker.just_subgoal),
        "plan_left": len(buffer.plan),
        "route_left": buffer.route_left(state.memory),
        "since_call": state.steps_since_llm,
        "empty_streak": tracker.empty_streak,
        "same_type_streak": tracker.same_type_streak,
        "since_progress": state.steps_since_progress,
        "repeat_run": repeat_run(state.history),
        "cycle2": int(len(hist) >= 4 and hist[-4:-2] == hist[-2:]),
        "rejected_prev": int(tracker.rejected_prev),
        "step": step,
    }
    for name in ("discovery", "subgoal_done", "effect_mismatch", "no_progress", "contract"):
        f["soft_" + name] = int(name in soft)
    return f


def learned_risk(model, feats):
    z = model["intercept"]
    for name, mean, scale, coef in zip(model["names"], model["mean"], model["scale"], model["coef"]):
        z += coef * (float(feats.get(name, 0)) - mean) / scale
    return 1 / (1 + math.exp(-z))


NOTES = {
    "initial": "The task has just started.",
    "each_step": "Continue.",
    "plan_exhausted": "Your previous plan and search list are used up.",
    "invalid_next": "The next planned action '{cand}' cannot be executed now.",
    "previous_rejection": "The last action was rejected or failed. {detail}",
    "scheduled": "Routine progress check.",
    "replay": "Routine progress check.",
    "discovery": "A target object or lamp has just become visible.",
    "subgoal_done": "A subgoal was just completed.",
    "effect_mismatch": "The last action did not have its expected effect.",
    "no_progress": "No task progress in the last {stalled} steps.",
    "contract": "The next planned action '{cand}' does not fit the current task state.",
}


class V7Agent(Agent):
    def __init__(self, env, planner, variant="B", hygiene=True):
        self.env = env
        self.llm = planner
        self.variant = variant
        self.hygiene = hygiene

    # ------------------------------------------------------------------ prompt
    def _prompt(self, state, searching, locations, note, candidates):
        return TEMPLATE.format(
            rules=rules_for(self.variant), examples=examples_for(self.variant, self.env.task_type),
            task_desc=self.env.task_desc, phase="search" if searching else "delivery",
            memory=state.memory.render(), history=self._history_text(state),
            observation=state.last_observation[:1500], note=note,
            locations=", ".join(locations) or "(none)", admissible_commands="\n".join(candidates))

    def _note(self, reasons, candidate, state):
        parts = [NOTES[r].format(cand=candidate, detail=state.last_repair, stalled=state.steps_since_progress)
                 for r in reasons]
        return " ".join(parts)

    def _call(self, state, searching, reasons, candidate, blocked):
        legal = set(self.env.admissible_commands)
        locations = sorted(c[6:] for c in legal if c.startswith("go to ") and c[6:] not in state.memory.searched) if searching else []
        candidates = [c for c in state.allowed_actions if c not in blocked] or state.allowed_actions
        note = self._note(reasons, candidate, state) if self.hygiene else NOTES["scheduled"]
        if blocked and self.hygiene:
            run, osc = repeat_run(state.history), oscillation(state.history)
            if run >= 3:
                note += f" Your last {run} actions were all '{state.history[-1][0]}' and made no progress, so it is removed from the candidates."
            else:
                a, b = state.history[-2][0], state.history[-1][0]
                note += (f" Your last {osc} actions alternated between '{a}' and '{b}' with no progress,"
                         f" so '{a}' is removed from the candidates. Try a place you have not checked.")
        prompt = self._prompt(state, searching, locations, note, candidates)
        output, usage = self.llm.propose(prompt, candidates, locations)
        return output, usage, locations, note

    # ------------------------------------------------------------------ episode
    def run(self, policy, trigger_model=None, verbose=False):
        if policy not in POLICIES + INTERNAL:
            raise ValueError(policy)
        replay_ok = True
        env = self.env
        base_policy = "learn_balanced" if policy == "learn_balanced_nohygiene" else policy
        state = AgentState(task_desc=env.task_desc, last_observation=env.obs, memory=ObservationMemory(env.task_desc))
        state.memory.observe("", env.obs, env.admissible_commands)
        buffer, tracker = Buffer(), Tracker()
        auto_open = policy not in FIXED
        key0 = env.game_file
        records = []
        start = time.perf_counter()
        while True:
            step = env.moves + 1
            memory = state.memory
            state.allowed_actions = self._candidate_actions(state)
            legal = set(env.admissible_commands)
            searching = search_phase(memory)
            candidate, origin = buffer.next(memory, legal, auto_open)
            executable = bool(candidate) and candidate in legal and not self._goal_violation(candidate, state)

            hard = []
            if not state.history:
                hard.append("initial")
            elif tracker.rejected_prev:
                hard.append("previous_rejection")
            if not candidate:
                hard.append("plan_exhausted")
            elif not executable:
                hard.append("invalid_next")
            soft = []
            if tracker.discovered and not candidate.startswith(("take ", "use ")):
                soft.append("discovery")
            if tracker.just_subgoal:
                soft.append("subgoal_done")
            if state.history and not tracker.effect_ok:
                soft.append("effect_mismatch")
            if state.steps_since_progress >= NO_PROGRESS_LIMIT:
                soft.append("no_progress")
            if executable and candidate not in state.allowed_actions:
                soft.append("contract")
            feats = features(state, buffer, candidate, origin, searching, tracker, soft, step)
            key = f"{key0}:{step}"

            # ---- scheduling decision: the only place where policies differ
            risk, shadow, reasons = None, None, []
            if base_policy == "voc_branch":
                # Counterfactual replay (v7/voc.py): reproduce the recorded prefix, branch at step t,
                # then continue with fixed k=3 plus executor in both branches.
                b = self.branch
                if step < b["step"]:
                    call, reasons = b["calls"][step - 1], ["replay"]
                elif step == b["step"]:
                    call, reasons = (b["call"] or bool(hard)), (hard or ["scheduled"])
                elif hard:
                    call, reasons = True, hard
                else:
                    call, reasons = state.steps_since_llm >= 3, ["scheduled"]
            elif base_policy == "react":
                call, reasons = True, (["initial"] if not state.history else ["each_step"])
                if "previous_rejection" in hard:
                    reasons.append("previous_rejection")
            elif hard:
                call, reasons = True, hard
            elif base_policy in FIXED or base_policy in FIXED_EXEC:
                k = FIXED.get(base_policy) or FIXED_EXEC[base_policy]
                call, reasons = state.steps_since_llm >= k, ["scheduled"]
            elif base_policy == "rule":
                call, reasons = bool(soft), soft
            elif base_policy in RANDOM_RATES:
                call, reasons = uniform("random:" + key) < RANDOM_RATES[base_policy], ["scheduled"]
            elif base_policy in LEARNED:
                risk = learned_risk(trigger_model, feats)
                call, reasons = risk >= trigger_model["gates"][base_policy.removeprefix("learn_")], ["scheduled"]
            elif base_policy == "collect":
                adopt = uniform("collect:" + key) < COLLECT_ADOPT
                call, reasons = adopt, ["scheduled"]
                shadow = dict(adopted=adopt)
            else:
                raise AssertionError(base_policy)

            # Repeat blocking: a repeated or ping-pong action that made no progress is removed (plan 4.1).
            blocked = stuck_actions(state.history, state.steps_since_progress) if self.hygiene else set()
            info = dict(raw_output="", attempts=0, latency=0., prompt_tokens=0, completion_tokens=0, note="")
            route_before, plan_before = list(buffer.route), list(buffer.plan)
            output = None
            if call or shadow is not None:
                output, usage, locations, note = self._call(state, searching, reasons, candidate, blocked)
                usage["note"] = note
                if shadow is not None:
                    shadow.update(usage, action=output["action"])
                if call:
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
            rejected = validation.startswith("rejected")
            state.last_repair = f"Rejected '{requested}': {validation} {violation}".strip() if rejected else ""

            prev = (memory.holding, {k: frozenset(v) for k, v in memory.processed.items()},
                    memory.completed_objects(), set(memory.lamps), set(memory.visits))
            obs, done, won = env.step(action)
            memory.observe(action, obs, env.admissible_commands)
            discovered = bool(memory.new_targets or (memory.light_task and set(memory.lamps) - prev[3]))
            progress = bool(memory.novel_view or discovered or memory.holding != prev[0]
                            or {k: frozenset(v) for k, v in memory.processed.items()} != prev[1]
                            or memory.completed_objects() != prev[2] or set(memory.visits) - prev[4])
            if base_policy == "voc_branch" and step < self.branch["step"]:
                replay_ok = replay_ok and obs == self.branch["obs"][step - 1]
            tracker.update(action, obs, memory, progress, discovered, rejected)
            state.history.append((action, obs))
            state.last_action, state.last_observation = action, obs
            state.steps_since_llm += 1
            state.steps_since_progress = 0 if progress else state.steps_since_progress + 1

            records.append(dict(
                step=step, phase="search" if searching else "delivery", features=feats, hard=hard, soft=soft,
                risk=risk, cached_action=candidate, cached_origin=origin, executable=executable,
                action=action, requested_action=requested, validation=validation, observation=obs,
                llm_called=call, trigger="+".join(reasons) if call else "reuse", origin=executed_origin,
                blocked=sorted(blocked), plan_before=plan_before, route_before=route_before,
                plan_after=list(buffer.plan), route_after=list(buffer.route), progress=progress,
                shadow=shadow, **info))
            if verbose:
                print(f"[{step:02d} {executed_origin:11s} {records[-1]['trigger']}] {action}\n  {obs[:160]}", flush=True)
            if done:
                break

        shadow_attempts = sum(r["shadow"]["attempts"] for r in records if r["shadow"] and not r["shadow"]["adopted"])
        return dict(
            game_file=env.game_file, task_type=env.task_type, task_desc=env.task_desc, policy=policy,
            variant=self.variant, success=bool(won), steps=len(records), replay_ok=replay_ok,
            llm_calls=sum(r["attempts"] for r in records),
            llm_latency_total=sum(r["latency"] for r in records),
            prompt_tokens=sum(r["prompt_tokens"] for r in records),
            completion_tokens=sum(r["completion_tokens"] for r in records),
            shadow_calls=shadow_attempts,
            trigger_counts=dict(Counter(r["trigger"] for r in records if r["llm_called"])),
            event_counts=dict(Counter(e for r in records for e in r["hard"] + r["soft"])),
            wall_seconds=time.perf_counter() - start, records=records)
