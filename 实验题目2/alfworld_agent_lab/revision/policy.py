"""Public-state features, local repairs and reproducible scheduling decisions."""
import hashlib
import json
from dataclasses import dataclass, field

from action_parser import canonical_action
from strategies.event_triggered import failed


def search_phase(memory):
    unfinished = set(memory.targets) - memory.completed_objects()
    return ((memory.holding == "nothing" and not unfinished)
            or (memory.light_task and memory.holding != "nothing" and not memory.lamps))


def effect(action, observation):
    """Check the expected publicly visible effect of the actual command."""
    verb = action.split(" ", 1)[0]
    prefixes = {"go": "you arrive at " + action[6:], "open": "you open",
                "take": "you pick up", "move": "you move", "heat": "you heat",
                "cool": "you cool", "clean": "you clean", "use": "you turn on"}
    expected = prefixes.get(verb, "no failure")
    ok = not failed(observation) and (expected == "no failure" or expected in observation.lower())
    return expected, ok


def cycle(history):
    return len(history) >= 4 and history[-4:-2] == history[-2:]


def uniform(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


@dataclass
class Buffer:
    plan: list = field(default_factory=list)
    route: list = field(default_factory=list)
    searching_at_request: bool = False

    def refresh(self, output, search, locations):
        head = output["action"]
        plan = [canonical_action(a) for a in output["plan"]]
        self.plan = plan[1:] if plan and plan[0] == head else plan
        self.route = list(dict.fromkeys(x for x in output["search_list"] if x in locations))
        self.searching_at_request = search

    def next(self, state, admissible, repair, route_enabled):
        memory = state.memory
        if repair:
            here = memory.location
            # Opening a closed location preserves the unconsumed route/placement tail.
            if ("open " + here in admissible and here in memory.closed
                and ((self.searching_at_request and search_phase(memory))
                     or (self.plan and self.plan[0].startswith("move ") and self.plan[0].endswith(" to "+here)))):
                return "open " + here, "local_open"
        if self.plan:
            return self.plan[0], "plan"
        if route_enabled and self.searching_at_request:
            for place in self.route:
                if (place != memory.location and place not in memory.searched
                        and "go to " + place in admissible):
                    return "go to " + place, "search_list"
        return "", "empty"

    def consume(self, choice, origin):
        if origin == "plan":
            self.plan.pop(0)
        if origin == "local_open" and self.plan and self.plan[0] == choice:
            self.plan.pop(0)
        if origin == "search_list":
            self.route.remove(choice[6:])


def assess(state, buffer, action, origin, legal, effect_ok, discovered, progress):
    hard, soft = [], []
    if not state.history:
        hard.append("initial")
    if state.history and (state.last_repair or failed(state.last_observation)):
        hard.append("previous_rejection")
    if not action:
        hard.append("empty")
    elif action not in legal:
        hard.append("inadmissible")
    if discovered and not action.startswith(("take ", "use ")):
        soft.append("discovery")
    if cycle(state.history) or state.steps_since_progress >= 6:
        soft.append("no_progress")
    if action and action in legal and action not in state.allowed_actions:
        soft.append("contract")
    if not effect_ok:
        soft.append("effect_mismatch")
    if buffer.searching_at_request and not search_phase(state.memory) and origin == "search_list" and "discovery" not in soft:
        soft.append("stale_route")
    features = dict(deviation=3 if hard else 2 if soft else int(origin=="local_open"),
                    since_call=state.steps_since_llm, plan_left=len(buffer.plan),
                    route_left=sum(p not in state.memory.searched and p!=state.memory.location for p in buffer.route),
                    searching=int(search_phase(state.memory)), verb=action.split(" ",1)[0] or "none",
                    origin=origin, novel_view=int(state.memory.novel_view), progress=int(progress),
                    stalled=state.steps_since_progress)
    for name in ["discovery","no_progress","contract","effect_mismatch","stale_route"]:
        features[name] = int(name in soft)
    return hard, soft, features


def score_tree(model, features):
    node = model["tree"]
    while "feature" in node:
        name = node["feature"]
        if "=" in name:
            base, value = name.split("=", 1)
            x = float(features[base] == value)
        else:
            x = float(features[name])
        node = node["left"] if x <= node["threshold"] else node["right"]
    return node["risk"]


def decide(policy, hard, soft, features, key, trigger_model=None):
    if policy == "react":
        return True, "each_step", None
    if policy.startswith("fixed"):
        k = 3 if policy == "fixed3" else 5
        if "empty" in hard or features["since_call"] >= k:
            return True, "empty" if "empty" in hard else "interval", None
        return False, "reuse", None
    if hard:
        return True, hard[0], None
    if policy.startswith("learn_"):
        risk = score_tree(trigger_model, features)
        gate = trigger_model["gates"][policy[6:]]
        call = risk > gate["threshold"] or (risk == gate["threshold"] and uniform("gate:"+key) < gate["tie_fraction"])
        return call, "learned_risk" if call else "reuse", risk
    if soft:
        if policy == "collect" and uniform("explore:"+key) < 0.30:
            return False, "exploratory_continue", None
        return True, soft[0], None
    return False, "reuse", None

