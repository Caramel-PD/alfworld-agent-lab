"""Observation-only working memory. Never reads game files or expert info."""
from __future__ import annotations
import re
from collections import Counter

class ObservationMemory:
    def __init__(self,task):
        self.task=task
        m=re.search(r"(?:put|find|examine|look at|heat|cool|clean)\s+(?:(?:a|an|the|some|two)\s+)?(?:(?:hot|cold|clean|cool|heated|cooled|cleaned)\s+)*([a-z]+)",task.lower())
        self.target=m.group(1) if m else ""
        if self.target in ('it','them','one'):self.target=""
        self.light_task=task.lower().startswith(('look at ','examine '))
        goal=re.search(r"\b(?:in|on)\s+(?:the\s+)?([a-z]+)",task.lower())
        self.goal_type=goal.group(1) if goal else ""
        self.required_processing={verb for verb,words in {'heat':('hot','heat','heated'),'cool':('cool','cold','cooled'),'clean':('clean','cleaned')}.items() if any(re.search(r'\b'+word+r'\b',task.lower()) for word in words)}
        self.location="unknown"; self.holding="nothing"
        self.locations=set(); self.searched=set(); self.closed=set()
        self.visits=Counter(); self.targets={}; self.seen_targets=set(); self.new_targets=set()
        self.lamps={}; self.processed={}; self.placed=[]; self.novel_view=False
    def observe(self,action,obs,admissible):
        before=set(self.searched)
        success=not any(x in obs.lower() for x in ("nothing happens","you can't","you cannot"))
        if action.startswith("go to ") and success:
            self.location=action[6:]; self.visits[self.location]+=1
        m=re.match(r"take (.+) from (.+)",action)
        if m and success:
            self.holding=m[1]; self.targets.pop(m[1],None)
        m=re.match(r"move (.+) to (.+)",action)
        if m and success:
            self.holding="nothing"; self.targets[m[1]]=m[2]; self.placed.append((m[1],m[2]))
        m=re.match(r"(heat|cool|clean) (.+) with (.+)",action)
        if m and success:
            status=self.processed.setdefault(m[2],set())
            if m[1]=='heat':status.discard('cool')
            if m[1]=='cool':status.discard('heat')
            status.add(m[1])
        if self.location!="unknown":
            if "is closed" in obs.lower(): self.closed.add(self.location)
            elif success and (action.startswith("open ") or "you see" in obs.lower() or "you arrive" in obs.lower()):
                self.closed.discard(self.location); self.searched.add(self.location)
        visible={}
        for cmd in admissible:
            if cmd.startswith("go to "): self.locations.add(cmd[6:])
            m=re.match(r"take (.+) from (.+)",cmd)
            if m and (not self.target or m[1].rsplit(" ",1)[0]==self.target): visible[m[1]]=m[2]
        for cmd in admissible:
            if cmd.startswith("use ") and "lamp" in cmd:
                self.lamps[cmd[4:]]=self.location
        self.new_targets=set(visible)-self.seen_targets
        self.seen_targets.update(visible); self.targets.update(visible)
        self.novel_view=bool(self.searched-before or self.new_targets)
    def completed_objects(self):
        return {obj for obj,place in self.placed if self.goal_type and place.rsplit(" ",1)[0]==self.goal_type and self.required_processing<=self.processed.get(obj,set())}
    def render(self):
        processed={k:sorted(v) for k,v in self.processed.items()}
        return (f"Current location: {self.location}\nHolding: {self.holding}\n"
                f"Task destination type: {self.goal_type}\n"
                f"Already placed at task destination: {sorted(self.completed_objects())}\n"
                f"Known lamp locations: {self.lamps}\n"
                f"Target object type: {self.target}\nKnown target locations: {self.targets}\n"
                f"Processed objects (successful actions only): {processed}\n"
                f"Placed objects: {self.placed}\nClosed receptacles: {sorted(self.closed)}\n"
                f"Searched receptacles: {sorted(self.searched)}\n"
                f"Not yet searched: {sorted(self.locations-self.searched)}\n"
                f"Visit counts: {dict(self.visits)}")
