"""Strategy registry, including a deliberately naive event comparator."""
from strategies.react import ReactStrategy
from strategies.fixed_interval import FixedIntervalStrategy
from strategies.event_triggered import EventTriggeredStrategy

def build_strategy(name,**kwargs):
    if name=="react": return ReactStrategy()
    if name=="fixed": return FixedIntervalStrategy(kwargs.get("k",3))
    if name in ("event","naive_event"):
        return EventTriggeredStrategy(kwargs.get("no_progress_limit",6),naive=name=="naive_event",disable=kwargs.get("disable",()))
    raise ValueError(f"unknown strategy: {name}")
