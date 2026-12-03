# -*- coding: utf-8 -*-
"""Unit tests for action parsing and repair (no ALFWorld needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from action_parser import parse_plan_output, parse_step_output, repair_action


def test_parse_step_basic():
    text = "Thought: I should pick up the mug.\nAction: take mug 1 from countertop 1"
    thought, action = parse_step_output(text)
    assert thought == "I should pick up the mug."
    assert action == "take mug 1 from countertop 1"


def test_parse_step_quoted_action():
    text = 'Thought: go.\nAction: "go to cabinet 1"'
    _, action = parse_step_output(text)
    assert action == "go to cabinet 1"


def test_parse_step_fallback_last_command_line():
    text = "Let me think. The mug is hot.\nput mug 1 in/on cabinet 1"
    _, action = parse_step_output(text)
    assert action == "put mug 1 in/on cabinet 1"


def test_parse_plan_basic():
    text = ("Thought: find and heat.\nPlan:\n1. go to countertop 1\n"
            "2. take mug 1 from countertop 1\n3. heat mug 1 with microwave 1\n"
            "Action: go to countertop 1")
    thought, plan, action = parse_plan_output(text)
    assert thought == "find and heat."
    assert plan == ["go to countertop 1", "take mug 1 from countertop 1",
                    "heat mug 1 with microwave 1"]
    assert action == "go to countertop 1"


def test_parse_plan_action_defaults_to_first():
    text = "Plan:\n1. look\n2. inventory\n"
    _, plan, action = parse_plan_output(text)
    assert action == "look"


def test_repair_exact_match():
    action, repaired = repair_action("look", ["look", "inventory"])
    assert action == "look" and not repaired


def test_repair_close_match():
    adm = ["go to countertop 1", "take mug 1 from countertop 1", "look"]
    action, repaired = repair_action("go to countertop 2", adm)
    assert repaired and action in adm


def test_repair_no_match_returns_look():
    action, repaired = repair_action("xyzzy nonsense", ["open fridge 1"])
    assert action == "look" and repaired
