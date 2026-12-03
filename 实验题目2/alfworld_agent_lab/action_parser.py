"""Parse LLM outputs into (thought, action, plan) with admissible-command repair.

repair_action 已使用标准库模糊匹配补齐，方便先运行 ReAct 基线。
原始作业留白保留在课堂压缩包中。
"""
from __future__ import annotations

import re
from difflib import get_close_matches


def parse_step_output(text: str) -> tuple[str, str]:
    """Extract (thought, action) from a ReAct-style model output."""
    thought = ""
    action = ""
    for line in text.splitlines():
        ls = line.strip()
        if ls.lower().startswith("thought:"):
            thought = ls.split(":", 1)[1].strip()
        elif ls.lower().startswith("action:"):
            action = ls.split(":", 1)[1].strip().strip('"').strip("'")
            break
    if not action:
        # fall back: last non-empty line that looks like a command
        for line in reversed(text.splitlines()):
            ls = line.strip().strip('"').strip("'")
            if re.match(r"^(go to|take|put|move|open|close|heat|cool|clean|use|look|inventory|examine)\b", ls):
                action = ls
                break
    return thought, action


def parse_plan_output(text: str) -> tuple[str, list[str], str]:
    """Extract (thought, plan_list, first_action) from a planning output."""
    thought = ""
    plan: list[str] = []
    action = ""
    in_plan = False
    for line in text.splitlines():
        ls = line.strip()
        low = ls.lower()
        if low.startswith("thought:"):
            thought = ls.split(":", 1)[1].strip()
        elif low.startswith("plan:"):
            in_plan = True
        elif in_plan and re.match(r"^\d+[.)]\s*", ls):
            cmd = re.sub(r"^\d+[.)]\s*", "", ls).strip().strip('"').strip("'")
            if cmd:
                plan.append(cmd)
        elif low.startswith("action:"):
            action = ls.split(":", 1)[1].strip().strip('"').strip("'")
            in_plan = False
    if not action and plan:
        action = plan[0]
    return thought, plan, action


def repair_action(action: str, admissible: list[str], cutoff: float = 0.6) -> tuple[str, bool]:
    """Map a model action to the closest admissible command.

    模型输出的动作不在可选列表中时，把它映射到最相近的合法命令。

    提示：
      - 标准库 difflib.get_close_matches 可以直接用
      - 没有足够相近的候选时，返回一个安全的默认动作（如 "look"）
      - 返回值为 (修复后的动作, 是否发生了修复)
    """
    if action in admissible:
        return action, False
    if not admissible:
        return action, False
    matches = get_close_matches(action, admissible, n=1, cutoff=cutoff)
    return (matches[0] if matches else "look"), True


def canonical_action(action: str) -> str:
    """Normalize syntax only; never alter object IDs or destinations."""
    s=action.strip().strip('`"\' ').rstrip('.').lower()
    s=re.sub(r"^action:\s*", "", s)
    s=re.sub(r"\s+", " ", s)
    m=re.fullmatch(r"put (.+) (?:in/on|in|on) (.+)",s)
    return f"move {m[1]} to {m[2]}" if m else s


def guard_action(action: str, admissible: list[str]) -> tuple[str, str]:
    """Strict runtime repair: preserve the complete semantic arguments.

    Legacy repair_action above remains for the original classroom exercise;
    this guard prevents cross-object/destination nearest-neighbor repairs.
    """
    if action in admissible: return action,""
    normalized=canonical_action(action)
    matches=[cmd for cmd in admissible if canonical_action(cmd)==normalized]
    if len(matches)==1: return matches[0],"syntax_normalized"
    # look is a supported TextWorld meta command, even if omitted by a wrapper.
    return "look","rejected_semantic_mismatch"


def parse_model_output(text: str) -> tuple[str,list[str],str]:
    """Structured plan output, with classroom text as a compatible fallback."""
    import json
    try:
        obj=json.loads(text.strip().removeprefix('```json').removesuffix('```').strip())
        if not isinstance(obj,dict): raise ValueError('object required')
        plan=obj.get('plan',[])
        if not isinstance(plan,list) or not all(isinstance(x,str) for x in plan): raise ValueError('string plan required')
        return str(obj.get('thought','')),plan[:6],str(obj.get('action',''))
    except (ValueError,TypeError):
        thought,plan,action=parse_plan_output(text)
        if not action: thought,action=parse_step_output(text)
        return thought,plan[:6],action
