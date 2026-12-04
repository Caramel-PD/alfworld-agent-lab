"""Few-shot example pool shared by every scheduling policy.

All examples are hand-written in the observation style of the official train split.
None is copied from a valid_seen or valid_unseen game.

Prompt variants compared in workflow step 1 (plan section 4.1). B won (36/36 vs A 33/36, C 29/36) and is frozen as the shared prompt:
  A: the three v6 examples, unchanged
  B: A plus three short textual rules aimed at the observed failure types
  C: the search example plus one complete example of the current task type
"""

SEARCH = ('Searching a kitchen for a mug, countertop 1, cabinet 1 and cabinet 2 are available: '
          '{"thought":"Search the counter and cabinets.","action":"go to countertop 1",'
          '"plan":["go to countertop 1"],"search_list":["countertop 1","cabinet 1","cabinet 2"]}')

HEAT = ('Task: put a hot mug in cabinet. A mug is visible on the counter: '
        '{"thought":"Take it, heat it, then place it.","action":"take mug 1 from countertop 1",'
        '"plan":["take mug 1 from countertop 1","go to microwave 1","heat mug 1 with microwave 1",'
        '"go to cabinet 1","open cabinet 1","move mug 1 to cabinet 1"],"search_list":[]}')

V6_TWO_FIRST = ('Task: put two books in desk. Holding book 1 at desk 1: '
                '{"thought":"Place the first book now.","action":"move book 1 to desk 1",'
                '"plan":["move book 1 to desk 1"],"search_list":[]}')

BY_TYPE = {
    "pick_and_place_simple": (
        'Task: put some soapbar on toilet. Holding nothing, a soapbar 2 is visible on countertop 1: '
        '{"thought":"Take it and place it on the toilet.","action":"take soapbar 2 from countertop 1",'
        '"plan":["take soapbar 2 from countertop 1","go to toilet 1","move soapbar 2 to toilet 1"],'
        '"search_list":[]}'),
    "pick_two_obj_and_place": (
        'Task: put two pillow in sofa. Already placed pillow 1 in sofa 1. Holding nothing, pillow 2 was seen on bed 1: '
        '{"thought":"Fetch the second pillow and put it in the same sofa 1.","action":"go to bed 1",'
        '"plan":["go to bed 1","take pillow 2 from bed 1","go to sofa 1","move pillow 2 to sofa 1"],'
        '"search_list":[]}'),
    "look_at_obj_in_light": (
        'Task: look at book under the desklamp. A book 1 and a desklamp 1 are on desk 1, holding nothing: '
        '{"thought":"Hold the book first, then turn on the lamp.","action":"take book 1 from desk 1",'
        '"plan":["take book 1 from desk 1","use desklamp 1"],"search_list":[]}'),
    "pick_clean_then_place_in_recep": (
        'Task: put a clean spatula in drawer. Just picked up spatula 1 at countertop 2, it is not cleaned yet: '
        '{"thought":"Clean it at the sink before placing it.","action":"go to sinkbasin 1",'
        '"plan":["go to sinkbasin 1","clean spatula 1 with sinkbasin 1","go to drawer 1","open drawer 1",'
        '"move spatula 1 to drawer 1"],"search_list":[]}'),
    "pick_heat_then_place_in_recep": HEAT,
    "pick_cool_then_place_in_recep": (
        'Task: put a cool tomato in microwave. Holding tomato 1, it is not cooled yet: '
        '{"thought":"Cool it in the fridge, then place it.","action":"go to fridge 1",'
        '"plan":["go to fridge 1","cool tomato 1 with fridge 1","go to microwave 1","open microwave 1",'
        '"move tomato 1 to microwave 1"],"search_list":[]}'),
}

RULES_B = (
    "\nFor heat, cool or clean tasks, the step right after taking the object is the appliance; "
    "only a processed object may go to the destination."
    "\nFor two-object tasks, put the second object into the same receptacle where the first one was placed."
    "\nFor light tasks, take the object first and keep holding it while you use the lamp."
)

VARIANTS = ("A", "B", "C")


def examples_for(variant, task_type):
    if variant in ("A", "B"):
        return "\n".join([SEARCH, HEAT, V6_TWO_FIRST])
    if variant == "C":
        return "\n".join([SEARCH, BY_TYPE[task_type]])
    raise ValueError(f"Unknown prompt variant {variant}")


def rules_for(variant):
    return RULES_B if variant == "B" else ""
