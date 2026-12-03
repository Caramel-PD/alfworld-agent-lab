from types import SimpleNamespace

import pytest
from memory import ObservationMemory
from strategies.base import AgentState
from revision.policy import Buffer, assess, decide, effect, search_phase, score_tree
from revision.learn import hindsight,gate


def state():
    m=ObservationMemory("put a hot mug in cabinet.")
    return AgentState("put a hot mug in cabinet.",memory=m,allowed_actions=[])


def test_closed_container_preserves_the_route_and_skips_visited_places():
    s=state()
    b=Buffer()
    b.refresh({"action":"go to cabinet 1","plan":["go to cabinet 1"],
               "search_list":["cabinet 1","desk 1","cabinet 2","desk 1"]}, True,["cabinet 1","desk 1","cabinet 2"])
    s.memory.observe("go to cabinet 1","You arrive at cabinet 1. The cabinet 1 is closed.",["open cabinet 1"])
    assert b.next(s,{"open cabinet 1","go to desk 1"},True,True)==("open cabinet 1","local_open")
    b.consume("open cabinet 1","local_open")
    s.memory.observe("open cabinet 1","You open the cabinet 1. In it, you see nothing.",[])
    assert b.next(s,{"go to desk 1"},True,True)==("go to desk 1","search_list")
    assert b.next(s,{"go to desk 1"},False,False)==("","empty")


def test_open_before_put_preserves_placement_action():
    s=state()
    s.memory.location="cabinet 1"
    s.memory.closed={"cabinet 1"}
    b=Buffer(["move mug 1 to cabinet 1"])
    action,origin=b.next(s,{"open cabinet 1"},True,True)
    assert origin=="local_open"
    b.consume(action,origin)
    assert b.plan==["move mug 1 to cabinet 1"]


def test_double_object_search_restarts_and_lamp_has_own_search():
    m=ObservationMemory("find two book and put them in desk.")
    m.placed=[("book 1","desk 1")]
    m.targets={"book 1":"desk 1"}
    assert search_phase(m)
    m.targets["book 2"]="bed 1"
    assert not search_phase(m)
    m=ObservationMemory("examine the book with the desklamp.")
    m.holding="book 1"
    assert search_phase(m)
    m.lamps["desklamp 1"]="desk 1"
    assert not search_phase(m)


def test_rule_stops_on_discovery_while_fixed_schedule_waits():
    s=state()
    s.history=[("go to bed 1","you see mug 1")]
    s.allowed_actions=["go to desk 1","take mug 1 from bed 1"]
    b=Buffer(route=["desk 1"],searching_at_request=True)
    hard,soft,features=assess(s,b,"go to desk 1","search_list",set(s.allowed_actions),True,True,True)
    assert not hard and "discovery" in soft
    assert decide("rule",hard,soft,features,"x")[0]
    assert not decide("fixed5_repair",hard,soft,features,"x")[0]
    s.steps_since_llm=5
    assert decide("fixed5",[],[],{"since_call":5},"x")[0]


def test_rule_priority_and_inspection_of_actual_effect():
    assert effect("go to cabinet 1","You arrive at desk 1.")[1] is False
    assert effect("open cabinet 1","Nothing happens.")[1] is False
    assert decide("learn_economy",["inadmissible"],[],{},"x",None)==(True,"inadmissible",None)


def test_tree_categorical_node_and_calibration_ties():
    model={"tree":{"feature":"verb=go","threshold":.5,"left":{"risk":.2},"right":{"risk":.7}}}
    assert score_tree(model,{"verb":"go"})==.7
    for rate in [.2,.4,.6]:
        g=gate([.2,.2,.2,.7,.7],rate)
        actual=sum(x>g["threshold"] or False for x in [.2,.2,.2,.7,.7])+sum(x==g["threshold"] for x in [.2,.2,.2,.7,.7])*g["tie_fraction"]
        assert actual/5==pytest.approx(rate)


def record(**kw):
    return dict({"llm_called":False,"soft":[],"hard":[],"env_failed":False,"cycle_after":False,"validation":""},**kw)


def test_retrospective_does_not_charge_next_replanner_for_a_later_failure():
    ep={"records":[record(),record(llm_called=True),record(env_failed=True)],"success":False}
    assert hindsight(ep,0)[:2]==(None,"replanned")
    ep["records"][1]["hard"]=["inadmissible"]
    assert hindsight(ep,0)[:2]==(1,"next_inadmissible")


def test_two_step_label_weights_and_terminal_censoring():
    ep={"records":[record(soft=["contract"]),record(soft=["no_progress"])],"success":False}
    assert hindsight(ep,0)==pytest.approx((0,"two_steps_observed",1/.09))
    assert hindsight(ep,1)[:2]==(None,"timeout")
    ep["success"]=True
    assert hindsight(ep,1)[:2]==(0,"win")

def test_capped_json_only_uses_complete_top_level_fields():
    from revision.model import decode
    raw='{"thought":"open it","action":"open cabinet 1","plan":["open cabinet 1"],"search_list":["cab'
    data,mode=decode(raw,["open cabinet 1"],True)
    assert mode=="token_cap_complete_fields" and data["action"]=="open cabinet 1" and data["search_list"]==[]
    with pytest.raises(ValueError):
        decode('{"thought":"open cabinet 1","action":"open cab',["open cabinet 1"],True)
