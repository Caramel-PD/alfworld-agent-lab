"""Regression tests for failure modes that the original tests do not cover."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from action_parser import guard_action
from memory import ObservationMemory
from strategies import build_strategy
from strategies.base import AgentState
from agent_loop import Agent
from metrics import compute_metrics

@pytest.mark.parametrize('requested,legal',[
    ('move mug 1 to sidetable 1','move mug 1 to diningtable 1'),
    ('take mug 2 from table 1','take mug 1 from table 1'),
    ('go to cabinet 2','go to cabinet 1'),
    ('heat mug 1 with microwave 1','clean mug 1 with sinkbasin 1')])
def test_guard_never_changes_semantic_arguments(requested,legal):
    assert guard_action(requested,[legal,'look'])==('look','rejected_semantic_mismatch')

def test_alias_is_syntax_only():
    assert guard_action('put mug 1 in/on cabinet 1',['move mug 1 to cabinet 1'])==('move mug 1 to cabinet 1','syntax_normalized')

class Env:
    admissible_commands=['look','inventory','go to cabinet 1','take mug 1 from table 1']
    def action_failed(self,obs):return 'Nothing happens' in obs
    def action_admissible(self,action):return action in self.admissible_commands

class Replay:
    def __init__(self,replies):self.replies=iter(replies)
    def chat(self,prompt):return next(self.replies),0.01

def test_refresh_replaces_old_plan_even_single_step():
    llm=Replay(['Plan:\n1. look\n2. inventory\nAction: look','Action: look'])
    agent=Agent(Env(),llm,build_strategy('fixed'))
    state=AgentState(task_desc='t',memory=ObservationMemory('t'))
    agent._llm_action(state,'plan'); assert state.plan==['look','inventory']
    agent._llm_action(state,'step'); assert state.plan==['look'] and state.plan_idx==1
    assert state.plan_version==2

def test_rejected_refresh_invalidates_stale_plan():
    agent=Agent(Env(),Replay(['Action: move mug 1 to sidetable 1']),build_strategy('event'))
    state=AgentState(task_desc='t',plan=['inventory'],memory=ObservationMemory('t'))
    _,action,_,raw,requested,validation=agent._llm_action(state,'step')
    assert action=='look' and requested=='move mug 1 to sidetable 1'
    assert state.plan==[] and validation=='rejected_semantic_mismatch'

@pytest.mark.parametrize('task,target',[
    ('put a hot mug in cabinet.','mug'),('put two apple on countertop.','apple'),
    ('look at cd under the desklamp.','cd'),('put some clean cloth on table.','cloth')])
def test_target_extraction(task,target):assert ObservationMemory(task).target==target

def test_memory_tracks_public_inventory_and_processing():
    m=ObservationMemory('put a hot mug in cabinet.')
    m.observe('go to table 1','On table 1, you see a mug 1.',['take mug 1 from table 1'])
    assert m.targets=={'mug 1':'table 1'} and m.new_targets=={'mug 1'}
    m.observe('take mug 1 from table 1','You pick up the mug 1.',[])
    assert m.holding=='mug 1' and 'mug 1' not in m.targets
    m.observe('heat mug 1 with microwave 1','Nothing happens.',[])
    assert not m.processed
    m.observe('heat mug 1 with microwave 1','You heat the mug 1.',[])
    assert m.processed['mug 1']=={'heat'}
    m.observe('move mug 1 to cabinet 1','You move the mug 1 to cabinet 1.',[])
    assert m.holding=='nothing'

def test_closed_container_is_not_marked_searched():
    m=ObservationMemory('put a mug on desk.')
    m.observe('go to cabinet 1','The cabinet 1 is closed.',['open cabinet 1'])
    assert 'cabinet 1' in m.closed and 'cabinet 1' not in m.searched
    m.observe('open cabinet 1','You open cabinet 1. In it you see nothing.',[])
    assert 'cabinet 1' in m.searched

def test_plan_aware_event_does_not_interrupt_expected_take():
    state=AgentState(task_desc='t',history=[('take mug 1 from table 1','You pick up mug 1.')],
                     last_action='take mug 1 from table 1',last_observation='You pick up mug 1.',
                     plan=['go to cabinet 1'])
    assert not build_strategy('event').decide(state,Env()).call_llm
    state.plan_idx=0
    assert build_strategy('naive_event').decide(state,Env()).trigger=='T3_subgoal_done'

def test_discovery_already_expected_in_plan_is_not_redundantly_triggered():
    memory=ObservationMemory('put a mug on table.');memory.new_targets={'mug 1'}
    state=AgentState(task_desc='t',history=[('go to table 1','ok')],
        plan=['take mug 1 from table 1'],memory=memory)
    assert not build_strategy('event').decide(state,Env()).call_llm
    state.plan=['look']; state.plan_idx=0
    assert build_strategy('event').decide(state,Env()).trigger=='T2_target_discovered'

def test_loop_trigger_before_no_progress_limit():
    state=AgentState(history=[('look','same'),('inventory','empty')]*2,plan=['look'],steps_since_progress=2)
    assert build_strategy('event').decide(state,Env()).trigger=='T4_no_progress'

def test_metrics_expose_technical_errors_and_exact_counts():
    rows=[dict(success=True,task_type='t',steps=2,llm_calls=3,llm_latency_total=1.5,prompt_tokens=50),
          dict(success=False,task_type='t',steps=0,llm_calls=3,llm_latency_total=2,error='API down')]
    m=compute_metrics(rows)
    assert m['technical_errors']==1 and m['llm_calls_total']==6 and m['success_rate']==.5
    assert m['prompt_tokens_total']==50
    assert m['success_rate_ci95'][0]<.5<m['success_rate_ci95'][1]


def test_structured_plan_parses_and_replaces_consistently():
    from action_parser import parse_model_output
    thought,plan,action=parse_model_output('{"thought":"deliver","action":"look","plan":["look","inventory"]}')
    assert thought=='deliver' and action==plan[0]=='look' and plan[1]=='inventory'

def test_common_candidate_filter_uses_public_task_type():
    env=Env(); env.admissible_commands=['help','inventory','examine table 1','take apple 1 from table 1','take mug 1 from table 1','look']
    agent=Agent(env,Replay([]),build_strategy('react'))
    state=AgentState(task_desc='put a mug in cabinet.',memory=ObservationMemory('put a mug in cabinet.'))
    assert agent._candidate_actions(state)==['take mug 1 from table 1']

def test_lamp_memory_comes_from_public_affordance():
    m=ObservationMemory('look at cd under desklamp.')
    m.observe('go to desk 1','On desk 1, you see a desklamp 1.',['use desklamp 1'])
    assert m.lamps=={'desklamp 1':'desk 1'}

def test_request_retry_counts_every_attempt_and_schema(monkeypatch):
    from types import SimpleNamespace as NS
    import llm as module
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    client=module.LLMClient.__new__(module.LLMClient)
    for key,value in dict(model='test',temperature=0,max_tokens=256,call_count=0,total_latency=0.,failed_attempts=0,prompt_tokens=0,completion_tokens=0,last_usage={}).items():setattr(client,key,value)
    seen=[]
    def request(**kwargs):
        seen.append(kwargs)
        if len(seen)==1:raise ConnectionError('temporary')
        return NS(choices=[NS(message=NS(content='{}'))],usage=NS(prompt_tokens=10,completion_tokens=5))
    client.client=NS(chat=NS(completions=NS(create=request)))
    client.chat('test',allowed_actions=['look'])
    assert client.call_count==2 and client.failed_attempts==1
    assert client.stats()['prompt_tokens']==10 and client.stats()['completion_tokens']==5
    assert seen[0]['response_format']['json_schema']['schema']['properties']['action']['enum']==['look']
    assert seen[0]['temperature']==0 and seen[0]['max_tokens']==256


def test_search_contract_keeps_unsearched_and_known_target_routes():
    env=Env();env.admissible_commands=['go to shelf 1','go to shelf 2','look']
    m=ObservationMemory('put a mug in cabinet.');m.locations={'shelf 1','shelf 2'};m.searched={'shelf 1'}
    state=AgentState(memory=m)
    agent=Agent(env,Replay([]),build_strategy('react'))
    assert agent._candidate_actions(state)==['go to shelf 2']
    m.targets={'mug 1':'shelf 1'}
    assert 'go to shelf 1' in agent._candidate_actions(state)
    m.targets={};m.holding='mug 1'
    assert 'go to shelf 1' in agent._candidate_actions(state)

def test_closed_receptacle_contract_requires_inspection_before_leaving():
    env=Env();env.admissible_commands=['go to shelf 1','open cabinet 1','look']
    m=ObservationMemory('put a mug in cabinet.');m.location='cabinet 1';m.closed={'cabinet 1'}
    agent=Agent(env,Replay([]),build_strategy('react'))
    assert agent._candidate_actions(AgentState(memory=m))==['open cabinet 1']

def test_completed_object_contract_checks_processing_and_destination():
    m=ObservationMemory('put a hot mug in cabinet.')
    m.placed=[('mug 1','cabinet 1'),('mug 2','table 1')]
    assert m.completed_objects()==set()
    m.processed={'mug 1':{'heat'},'mug 2':{'heat'}}
    assert m.completed_objects()=={'mug 1'}

def test_enhanced_contract_event_and_ablation_are_distinct():
    state=AgentState(plan=['look'],history=[('inventory','empty')],allowed_actions=['go to cabinet 1'])
    decision=build_strategy('event').decide(state,Env())
    assert decision.trigger=='T6_plan_contract'
    state.plan_idx=0
    decision=build_strategy('event',disable=['T6_plan_contract']).decide(state,Env())
    assert not decision.call_llm


@pytest.mark.parametrize('task,target,processing',[
 ('put a mug in cabinet','mug',set()),('put some mug on shelf','mug',set()),
 ('put two book in desk','book',set()),('find two book and put them in desk','book',set()),
 ('look at cd under the desklamp','cd',set()),('examine the cd with the desklamp','cd',set()),
 ('put a clean cloth in cabinet','cloth',{'clean'}),('clean some cloth and put it in cabinet','cloth',{'clean'}),
 ('put a cool tomato in garbagecan','tomato',{'cool'}),('cool some tomato and put it in garbagecan','tomato',{'cool'}),
 ('put a hot mug in cabinet','mug',{'heat'}),('heat some mug and put it in cabinet','mug',{'heat'})])
def test_all_twelve_official_task_language_templates(task,target,processing):
    m=ObservationMemory(task)
    assert m.target==target and m.required_processing==processing

def test_light_task_searches_unknown_lamp_while_holding_target():
    env=Env();env.admissible_commands=['go to desk 1','go to sidetable 1','look']
    m=ObservationMemory('look at cd under the desklamp.')
    m.holding='cd 1';m.locations={'desk 1','sidetable 1'};m.searched={'desk 1'}
    agent=Agent(env,Replay([]),build_strategy('react'))
    assert agent._candidate_actions(AgentState(memory=m))==['go to sidetable 1']


def test_temperature_state_is_exclusive_but_cleanliness_is_independent():
    m=ObservationMemory('put a cool mug in cabinet.')
    m.observe('clean mug 1 with sinkbasin 1','You clean mug 1.',[])
    m.observe('cool mug 1 with fridge 1','You cool mug 1.',[])
    assert m.processed['mug 1']=={'clean','cool'}
    m.observe('heat mug 1 with microwave 1','You heat mug 1.',[])
    assert m.processed['mug 1']=={'clean','heat'}
    m.observe('cool mug 1 with fridge 1','Nothing happens.',[])
    assert m.processed['mug 1']=={'clean','heat'}

@pytest.mark.parametrize('strategy',['react','fixed','event','naive_event'])
def test_all_schedulers_use_the_same_runtime_goal_guard(strategy):
    class Physics:
        task_desc='cool some tomato and put it in garbagecan.'
        task_type='pick_cool_then_place_in_recep';game_file='stub';moves=0
        obs='The tomato is not cooled.'
        admissible_commands=['look','move tomato 1 to garbagecan 1','cool tomato 1 with fridge 1']
        def __init__(self):self.actions=[]
        def action_failed(self,obs):return False
        def action_admissible(self,a):return a in self.admissible_commands
        def step(self,a):
            self.moves+=1;self.actions.append(a)
            return 'You observe the room.',self.moves>=2,False
    class CounterReplay:
        def __init__(self):self.call_count=0;self.total_latency=0.;self.last_usage={}
        def chat(self,prompt):
            self.call_count+=1;self.total_latency+=.01
            if self.call_count==1:return 'Plan:\n1. look\n2. move tomato 1 to garbagecan 1\nAction: look',.01
            return 'Action: look',.01
    env=Physics();agent=Agent(env,CounterReplay(),build_strategy(strategy))
    result=agent.run_episode()
    assert result.steps==2 and env.actions==['look','look']
    if strategy=='fixed':assert result.validation_counts['rejected_goal_contract']==1

def test_goal_contract_does_not_reject_completed_processing():
    m=ObservationMemory('cool some tomato and put it in garbagecan.')
    state=AgentState(memory=m)
    a=Agent(Env(),Replay([]),build_strategy('event'))
    assert a._goal_violation('clean tomato 1 with sinkbasin 1',state)=='processing_not_required_by_task'
    assert a._goal_violation('move tomato 1 to garbagecan 1',state)=='required_processing_not_completed'
    m.processed={'tomato 1':{'cool'}}
    assert a._goal_violation('move tomato 1 to garbagecan 1',state)==''
    assert a._goal_violation('move tomato 1 to countertop 1',state)=='wrong_destination_type'
