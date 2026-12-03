"""Guard against claiming matched public histories after observations diverge."""
from report.trace_review import common_prefix,extract


def rec(step,action,observation='ok',call=False,events=(),plan=()):
    return dict(step=step,action=action,observation=observation,llm_called=call,events=list(events),
        plan_remaining=list(plan),raw_output='',trigger=events[0] if events else '')


def row(records):
    return dict(game_file='task-1',task_desc='task',success=True,llm_calls=2,steps=len(records),records=records)


def test_same_actions_do_not_match_different_observations():
    a=row([rec(1,'look','room A'),rec(2,'go to x')])
    b=row([rec(1,'look','room B'),rec(2,'go to x')])
    assert common_prefix(a,b)==0


def test_local_t3_refresh_requires_existing_matching_next_plan_action():
    a=row([rec(1,'take mug',plan=['go to x']),rec(2,'go to x',call=True,events=['T3_subgoal_done'])])
    b=row([rec(1,'take mug',plan=['go to x']),rec(2,'go to x')])
    found=extract(dict(naive_event=[a],event=[b]))['matched_t3_next_action_unchanged']
    assert len(found)==1 and found[0]['step']==2
    a['records'][0]['plan_remaining']=['go to y']
    assert not extract(dict(naive_event=[a],event=[b]))['matched_t3_next_action_unchanged']


def test_refreshing_both_methods_is_not_a_skipped_event_call():
    a=row([rec(1,'take mug',plan=['go to x']),rec(2,'go to x',call=True,events=['T3_subgoal_done'])])
    b=row([rec(1,'take mug',plan=['go to x']),rec(2,'go to x',call=True)])
    assert not extract(dict(naive_event=[a],event=[b]))['matched_t3_next_action_unchanged']
