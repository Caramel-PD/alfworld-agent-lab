"""Checks for diagnostics that must not alter the frozen inference path."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from report.extra_analysis import decomposition,room_bootstrap,compare,diagnostic_flags

def row(i,success,calls,steps):
    return dict(game_file=f'/data/valid_seen/pick_and_place_simple-Mug-None-Table-{i//2+1}/trial_{i}/game.tw-pddl',
        task_type='pick_and_place_simple',task_desc='unit test',success=success,llm_calls=calls,steps=steps,
        llm_latency_total=1.,records=[dict(llm_called=j<min(calls,steps),action='look',observation='same') for j in range(steps)])

def test_cost_identity_separates_steps_and_request_density():
    baseline=[row(i,True,4,4) for i in range(4)]
    new=[row(i,True,2,3) for i in range(4)]
    d=decomposition(baseline,new)
    assert d['call_ratio']==.5 and d['step_ratio']==.75
    assert abs(d['request_density_ratio']-2/3)<1e-12
    assert abs(d['identity_residual'])<1e-12

def test_cluster_resampling_retains_paired_known_effect():
    baseline=[row(i,False,4,4) for i in range(10)]
    new=[row(i,True,2,3) for i in range(10)]
    a=room_bootstrap(baseline,new,repeats=100)
    assert a==room_bootstrap(baseline,new,repeats=100)
    assert a['room_count']==5 and a['call_saving_ci95']==[.5,.5]
    assert a['success_delta_ci95']==[1.,1.]

def test_common_success_is_explicit_outcome_conditioning():
    baseline=[row(i,i!=0,4,4) for i in range(4)]
    new=[row(i,i!=1,2,3) for i in range(4)]
    d=compare(baseline,new)
    assert d['common_success']['decomposition']['n']==2
    assert len(d['common_success']['task_ids'])==2
    assert 'never substitutes' in d['common_success']['note']
    with pytest.raises(ValueError):compare(baseline,list(reversed(new)))

def test_diagnostic_flags_are_not_mutually_exclusive():
    episode=row(0,False,50,50)
    episode['validation_counts']={'rejected_goal_contract':2}
    assert set(diagnostic_flags(episode))=={'budget_exhausted','goal_contract_rejection','repeated_two_cycle'}
