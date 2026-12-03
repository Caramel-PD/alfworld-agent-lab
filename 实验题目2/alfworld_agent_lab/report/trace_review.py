"""Extract descriptive, inspectable evidence for qualitative trace discussion.

Selections explain mechanisms; they are not random samples or new hypothesis
tests. An unchanged next action after a refresh does not prove the whole new
plan was useless. No code here is used by the agent during evaluation.
"""
from __future__ import annotations
import argparse,collections,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_results import read_suite


def episode_digest(row):
    return hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()


def validate_reviewed_cases(notes,suites):
    """Bind manually written interpretations to the exact reviewed episodes."""
    for note in notes['cases']:
        for condition,evidence in note['episodes'].items():
            matches=[r for r in suites[note['suite']][condition] if r['game_file']==evidence['game_file']]
            if len(matches)!=1 or episode_digest(matches[0])!=evidence['episode_sha256']:
                raise ValueError('Reviewed case no longer matches its source episode: '+note['title'])
    return notes['cases']


def common_prefix(left,right):
    n=0
    for a,b in zip(left['records'],right['records']):
        if (a['action'],a['observation'])!=(b['action'],b['observation']):break
        n+=1
    return n


def extract(rows):
    matched=[];format_stats={}
    for condition,episodes in rows.items():
        stats=dict(logical_outputs=0,non_json_objects=0,action_plan_head_mismatches=0,max_raw_plan_length=0,max_refreshed_buffer_length=0)
        for row in episodes:
            for rec in row['records']:
                if not rec['llm_called']:continue
                stats['logical_outputs']+=1
                stats['max_refreshed_buffer_length']=max(stats['max_refreshed_buffer_length'],len(rec['plan_remaining'])+1)
                try:reply=json.loads(rec['raw_output'])
                except (ValueError,TypeError):stats['non_json_objects']+=1;continue
                if not isinstance(reply,dict):stats['non_json_objects']+=1;continue
                plan=reply.get('plan',[])
                if isinstance(plan,list):
                    stats['max_raw_plan_length']=max(stats['max_raw_plan_length'],len(plan))
                    stats['action_plan_head_mismatches']+=bool(plan and reply.get('action')!=plan[0])
        format_stats[condition]=stats
    if 'naive_event' in rows and 'event' in rows:
        if [r['game_file'] for r in rows['naive_event']]!=[r['game_file'] for r in rows['event']]:
            raise ValueError('Qualitative pairing requires identical task IDs and order')
        for left,right in zip(rows['naive_event'],rows['event']):
            n=common_prefix(left,right)
            for i in range(1,n):
                prev=left['records'][i-1];a=left['records'][i];b=right['records'][i]
                if (a['llm_called'] and 'T3_subgoal_done' in a.get('events',[]) and not b['llm_called']
                    and prev['plan_remaining'] and prev['plan_remaining'][0]==a['action']):
                    matched.append(dict(game_file=left['game_file'],task=left['task_desc'],step=a['step'],
                        identical_action_observation_prefix=n,preceding_action=prev['action'],
                        preceding_observation=prev['observation'],old_naive_plan=prev['plan_remaining'],
                        executed_action=a['action'],naive_events=a['events'],event_events=b['events'],
                        naive_new_plan=a['plan_remaining'],event_remaining_plan=b['plan_remaining'],
                        naive_model_output=a['raw_output'],naive_success=left['success'],event_success=right['success'],
                        naive_calls=left['llm_calls'],event_calls=right['llm_calls']))
    failures=[]
    for condition,episodes in rows.items():
        for row in episodes:
            if row['success']:continue
            records=row['records'];tail=records[-10:]
            repeated=collections.Counter(r['action'] for r in tail if r['action'].startswith(('heat ','cool ','clean ')))
            refreshes=collections.Counter(e for r in tail if r['llm_called'] for e in r.get('events',[]))
            failures.append(dict(condition=condition,game_file=row['game_file'],task=row['task_desc'],
                steps=row['steps'],calls=row['llm_calls'],tail_model_steps=sum(bool(r['llm_called']) for r in tail),
                tail_trigger_events=dict(refreshes),repeated_processing_in_tail={k:v for k,v in repeated.items() if v>=2},
                tail=[{k:r[k] for k in ('step','action','observation','llm_called','trigger','events','plan_remaining','raw_output')} for r in tail]))
    return dict(matched_t3_next_action_unchanged=matched,failed_episodes=failures,planning_format=format_stats,
        notes=['Descriptive post-evaluation trace review; no additional model calls or new significance tests.',
               'Identical action-observation prefixes establish comparable public histories for the chosen local step.',
               'Unchanged next action is a candidate excess refresh; the refreshed future plan could still be useful.',
               'Failure with frequent refreshes is not by itself evidence of a missed trigger.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite-dir',required=True);a=p.parse_args()
    root=Path(a.suite_dir);_,rows,_=read_suite(root);data=extract(rows)
    data['analysis_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output=root/'analysis/qualitative_evidence.json';output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Qualitative evidence:',output,'matched T3 local steps=',len(data['matched_t3_next_action_unchanged']))


if __name__=='__main__':main()
