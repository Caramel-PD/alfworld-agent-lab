"""Predeclared diagnostics, separate from the frozen inference implementation."""
from __future__ import annotations
import argparse,collections,hashlib,json,math,random,sys
from pathlib import Path,PurePosixPath
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_results import read_suite,paired_bootstrap,percentile
from metrics import compute_metrics

SEED=20261118

def assert_paired(reference,rows):
    if [x['game_file'] for x in reference]!=[x['game_file'] for x in rows]:
        raise ValueError('Pairing requires identical task IDs and order')

def room_id(row):
    task=PurePosixPath(row['game_file']).parent.parent.name
    room=task.rsplit('-',1)[-1]
    if not room.isdigit():raise ValueError(f'Cannot identify public scene group: {task}')
    return room

def decomposition(reference,rows):
    assert_paired(reference,rows)
    n=len(rows)
    if not n:return {'n':0}
    base_calls=sum(x['llm_calls'] for x in reference); new_calls=sum(x['llm_calls'] for x in rows)
    base_steps=sum(x['steps'] for x in reference); new_steps=sum(x['steps'] for x in rows)
    if not base_calls or not base_steps or not new_steps:raise ValueError('Nonpositive denominators')
    call_ratio=new_calls/base_calls; step_ratio=new_steps/base_steps
    density_ratio=(new_calls/new_steps)/(base_calls/base_steps)
    return dict(n=n,call_ratio=call_ratio,step_ratio=step_ratio,request_density_ratio=density_ratio,
                reference_requests_per_step=base_calls/base_steps,new_requests_per_step=new_calls/new_steps,
                reference_logical_call_rate=sum(sum(bool(t['llm_called']) for t in r['records']) for r in reference)/base_steps,
                new_logical_call_rate=sum(sum(bool(t['llm_called']) for t in r['records']) for r in rows)/new_steps,
                identity_residual=call_ratio-step_ratio*density_ratio,
                reference_calls_per_task=base_calls/n,new_calls_per_task=new_calls/n)

def room_bootstrap(reference,rows,repeats=5000):
    assert_paired(reference,rows)
    grouped=collections.defaultdict(list)
    for i,r in enumerate(reference):grouped[room_id(r)].append(i)
    keys=sorted(grouped);rng=random.Random(SEED)
    success=[];cost=[]
    for _ in range(repeats):
        sampled=rng.choices(keys,k=len(keys))
        idx=[i for key in sampled for i in grouped[key]]
        success.append(sum(int(rows[i]['success'])-int(reference[i]['success']) for i in idx)/len(idx))
        denominator=sum(reference[i]['llm_calls'] for i in idx)
        cost.append(1-sum(rows[i]['llm_calls'] for i in idx)/denominator if denominator else 0.)
    return dict(room_count=len(keys),rooms={k:len(v) for k,v in grouped.items()},repeats=repeats,seed=SEED,
                success_delta_ci95=[percentile(success,.025),percentile(success,.975)],
                call_saving_ci95=[percentile(cost,.025),percentile(cost,.975)],
                note='Scene-cluster resampling sensitivity, not a replacement for the preregistered task-paired analysis.')

def diagnostic_flags(row):
    flags=[]
    if row['steps']>=50 and not row['success']:flags.append('budget_exhausted')
    validation=row.get('validation_counts',{})
    if validation.get('rejected_semantic_mismatch'):flags.append('semantic_rejection')
    if validation.get('rejected_goal_contract'):flags.append('goal_contract_rejection')
    tail=[(x['action'],x['observation']) for x in row['records'][-8:]]
    if len(tail)>=4 and any(tail[j:j+2]==tail[j+2:j+4] for j in range(len(tail)-3)):
        flags.append('repeated_two_cycle')
    return flags

def compare(reference,rows):
    assert_paired(reference,rows)
    both=[i for i,(a,b) in enumerate(zip(reference,rows)) if a['success'] and b['success']]
    common_reference=[reference[i] for i in both];common_rows=[rows[i] for i in both]
    return dict(all_tasks=paired_bootstrap(reference,rows),
                cost_decomposition=decomposition(reference,rows),
                common_success=dict(task_ids=[x['game_file'] for x in common_rows],
                    decomposition=decomposition(common_reference,common_rows),
                    paired_cost=paired_bootstrap(common_reference,common_rows) if both else {},
                    note='Outcome-conditioned diagnostic subset; never substitutes for all-task results.'),
                scene_cluster_sensitivity=room_bootstrap(reference,rows))

def analyze_suite(root):
    root=Path(root);spec,rows,metrics=read_suite(root)
    reference_name='react' if 'react' in rows else ('event' if 'event' in rows else None)
    pairs={name:compare(rows[reference_name],value) for name,value in rows.items() if name!=reference_name} if reference_name else {}
    event_pairs={name:compare(value,rows['event']) for name,value in rows.items() if name!='event'} if 'event' in rows else {}
    by_type={}
    for name,episodes in rows.items():
        groups=collections.defaultdict(list)
        for episode in episodes:groups[episode['task_type']].append(episode)
        by_type[name]={key:compute_metrics(value) for key,value in groups.items()}
    catalog=[]
    for name,episodes in rows.items():
        for i,row in enumerate(episodes):
            catalog.append(dict(condition=name,index=i,game_file=row['game_file'],task=row['task_desc'],
                task_type=row['task_type'],success=row['success'],calls=row['llm_calls'],steps=row['steps'],
                flags=diagnostic_flags(row),trigger_counts=row.get('trigger_counts',{}),
                event_counts=row.get('event_counts',{}),validation_counts=row.get('validation_counts',{})))
    matched=[]
    if 'event' in rows and 'react' in rows:
        for i,(a,b) in enumerate(zip(rows['react'],rows['event'])):
            matched.append(dict(index=i,game_file=a['game_file'],task=a['task_desc'],task_type=a['task_type'],
                react_success=a['success'],event_success=b['success'],call_difference=a['llm_calls']-b['llm_calls'],
                react_calls=a['llm_calls'],event_calls=b['llm_calls'],react_steps=a['steps'],event_steps=b['steps']))
        matched.sort(key=lambda r:(int(r['event_success'])-int(r['react_success']),r['call_difference']),reverse=True)
    result=dict(reference=reference_name,pairs_vs_reference=pairs,event_vs_each=event_pairs,
        by_task_type=by_type,case_catalog=catalog,matched_cases_ranked=matched,
        metrics=metrics,spec=spec,algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        notes=['All conditions must pass the frozen-source/manifest audit before entering this analysis.',
               'Flags are overlapping diagnostics, not automatically established root causes.',
               'Ranked explanatory cases are selected for interpretation, not random or representative samples.'])
    dest=root/'analysis';dest.mkdir(exist_ok=True)
    (dest/'extra_statistics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

def repeat_consistency(main_root,ablation_root):
    _,main,_=read_suite(Path(main_root));_,ablation,_=read_suite(Path(ablation_root))
    left={r['game_file']:r for r in main['event']};right=ablation['event']
    if not all(r['game_file'] in left for r in right):raise ValueError('Repeat subset is not inside main manifest')
    details=[]
    for row in right:
        original=left[row['game_file']]
        details.append(dict(game_file=row['game_file'],same_success=original['success']==row['success'],
            same_steps=original['steps']==row['steps'],same_calls=original['llm_calls']==row['llm_calls'],
            same_action_trace=[x['action'] for x in original['records']]==[x['action'] for x in row['records']],
            same_model_outputs=[x['raw_output'] for x in original['records'] if x['llm_called']]==[x['raw_output'] for x in row['records'] if x['llm_called']],
            main_success=original['success'],repeat_success=row['success']))
    n=len(details)
    return dict(n=n,details=details,agreement={key:sum(r[key] for r in details)/n for key in ['same_success','same_steps','same_calls','same_action_trace','same_model_outputs']})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite-dir',required=True)
    parser.add_argument('--repeat-main');parser.add_argument('--repeat-ablation')
    args=parser.parse_args();result=analyze_suite(args.suite_dir)
    if args.repeat_main and args.repeat_ablation:
        repeat=repeat_consistency(args.repeat_main,args.repeat_ablation)
        Path(args.suite_dir,'analysis','repeat_consistency.json').write_text(json.dumps(repeat,indent=2),encoding='utf-8')
    print('Audited enrichment:',args.suite_dir,'reference=',result['reference'])

if __name__=='__main__':main()
