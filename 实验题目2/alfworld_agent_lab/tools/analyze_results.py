"""Strict, paired analysis of complete, matching, real-model suite runs."""
from __future__ import annotations
import argparse,collections,csv,json,math,random,statistics,sys,hashlib,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from metrics import compute_metrics

def percentile(values,q):
    values=sorted(values); position=(len(values)-1)*q
    lo=int(position); hi=math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)

def paired_bootstrap(reference,rows,repeats=5000):
    if [x['game_file'] for x in reference]!=[x['game_file'] for x in rows]:raise ValueError('Paired tasks/order differ')
    rng=random.Random(20261118); n=len(rows); success=[]; calls=[]
    for _ in range(repeats):
        indices=rng.choices(range(n),k=n)
        success.append(sum(int(rows[i]['success'])-int(reference[i]['success']) for i in indices)/n)
        denom=sum(reference[i]['llm_calls'] for i in indices)
        calls.append(1-sum(rows[i]['llm_calls'] for i in indices)/denom if denom else 0)
    b=sum(bool(r['success']) and not bool(t['success']) for r,t in zip(reference,rows))
    c=sum(not bool(r['success']) and bool(t['success']) for r,t in zip(reference,rows))
    discordant=b+c
    p=min(1.,2*sum(math.comb(discordant,i) for i in range(min(b,c)+1))/2**discordant) if discordant else 1.
    base=compute_metrics(reference);new=compute_metrics(rows)
    return dict(success_delta=new['success_rate']-base['success_rate'],
        success_delta_ci95=[percentile(success,.025),percentile(success,.975)],
        call_saving_fraction=1-new['llm_calls_total']/base['llm_calls_total'],
        call_saving_ci95=[percentile(calls,.025),percentile(calls,.975)],
        mcnemar_exact_p=p,reference_only_success=b,new_only_success=c,bootstrap_repeats=repeats,bootstrap_seed=20261118)

def read_suite(root):
    if not (root/'COMPLETE.json').exists():raise ValueError('Suite not marked complete')
    meta=json.loads((root/'suite_metadata.json').read_text(encoding='utf-8'))
    spec=meta['identity']['spec']; allrows={}; metrics={}
    for cond in spec['conditions']:
        directory=root/cond['name']; strategy=cond['strategy']
        summary=json.loads((directory/f'summary_{strategy}_openai.json').read_text())
        runmeta=json.loads((directory/'run_metadata.json').read_text())
        if not summary.get('complete') or summary.get('backend')!='openai':raise ValueError('Incomplete or non-real run')
        identity=runmeta['identity']
        for field in ['source_hashes','manifest_sha256']:
            if identity[field]!=meta['identity'][field]:raise ValueError('Mixed source/tasks in suite')
        if identity['temperature']!=0 or identity['max_tokens']>256:raise ValueError('Decoding protocol mismatch')
        if summary['model']!=spec.get('model','qwen2.5:7b-instruct') or identity['args']['strategy']!=strategy:raise ValueError('Model/strategy mismatch')
        for key,value in cond.get('args',{}).items():
            if str(identity['args'].get(key.replace('-','_')))!=str(value):raise ValueError('Condition parameters mismatch')
        with zipfile.ZipFile(directory/'source_snapshot.zip') as archive:
            for name,sha in identity['source_hashes'].items():
                if hashlib.sha256(archive.read(name)).hexdigest()!=sha:raise ValueError('Archived source checksum mismatch')
            manifest_bytes=archive.read(identity['args']['manifest'])
            if hashlib.sha256(manifest_bytes).hexdigest()!=identity['manifest_sha256']:raise ValueError('Archived manifest checksum mismatch')
            expected_games=json.loads(manifest_bytes)['game_files']
        rows=[json.loads(x) for x in (directory/f'trace_{strategy}_openai.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        ids=[r['game_file'] for r in rows]
        if ids!=expected_games or len(ids)!=summary['requested_n_games']:raise ValueError('Trace does not cover the frozen manifest')
        if ids!=summary['game_files'] or len(ids)!=len(set(ids)):raise ValueError('Missing/duplicate episodes')
        if any(r.get('error') for r in rows):raise ValueError('Technical errors invalidate suite')
        for row in rows:
            if row['steps']!=len(row['records']):raise ValueError('Step trace mismatch')
            if row['steps']>summary['max_steps']:raise ValueError('Step limit violation')
            if row['llm_calls']<sum(bool(x['llm_called']) for x in row['records']):raise ValueError('Under-counted model calls')
            if not row['game_file'] or not row['task_desc']:raise ValueError('Missing task provenance')
        data=compute_metrics(rows)
        for field in ['episodes','successes','llm_calls_total','latency_total']:
            if abs(data[field]-summary[field])>1e-6:raise ValueError(f'Summary mismatch: {field}')
        allrows[cond['name']]=rows;metrics[cond['name']]=data
    reference=next(iter(allrows.values()))
    for rows in allrows.values():
        if [x['game_file'] for x in rows]!=[x['game_file'] for x in reference]:raise ValueError('Unequal task sets')
    return spec,allrows,metrics

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite-dir',required=True);parser.add_argument('--plots',action='store_true')
    args=parser.parse_args();root=Path(args.suite_dir)
    spec,rows,metrics=read_suite(root);dest=root/'analysis';dest.mkdir(exist_ok=True)
    comparisons={k:paired_bootstrap(rows['react'],v) for k,v in rows.items() if k!='react'} if 'react' in rows else {}
    fields=['condition','episodes','successes','success_rate','llm_calls_avg','steps_avg','latency_avg_per_episode','rejected_action_rate','prompt_tokens_total','completion_tokens_total']
    with (dest/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for name,m in metrics.items():writer.writerow({'condition':name,**{k:m[k] for k in fields if k!='condition'}})
    with (dest/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['condition','game_file','task_type','success','steps','llm_calls','llm_latency_total']);writer.writeheader()
        for name,episodes in rows.items():
            for row in episodes:writer.writerow({'condition':name,**{k:row[k] for k in writer.fieldnames if k!='condition'}})
    lines=['# Real model strategy comparison','','| condition | n | success | 95% Wilson CI | calls | steps | inference seconds |','|---|---:|---:|---|---:|---:|---:|']
    for name,m in metrics.items():
        lo,hi=m['success_rate_ci95']
        lines.append(f"| {name} | {m['episodes']} | {m['success_rate']:.1%} | [{lo:.1%}, {hi:.1%}] | {m['llm_calls_avg']:.2f} | {m['steps_avg']:.2f} | {m['latency_avg_per_episode']:.2f} |")
    (dest/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    data=dict(metrics=metrics,paired_vs_react=comparisons,protocol=spec,
        notes=['Paired bootstrap uses the same task indices for both methods.','McNemar p values are exploratory, unadjusted; do not overstate significance.','Latency excludes separately recorded warmup. Prompt caching can affect latency; calls and tokens are also reported.'])
    (dest/'statistics.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    cases={name:[dict(game_file=r['game_file'],task=r['task_desc'],steps=r['steps'],calls=r['llm_calls'],
                    validation_counts=r.get('validation_counts',{}),tail=r['records'][-6:]) for r in episodes if not r['success']]
           for name,episodes in rows.items()}
    (dest/'failures.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
        names=list(metrics); values=[metrics[n] for n in names]; colors=['#516a89','#8e9cae','#b4bfcd','#d4a859','#217c78'][:len(names)]
        fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
        y=[m['success_rate']*100 for m in values]
        err=[[y[i]-values[i]['success_rate_ci95'][0]*100 for i in range(len(y))],[values[i]['success_rate_ci95'][1]*100-y[i] for i in range(len(y))]]
        axes[0].bar(names,y,color=colors,yerr=err,capsize=3);axes[0].set_ylim(0,105);axes[0].set_ylabel('Success rate (%)')
        for ax,key,label in [(axes[1],'llm_calls_avg','Model calls per task'),(axes[2],'latency_avg_per_episode','Inference seconds per task')]:
            ax.bar(names,[m[key] for m in values],color=colors);ax.set_ylabel(label)
        for ax in axes:ax.tick_params(axis='x',rotation=30)
        fig.savefig(dest/'main_comparison.png',dpi=240);fig.savefig(dest/'main_comparison.svg');plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4.2),layout='constrained')
        for name,m,color in zip(names,values,colors):
            ax.scatter(m['llm_calls_avg'],100*m['success_rate'],s=70,c=color,label=name)
            ax.annotate(name,(m['llm_calls_avg'],100*m['success_rate']),xytext=(5,5),textcoords='offset points')
        ax.set(xlabel='Model calls per task (lower is better)',ylabel='Success rate (%)',ylim=(0,105));fig.savefig(dest/'cost_success.png',dpi=240);plt.close(fig)
    print('\n'.join(lines))
    print('Validated paired suite:',root)

if __name__=='__main__':main()
