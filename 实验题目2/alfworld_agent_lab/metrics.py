"""Recompute metrics from episode data; technical errors remain explicit."""
from collections import Counter,defaultdict
from dataclasses import asdict,is_dataclass
import math

def compute_metrics(results):
    rows=[asdict(r) if is_dataclass(r) else r for r in results]
    n=len(rows)
    if not n:return {"episodes":0}
    successes=sum(bool(x['success']) for x in rows); p=successes/n; z=1.95996398454
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    by=defaultdict(lambda:{"n":0,"successes":0}); triggers=Counter(); events=Counter(); validations=Counter()
    for x in rows:
        by[x['task_type']]['n']+=1; by[x['task_type']]['successes']+=bool(x['success'])
        triggers.update(x.get('trigger_counts',{})); events.update(x.get('event_counts',{})); validations.update(x.get('validation_counts',{}))
    calls=sum(x['llm_calls'] for x in rows); steps=sum(x['steps'] for x in rows)
    latency=sum(x.get('llm_latency_total',x.get('latency',0)) for x in rows)
    return dict(episodes=n,successes=successes,success_rate=p,success_rate_ci95=[center-half,center+half],
        technical_errors=sum(bool(x.get('error')) for x in rows),
        llm_calls_total=calls,llm_calls_avg=calls/n,steps_avg=steps/n,
        latency_total=latency,latency_avg_per_episode=latency/n,
        prompt_tokens_total=sum(x.get('prompt_tokens',0) for x in rows),
        completion_tokens_total=sum(x.get('completion_tokens',0) for x in rows),
        trigger_counts=dict(triggers),event_counts=dict(events),validation_counts=dict(validations),
        rejected_action_rate=sum(v for k,v in validations.items() if k.startswith('rejected_'))/steps if steps else 0,
        by_task_type={k:{**v,'success_rate':v['successes']/v['n']} for k,v in sorted(by.items())})
