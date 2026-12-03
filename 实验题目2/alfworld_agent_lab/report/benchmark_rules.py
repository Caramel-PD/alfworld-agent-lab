"""Measure CPU rule cost while exactly replaying public development trajectories.

No model is constructed or called. Timed parts exclude environment stepping,
JSON loading, replay reconstruction and model latency. Each context is measured
with repeated batches; p95 is across context medians, not a confidence interval.
"""
from __future__ import annotations
import argparse,hashlib,json,platform,statistics,sys,timeit
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_base import AlfworldEnv
from agent_loop import Agent
from memory import ObservationMemory
from strategies.base import AgentState
from strategies.event_triggered import EventTriggeredStrategy
from tools.analyze_results import read_suite,percentile
from run_experiment import source_hashes


def benchmark(suite,output,iterations=300,batches=5):
    _,rows,_=read_suite(Path(suite));episodes=rows['event']
    env=AlfworldEnv(game_files=[r['game_file'] for r in episodes]);rule=EventTriggeredStrategy()
    agent=Agent(env,None,rule);times=[];contexts=[]
    def measure(fn):
        fn()  # One untimed warmup per context.
        return statistics.median(timeit.repeat(fn,number=iterations,repeat=batches))/iterations*1e6
    try:
        for episode in episodes:
            if not env.reset_next() or env.task_desc!=episode['task_desc']:raise ValueError('Replay task mismatch')
            state=AgentState(task_desc=env.task_desc,last_observation=env.obs,memory=ObservationMemory(env.task_desc))
            state.memory.observe('',env.obs,env.admissible_commands)
            for record in episode['records']:
                state.allowed_actions=agent._candidate_actions(state)
                before=state.plan_idx
                decision=rule.decide(state,env);state.plan_idx=before
                if decision.call_llm!=record['llm_called'] or decision.events!=record.get('events',[]):
                    raise ValueError('Reconstructed scheduling state does not match original trace')
                def schedule():
                    result=rule.decide(state,env);state.plan_idx=before;return result
                scheduler_us=measure(schedule)
                candidate_us=measure(lambda:agent._candidate_actions(state))
                times.append(dict(scheduler_us=scheduler_us,candidate_filter_us=candidate_us))
                contexts.append(dict(task=episode['game_file'],step=record['step'],**times[-1]))
                obs,done,won=env.step(record['action'])
                if obs!=record['observation']:raise ValueError('Replay observation differs from recorded public feedback')
                if record['llm_called']:rule.on_llm_result(state,record['thought'],record['requested_action'])
                state.plan=list(record['plan_remaining']);state.plan_idx=0;state.plan_version=record['plan_version']
                state.last_repair=record['validation'] if record['validation'].startswith('rejected_') else ''
                state.memory.observe(record['action'],obs,env.admissible_commands)
                rule.on_step_result(state,record['action'],obs)
            if won!=episode['success']:raise ValueError('Replay final success differs')
    finally:env.close()
    result=dict(scope='Development public states replayed with identical observations and decisions; no LLM calls',
        episodes=len(episodes),public_states=len(times),iterations=iterations,batches=batches,
        python=platform.python_version(),platform=platform.platform(),source_hashes=source_hashes(),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        summary={k:dict(median_us=statistics.median([v[k] for v in times]),p95_context_median_us=percentile([v[k] for v in times],.95),max_context_median_us=max(v[k] for v in times)) for k in times[0]},
        notes=['CPU kernel microbenchmark; does not measure the entire agent overhead.',
               'Batch timing includes Python function and plan-index restoration overhead.',
               'Context p95 is descriptive, not a statistical confidence interval.'],contexts=contexts)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k in ('episodes','public_states','summary')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',default='results/dev_comparison_v5');p.add_argument('--output',default='results/rule_benchmark.json');p.add_argument('--iterations',type=int,default=300);p.add_argument('--batches',type=int,default=5)
    a=p.parse_args();benchmark(a.suite,a.output,a.iterations,a.batches)
