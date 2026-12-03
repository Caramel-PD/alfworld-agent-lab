#!/usr/bin/env python3
"""Reproducible experiment runner: immutable task list, provenance and resume."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, time
from pathlib import Path
from dataclasses import asdict
from agent_base import AlfworldEnv
from agent_loop import Agent
from llm import LLMClient,ScriptLLMClient
from metrics import compute_metrics
from strategies import build_strategy
from tools.archive_run import archive_run

def source_hashes():
    files=[*Path('.').glob('*.py'),*Path('strategies').glob('*.py'),*Path('prompts').glob('*.txt'),*Path('tools').glob('*.py')]
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--strategy',choices=['react','fixed','event','naive_event'],default='event')
    p.add_argument('--k',type=int,default=3); p.add_argument('--no-progress-limit',type=int,default=6)
    p.add_argument('--disable-events',default='')
    p.add_argument('--backend',choices=['openai','mock'],default='mock')
    p.add_argument('--base-url',default=os.getenv('LLM_BASE_URL','http://localhost:11434/v1'))
    p.add_argument('--api-key',default=os.getenv('LLM_API_KEY','ollama'))
    p.add_argument('--model',default='qwen2.5:7b-instruct'); p.add_argument('--config',default='configs/base_config.yaml')
    p.add_argument('--split',default='eval_in_distribution'); p.add_argument('--n-games',type=int,default=10)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--out-dir',default='results')
    p.add_argument('--manifest'); p.add_argument('--resume',action='store_true'); p.add_argument('--verbose',action='store_true')
    args=p.parse_args()
    manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8')) if args.manifest else None
    split=manifest['split'] if manifest else args.split
    games=manifest['game_files'] if manifest else None
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    safe_args={k:v for k,v in vars(args).items() if k not in ('api_key','resume','verbose')}
    identity=dict(args=safe_args,split=split,source_hashes=source_hashes(),
        config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest() if args.manifest else None,
        temperature=0,max_tokens=256,model_seed=42,protocol='schema-public-memory-v2')
    meta_path=out/'run_metadata.json'
    if meta_path.exists():
        if not args.resume: raise FileExistsError('Results already exist: use a new directory or --resume')
        old=json.loads(meta_path.read_text(encoding='utf-8'))
        if old['identity']!=identity: raise ValueError('Resume refused: source/config/tasks/model changed')
    else:
        meta_path.write_text(json.dumps(dict(identity=identity,started_at=time.time(),python=platform.python_version()),indent=2),encoding='utf-8')
    archive_run(json.loads(meta_path.read_text(encoding='utf-8')),out/'source_snapshot.zip')
    llm=ScriptLLMClient() if args.backend=='mock' else LLMClient(args.base_url,args.api_key,args.model)
    strategy=build_strategy(args.strategy,k=args.k,no_progress_limit=args.no_progress_limit,
                            disable=filter(None,args.disable_events.split(',')))
    env=AlfworldEnv(args.config,split=split,max_games=args.n_games,seed=args.seed,game_files=games)
    agent=Agent(env,llm,strategy,verbose=args.verbose)
    trace_path=out/f'trace_{args.strategy}_{args.backend}.jsonl'
    rows=[]
    if trace_path.exists():
        for line in trace_path.read_text(encoding='utf-8').splitlines():
            if line.strip(): rows.append(json.loads(line))
        ids=[x['game_file'] for x in rows]
        if len(ids)!=len(set(ids)) or ids!=env.game_files[:len(ids)]: raise ValueError('Invalid resume episode order')
        if any(x.get('error') for x in rows): raise ValueError('Technical error episode requires explicit investigation before resuming')
    completed={x['game_file'] for x in rows}
    try:
        with trace_path.open('a',encoding='utf-8') as f:
            while env.reset_next():
                if env.game_file in completed: continue
                start=time.perf_counter(); result=agent.run_episode(); row=asdict(result)
                row['wall_seconds']=time.perf_counter()-start
                row['latency']=result.llm_latency_total
                rows.append(row); f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
                print(f"[{len(rows)}/{env.num_games}] {result.task_type} success={result.success} steps={result.steps} calls={result.llm_calls} latency={result.llm_latency_total:.1f}s error={result.error}",flush=True)
                if result.error: raise RuntimeError(result.error)
    finally: env.close()
    summary=compute_metrics(rows)
    summary.update(strategy=args.strategy,backend=args.backend,model=args.model if args.backend=='openai' else 'mock',
                   k=args.k if args.strategy=='fixed' else None,seed=args.seed,split=split,
                   requested_n_games=len(env.game_files),config=args.config,max_steps=env.max_steps,
                   game_files=env.game_files,llm_stats_this_process=llm.stats(),complete=len(rows)==len(env.game_files))
    (out/f'summary_{args.strategy}_{args.backend}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
