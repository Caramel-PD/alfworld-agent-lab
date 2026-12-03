"""Serial resumable real-model experiment suite. No parallel inference queues."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,time,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_experiment import source_hashes
from llm import LLMClient
import os

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--suite',required=True)
    args=parser.parse_args(); suite_path=Path(args.suite)
    spec=json.loads(suite_path.read_text(encoding='utf-8'))
    out=Path(spec['out_dir']); out.mkdir(parents=True,exist_ok=True)
    initial=source_hashes(); manifest_sha=hashlib.sha256(Path(spec['manifest']).read_bytes()).hexdigest()
    identity=dict(source_hashes=initial,manifest_sha256=manifest_sha,spec=spec)
    meta_path=out/'suite_metadata.json'
    if meta_path.exists():
        if json.loads(meta_path.read_text())['identity']!=identity:raise ValueError('Suite resume identity mismatch')
    else:
        meta_path.write_text(json.dumps(dict(identity=identity,started_at=time.time()),indent=2),encoding='utf-8')
    # Cold model loading and warmup are explicitly outside task inference metrics.
    warm=LLMClient(base_url=os.getenv('LLM_BASE_URL','http://localhost:11434/v1'),model=spec.get('model','qwen2.5:7b-instruct'),max_tokens=4)
    reply,lat=warm.chat('Reply ready.')
    (out/'warmup.json').write_text(json.dumps(dict(reply=reply,seconds=lat,stats=warm.stats()),indent=2),encoding='utf-8')
    status=[]
    for condition in spec['conditions']:
        if source_hashes()!=initial:raise RuntimeError('Source changed during suite; refusing mixed-code evaluation')
        name=condition['name']; target=out/name; summary=target/f"summary_{condition['strategy']}_openai.json"
        if summary.exists():
            data=json.loads(summary.read_text())
            runmeta=json.loads((target/'run_metadata.json').read_text())
            if data.get('complete') and not data.get('technical_errors') and runmeta['identity']['source_hashes']==initial:
                print('Already complete:',name,flush=True); status.append(dict(name=name,complete=True));continue
        command=[sys.executable,'run_experiment.py','--backend','openai','--strategy',condition['strategy'],
            '--manifest',spec['manifest'],'--out-dir',str(target),'--resume','--model',spec.get('model','qwen2.5:7b-instruct')]
        for key,value in condition.get('args',{}).items():command.extend(['--'+key,str(value)])
        print('START',name,flush=True)
        with (out/(name+'.log')).open('a',encoding='utf-8') as log:
            proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
            for line in proc.stdout:
                log.write(line);log.flush()
                if 'success=' in line:print(name,line.strip(),flush=True)
            code=proc.wait()
        if code:raise RuntimeError(f'{name} failed with code {code}; inspect its log')
        status.append(dict(name=name,complete=True))
        (out/'progress.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    if source_hashes()!=initial:raise RuntimeError('Source changed during suite')
    (out/'COMPLETE.json').write_text(json.dumps(dict(completed_at=time.time(),conditions=status),indent=2),encoding='utf-8')
    print('Suite complete:',str(out),flush=True)

if __name__=='__main__':main()
