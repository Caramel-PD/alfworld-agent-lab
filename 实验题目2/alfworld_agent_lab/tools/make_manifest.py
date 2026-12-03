"""Create disjoint, stratified public benchmark task lists (offline only)."""
from pathlib import Path
import sys,json,random,collections
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_base import AlfworldEnv

def main():
    root=Path('configs/manifests'); root.mkdir(parents=True,exist_ok=True)
    rng=random.Random(20261118)
    for split,labels in [('eval_in_distribution',[('dev',2),('seen_test',10)]),('eval_out_of_distribution',[('unseen_test',5)])]:
        env=AlfworldEnv(split=split,max_games=None)
        groups=collections.defaultdict(list)
        for game in env.game_files: groups[env._infer_task_type(game)].append(game)
        print(split,{k:len(v) for k,v in groups.items()})
        for values in groups.values():rng.shuffle(values)
        for label,n in labels:
            if any(len(v)<n for v in groups.values()): raise ValueError(f'Insufficient games for {label}')
            games=[]
            for kind in sorted(groups):
                games.extend(groups[kind][:n]); del groups[kind][:n]
            rng.shuffle(games)
            data=dict(name=label,split=split,sampling_seed=20261118,per_type=n,game_files=games,
                      task_counts=dict(collections.Counter(env._infer_task_type(x) for x in games)))
            (root/f'{label}.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
            print(label,len(games))
        env.close()
    a=json.loads((root/'dev.json').read_text()); b=json.loads((root/'seen_test.json').read_text())
    assert not set(a['game_files'])&set(b['game_files'])

if __name__=='__main__':main()
