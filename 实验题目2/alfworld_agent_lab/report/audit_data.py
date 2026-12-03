"""Supplemental local data fingerprints and development/heldout overlap audit.

Hashes raw bytes offline. Nothing here supplies hidden data to agent decisions.
The record is made during delivery preparation, not claimed to be a prior
registration or an official publisher checksum.
"""
from __future__ import annotations
import argparse,datetime,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.download_data import SOURCES

MANIFESTS={'dev':'dev.json','seen_test':'seen_test.json','unseen_test':'unseen_test.json','ablation':'seen_ablation.json','demo':'demo.json'}
PRIOR=['dev_v1','dev_v2','dev_v3','dev_v4','dev_comparison_v5','smoke_mock','smoke_real','verification_v4']
RECORD=Path('docs/data_fingerprints.json')


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(1024*1024):digest.update(chunk)
    return digest.hexdigest()


def collect():
    manifests={name:json.loads((Path('configs/manifests')/file).read_text(encoding='utf-8')) for name,file in MANIFESTS.items()}
    groups={name:set(m['game_files']) for name,m in manifests.items()}
    if groups['dev']&groups['seen_test']:raise ValueError('Development and seen evaluation overlap')
    if groups['ablation']-groups['seen_test']:raise ValueError('Ablation must be the committed seen subset')
    if groups['demo']-groups['dev']:raise ValueError('Demo must use development data')
    earlier={}
    for name in PRIOR:
        ids=set()
        for file in (Path('results')/name).rglob('trace*.jsonl'):
            for line in file.read_text(encoding='utf-8').splitlines():
                if not line.strip():continue
                row=json.loads(line)
                if not row.get('game_file'):raise ValueError('Prior trace lacks task provenance: '+str(file))
                ids.add(row['game_file'])
        if ids&groups['seen_test']:raise ValueError('Final seen tasks appeared in prior debugging: '+name)
        earlier[name]=sorted(ids)
    games=set.union(*groups.values());files={}
    for game in sorted(games):
        relative=game.removeprefix('/data/alfworld/')
        if relative==game or '..' in Path(relative).parts:raise ValueError('Unexpected data path')
        directory=Path('data')/Path(relative).parent
        for name in ['game.tw-pddl','initial_state.pddl','traj_data.json']:
            file=directory/name
            files[file.as_posix()]=dict(bytes=file.stat().st_size,sha256=sha(file))
    for name in ['alfred.pddl','alfred.twl2']:
        file=Path('data/logic')/name;files[file.as_posix()]=dict(bytes=file.stat().st_size,sha256=sha(file))
    archives={}
    for url in SOURCES:
        file=Path('data/downloads')/url.rsplit('/',1)[-1]
        archives[file.as_posix()]=dict(url=url,bytes=file.stat().st_size,sha256=sha(file))
    return dict(manifest_sha256={name:sha(Path('configs/manifests')/file) for name,file in MANIFESTS.items()},
        manifest_paths=MANIFESTS,
        unique_tasks=len(games),counts={name:len(ids) for name,ids in groups.items()},
        prior_debugging_ids=earlier,prior_unique_tasks=len(set.union(*(set(ids) for ids in earlier.values()))),
        prior_overlap_seen=0,files=files,download_archives=archives)


def main():
    p=argparse.ArgumentParser();p.add_argument('--record',action='store_true');a=p.parse_args()
    data=collect()
    if a.record:
        if RECORD.exists():raise FileExistsError('Fingerprint record already exists; verify it instead')
        data['recorded_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        data['scope']='Supplemental local fingerprints recorded during delivery preparation, not prior registration or publisher checksums.'
        RECORD.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    else:
        expected=json.loads(RECORD.read_text(encoding='utf-8'))
        if any(expected[key]!=value for key,value in data.items()):raise ValueError('Data fingerprints, manifests or prior task audit changed')
    print('Data integrity:',data['unique_tasks'],'distinct tasks,',len(data['files']),'runtime/source files,',len(data['download_archives']),'official download archives; prior debugging overlap = 0')


if __name__=='__main__':main()
