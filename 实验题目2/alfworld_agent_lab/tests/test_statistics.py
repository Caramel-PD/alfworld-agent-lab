"""Deterministic statistics and manifest/snapshot audit regressions."""
import sys,json,hashlib,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from metrics import compute_metrics
from tools.analyze_results import paired_bootstrap,read_suite

def episode(i,success=True,calls=2):
    return dict(game_file=f'game_{i}',task_type='t',task_desc='test task',success=success,steps=2,llm_calls=calls,
                llm_latency_total=1.,records=[dict(llm_called=True),dict(llm_called=True)])

def test_paired_bootstrap_has_known_effect_and_is_reproducible():
    baseline=[episode(i,False,4) for i in range(10)]
    new=[episode(i,True,2) for i in range(10)]
    a=paired_bootstrap(baseline,new,100)
    assert a==paired_bootstrap(baseline,new,100)
    assert a['success_delta_ci95']==[1.,1.] and a['call_saving_ci95']==[.5,.5]
    assert a['mcnemar_exact_p']<.01
    with pytest.raises(ValueError):paired_bootstrap(baseline,list(reversed(new)),100)

def build_suite(tmp):
    root=tmp/'suite';run=root/'react';run.mkdir(parents=True)
    rows=[episode(i) for i in range(2)]
    raw_manifest=json.dumps(dict(game_files=[x['game_file'] for x in rows])).encode()
    manifest_sha=hashlib.sha256(raw_manifest).hexdigest()
    source=b'unit test fixture, not experiment data'
    hashes={'agent_loop.py':hashlib.sha256(source).hexdigest()}
    spec=dict(model='unit-test-model',conditions=[dict(name='react',strategy='react')])
    (root/'suite_metadata.json').write_text(json.dumps(dict(identity=dict(spec=spec,source_hashes=hashes,manifest_sha256=manifest_sha))))
    (root/'COMPLETE.json').write_text('{}')
    identity=dict(source_hashes=hashes,manifest_sha256=manifest_sha,temperature=0,max_tokens=256,
                  args=dict(strategy='react',manifest='manifest.json'))
    (run/'run_metadata.json').write_text(json.dumps(dict(identity=identity)))
    with zipfile.ZipFile(run/'source_snapshot.zip','w') as z:
        z.writestr('manifest.json',raw_manifest);z.writestr('agent_loop.py',source)
    (run/'trace_react_openai.jsonl').write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
    m=compute_metrics(rows);m.update(complete=True,backend='openai',model='unit-test-model',max_steps=50,
                                    requested_n_games=2,game_files=[x['game_file'] for x in rows])
    (run/'summary_react_openai.json').write_text(json.dumps(m))
    return root,run,rows

def test_audit_accepts_complete_frozen_fixture(tmp_path):
    root,_,_=build_suite(tmp_path)
    assert read_suite(root)[2]['react']['episodes']==2

def test_audit_rejects_shrunk_trace_even_if_summary_is_altered(tmp_path):
    root,run,rows=build_suite(tmp_path)
    rows=rows[:1]
    (run/'trace_react_openai.jsonl').write_text(json.dumps(rows[0])+'\n')
    p=run/'summary_react_openai.json';m=json.loads(p.read_text())
    m.update(compute_metrics(rows));m.update(requested_n_games=1,game_files=['game_0']);p.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='frozen manifest'):read_suite(root)

def test_audit_rejects_changed_archived_source(tmp_path):
    root,run,_=build_suite(tmp_path)
    with zipfile.ZipFile(run/'source_snapshot.zip','w') as z:z.writestr('agent_loop.py','changed')
    with pytest.raises(ValueError,match='checksum'):read_suite(root)

def test_audit_rejects_incomplete_suite(tmp_path):
    root,_,_=build_suite(tmp_path);(root/'COMPLETE.json').unlink()
    with pytest.raises(ValueError,match='not marked complete'):read_suite(root)
