"""Read-only verification of final source, real results, viewer and documents.

The optional test run writes its normal Python caches. No inference or data
download is performed. Visual quality still requires the recorded page review.
"""
from __future__ import annotations
import argparse,hashlib,json,math,platform,subprocess,sys,zipfile
from html.parser import HTMLParser
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report.build_artifacts import audit_all
from report.trace_review import extract as extract_qualitative,validate_reviewed_cases
from metrics import compute_metrics


def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def local(name):return Path(name.replace('\\','/'))


def verify_policy():
    protocol=json.loads(Path('configs/protocol_frozen_v5.json').read_text(encoding='utf-8'))
    for group in ('source_hashes','artifact_hashes'):
        for name,expected in protocol[group].items():
            if sha(local(name))!=expected:raise ValueError('Frozen source/config changed: '+name)
    return dict(policy_files=len(protocol['source_hashes']),frozen_artifacts=len(protocol['artifact_hashes']))


class Payload(HTMLParser):
    def __init__(self):super().__init__();self.active=False;self.parts=[];self.found=0
    def handle_starttag(self,tag,attrs):
        if tag=='script' and dict(attrs).get('id')=='payload':self.active=True;self.found+=1
    def handle_endtag(self,tag):
        if tag=='script':self.active=False
    def handle_data(self,value):
        if self.active:self.parts.append(value)


def equivalent(a,b):
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equivalent(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return isinstance(b,(float,int)) and math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)
    return a==b


def verify_browser(path,bundle,allow_development=False):
    parser=Payload();parser.feed(Path(path).read_text(encoding='utf-8'))
    if parser.found!=1:raise ValueError('Viewer payload missing or duplicated')
    data=json.loads(''.join(parser.parts))
    if data['development'] and not allow_development:raise ValueError('Development viewer cannot be delivered as final')
    if len(data['suites'])!=len(bundle):raise ValueError('Viewer scope mismatch')
    for item,(label,(root,spec,rows,metrics)) in zip(data['suites'],bundle.items()):
        if item['rows']!=rows or item['spec']!=spec or not equivalent(item['metrics'],metrics):
            raise ValueError('Viewer differs from real audited traces: '+label)
        if item['suite_sha256']!=sha(root/'suite_metadata.json'):raise ValueError('Viewer provenance mismatch')
        expected_development=bool(data['development'] or label=='sensitivity')
        if item['development']!=expected_development:raise ValueError('Viewer development label missing')
    return dict(suites=len(bundle),episodes=sum(len(v) for _,_,rows,_ in bundle.values() for v in rows.values()))


def verify_documents():
    root=Path('delivery');qa=json.loads((root/'qa_manifest.json').read_text(encoding='utf-8'))
    for extension in ['docx','pdf']:
        if qa[extension+'_sha256']!=sha(root/('实验报告.'+extension)):raise ValueError('Reviewed document hash mismatch: '+extension)
    n=qa['page_count']
    if n<1 or qa['pages_checked']!=list(range(1,n+1)) or not qa['all_pages_visually_inspected']:
        raise ValueError('Final page review is incomplete')
    manifest=json.loads((root/'report_build_manifest.json').read_text(encoding='utf-8'))
    if manifest['frozen_protocol_sha256']!=sha('configs/protocol_frozen_v5.json'):raise ValueError('Report protocol stale')
    if manifest['reviewed_cases_sha256']!=sha('docs/reviewed_case_notes.json') or manifest['data_fingerprints_sha256']!=sha('docs/data_fingerprints.json'):
        raise ValueError('Report reviewed case/data inputs changed')
    for name,expected in manifest['figure_sha256'].items():
        if sha(Path('report/figures/final')/(name+'.png'))!=expected:raise ValueError('Report plot changed: '+name)
    for label,expected in manifest['input_statistics_sha256'].items():
        folder={'seen':'final_seen','unseen':'final_unseen','ablation':'final_ablation','sensitivity':'sensitivity_dev'}[label]
        if expected!=sha(Path('results')/folder/'analysis/extra_statistics.json'):raise ValueError('Report statistics stale')
    with zipfile.ZipFile(root/'实验报告.docx') as archive:
        xml=archive.read('word/document.xml').decode('utf-8')
        if '<m:oMath' not in xml:raise ValueError('Editable report equations missing')
        embedded={hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist() if name.startswith('word/media/')}
        if set(manifest['figure_sha256'].values())!=embedded:raise ValueError('DOCX does not embed the verified result figures')
    return dict(pages=n,docx_sha256=qa['docx_sha256'],pdf_sha256=qa['pdf_sha256'])


def verify_runtime():
    protocol=json.loads(Path('configs/protocol_frozen_v5.json').read_text(encoding='utf-8'))
    runtime=json.loads(Path('results/final_runtime.json').read_text(encoding='utf-8'))
    if runtime['model']['digest']!=protocol['model']['digest'] or runtime['loaded_model']['digest']!=protocol['model']['digest']:
        raise ValueError('Final model digest differs from frozen weights')
    if runtime['server']['version']!=protocol['model_server']['version'] or runtime['loaded_model']['size_vram']<=0:
        raise ValueError('Final model service or GPU state mismatch')
    return dict(model_digest=runtime['model']['digest'],server_version=runtime['server']['version'],gpu_allocated_bytes=runtime['loaded_model']['size_vram'])


def verify_demos():
    protocol=json.loads(Path('configs/protocol_frozen_v5.json').read_text(encoding='utf-8'))
    demo=json.loads(Path('configs/manifests/demo.json').read_text(encoding='utf-8'));found={}
    for strategy in ['event','react']:
        runs=[]
        for root in sorted(Path('results').glob('demo_'+strategy+'_*')):
            file=root/f'summary_{strategy}_openai.json'
            if not file.exists():continue
            summary=json.loads(file.read_text(encoding='utf-8'))
            rows=[json.loads(line) for line in (root/f'trace_{strategy}_openai.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
            identity=json.loads((root/'run_metadata.json').read_text(encoding='utf-8'))['identity']
            if not summary['complete'] or summary['backend']!='openai' or summary['model']!=protocol['model']['name']:
                raise ValueError('Invalid real demo identity')
            if [r['game_file'] for r in rows]!=demo['game_files'] or any(r.get('error') for r in rows):raise ValueError('Demo scope/error mismatch')
            if identity['source_hashes']!=protocol['source_hashes'] or identity['manifest_sha256']!=sha('configs/manifests/demo.json'):
                raise ValueError('Demo source/manifest changed')
            metrics=compute_metrics(rows)
            if metrics['llm_calls_total']!=summary['llm_calls_total'] or not all(r['llm_calls']>=sum(t['llm_called'] for t in r['records']) for r in rows):raise ValueError('Demo counts mismatch')
            runs.append(dict(directory=str(root),successes=metrics['successes'],calls=metrics['llm_calls_total'],episodes=metrics['episodes']))
        if not runs or not any(r['successes']==r['episodes'] for r in runs):raise ValueError('Successful real demo still needed: '+strategy)
        found[strategy]=runs
    return found


def verify_original_tests():
    original=Path('../alfworld_agent_lab.zip');bundled=Path('docs/original_classroom_template.zip');verified={}
    if original.exists() and bundled.exists() and sha(original)!=sha(bundled):raise ValueError('Classroom template copy differs')
    if not original.exists():original=bundled
    with zipfile.ZipFile(original) as archive:
        for name in archive.namelist():
            if '/tests/' not in name or not name.endswith('.py'):continue
            path=name[name.index('tests/'):]
            digest=hashlib.sha256(archive.read(name)).hexdigest()
            if sha(path)!=digest:raise ValueError('Original teacher test modified: '+path)
            verified[path]=digest
    if len(verified)!=2:raise ValueError('Original classroom test scope unexpected')
    return dict(original_zip_sha256=sha(original),test_files=verified)


def main():
    p=argparse.ArgumentParser();p.add_argument('--record',action='store_true',help='Also run tests and save actual verification evidence')
    a=p.parse_args();policy=verify_policy();bundle=audit_all()
    validate_reviewed_cases(json.loads(Path('docs/reviewed_case_notes.json').read_text(encoding='utf-8')),{label:rows for label,(_,_,rows,_) in bundle.items()})
    for root,_,rows,_ in bundle.values():
        evidence=json.loads((root/'analysis/qualitative_evidence.json').read_text(encoding='utf-8'))
        if any(not equivalent(evidence.get(k),v) for k,v in extract_qualitative(rows).items()):raise ValueError('Qualitative evidence differs from raw traces')
    result=dict(policy=policy,browser=verify_browser('delivery/结果浏览器.html',bundle),documents=verify_documents(),runtime=verify_runtime(),
        original_tests=verify_original_tests(),demos=verify_demos(),python=platform.python_version(),
        postprocessing_sha256={p.as_posix():sha(p) for p in sorted(Path('report').iterdir()) if p.suffix in ('.py','.html')},
        tests_sha256={p.as_posix():sha(p) for p in sorted(Path('tests').glob('*.py'))})
    if result['browser']['episodes']!=546:raise ValueError('Final experiment scope must be 546 real episodes')
    if a.record:
        command=[sys.executable,'-m','pytest','tests/','-q']
        test=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace')
        result['tests']=dict(command=command,exit_code=test.returncode,stdout=test.stdout,stderr=test.stderr)
        if test.returncode:raise RuntimeError('Final tests failed: '+test.stdout+test.stderr)
        Path('results/final_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('tests_sha256','postprocessing_sha256','original_tests')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
