"""Audit all finished suites, then build analysis, figures, viewer and DOCX.

This script never starts inference, writes raw traces or changes policy files.
Use a plotting Python environment and pass the document-authoring interpreter.
Rendering and visual QA are separate explicit steps.
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_results import read_suite
from report.extra_analysis import analyze_suite,repeat_consistency
from report.build_browser import build as build_browser
from report.trace_review import extract as extract_qualitative

SUITES={'seen':('final_seen',60),'unseen':('final_unseen',30),'ablation':('final_ablation',30),'sensitivity':('sensitivity_dev',12)}


def audit_all():
    protocol=json.loads(Path('configs/protocol_frozen_v5.json').read_text(encoding='utf-8'))
    bundle={}
    for label,(folder,n) in SUITES.items():
        root=Path('results')/folder
        spec,rows,metrics=read_suite(root)
        identity=json.loads((root/'suite_metadata.json').read_text(encoding='utf-8'))['identity']
        if identity['source_hashes']!=protocol['source_hashes']:raise ValueError('Source differs from frozen protocol: '+label)
        if any(len(v)!=n for v in rows.values()):raise ValueError('Incomplete scope: '+label)
        bundle[label]=(root,spec,rows,metrics)
    return bundle


def main():
    p=argparse.ArgumentParser();p.add_argument('--document-python',required=True)
    a=p.parse_args()
    bundle=audit_all()  # No final outputs before every suite passes.
    from report import figures
    for root,_,rows,_ in bundle.values():
        subprocess.run([sys.executable,'tools/analyze_results.py','--suite-dir',str(root)],check=True)
        analyze_suite(root)
        (root/'analysis/qualitative_evidence.json').write_text(json.dumps(extract_qualitative(rows),ensure_ascii=False,indent=2),encoding='utf-8')
    repeat=repeat_consistency(bundle['seen'][0],bundle['ablation'][0])
    (bundle['ablation'][0]/'analysis/repeat_consistency.json').write_text(json.dumps(repeat,indent=2),encoding='utf-8')
    dest=Path('report/figures/final');dest.mkdir(parents=True,exist_ok=True)
    seen=bundle['seen'];unseen=bundle['unseen'];ablation=bundle['ablation'];sensitivity=bundle['sensitivity']
    figures.architecture(dest)
    figures.summary_plot(seen[3],dest/'seen_main','独立 seen 评测，每条件 60 个任务')
    figures.tradeoff_plot(seen[3],dest/'seen_tradeoff')
    figures.resource_plot(seen[3],dest/'seen_resources')
    figures.type_plot(seen[2],dest/'seen_types')
    figures.trigger_plot(seen[3],dest/'seen_triggers')
    chosen=sorted(range(60),key=lambda i:(int(seen[2]['event'][i]['success'])-int(seen[2]['react'][i]['success']),seen[2]['react'][i]['llm_calls']-seen[2]['event'][i]['llm_calls']),reverse=True)[0]
    figures.case_plot(seen[2],chosen,dest/'case_timeline')
    figures.generalization_plot(seen[3],unseen[3],dest/'generalization')
    figures.summary_plot(ablation[3],dest/'ablation','同一 30 个预先固定的任务，规则消融')
    figures.sensitivity_plot(sensitivity[3],dest/'sensitivity')
    (dest/'scope.json').write_text(json.dumps(dict(development=False,seen_episodes=60,
        suites={k:dict(directory=str(v[0]),n_per_condition=len(next(iter(v[2].values())))) for k,v in bundle.items()},
        explanatory_case_index=chosen),ensure_ascii=False,indent=2),encoding='utf-8')
    labels={'seen':'独立 seen 主实验 60 任务','unseen':'unseen 泛化 30 任务','ablation':'规则消融 30 任务','sensitivity':'开发集阈值敏感性 12 任务'}
    build_browser([(labels[k],str(v[0])) for k,v in bundle.items()],'delivery/结果浏览器.html')
    # uv's virtual-environment launcher may propagate PYTHONHOME to children.
    # The authoring runtime can be a different Python version; use its own stdlib.
    subprocess.run([a.document_python,'-E','report/build_report.py'],check=True)
    inputs=[Path('configs/protocol_frozen_v5.json')]
    inputs.extend(v[0]/'analysis/extra_statistics.json' for v in bundle.values())
    sources=[p for p in Path('report').glob('*.py')]+[Path('report/browser_template.html')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+sources}
    Path('delivery/artifact_inputs.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print('Built report, figures and offline viewer. Render and inspect every DOCX page before delivery.')


if __name__=='__main__':main()
