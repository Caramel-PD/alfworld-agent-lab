"""Package only reviewable source and evidence, never local models or keys."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report.build_artifacts import audit_all

PROJECT=Path(__file__).resolve().parents[1]
PREFIX=Path('ALFWorld课程作业')


def selected_files():
    # Explicit roots prevent local environments, downloaded data and model keys
    # from entering the archive even if hidden files are added later.
    files=[p for p in PROJECT.iterdir() if p.is_file() and (p.suffix in ('.py','.md','.txt','.yaml','.ps1') or p.name in ('Dockerfile','.dockerignore','.gitignore'))]
    for folder in ['configs','prompts','strategies','tools','tests','docs','report','delivery']:
        for p in (PROJECT/folder).rglob('*'):
            if not p.is_file():continue
            rel=p.relative_to(PROJECT)
            if any(x in ('__pycache__','.pytest_cache','qa') for x in rel.parts):continue
            if (p.suffix.lower() in ('.pyc','.zip') and rel.as_posix()!='docs/original_classroom_template.zip') or p.name.endswith('.zip.sha256') or p.name.startswith('~$'):continue
            files.append(p)
    for folder in ['final_seen','final_unseen','final_ablation','sensitivity_dev','dev_comparison_v5','dev_v1','dev_v2','dev_v3','dev_v4','verification_v4','smoke_mock','smoke_real']:
        if (PROJECT/'results'/folder).exists():files.extend(p for p in (PROJECT/'results'/folder).rglob('*') if p.is_file())
    for p in (PROJECT/'results').glob('demo_*'):
        if p.is_dir():files.extend(f for f in p.rglob('*') if f.is_file())
    for name in ['rule_benchmark.json','final_pipeline.log','final_verification.json','final_runtime.json']:
        p=PROJECT/'results'/name
        if p.exists():files.append(p)
    return sorted(set(files))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='delivery/ALFWorld课程作业_源码与实验证据.zip');a=p.parse_args()
    from report.verify_delivery import verify_policy
    verify_policy()
    audit_all()
    required=['实验报告.docx','实验报告.pdf','结果浏览器.html','验收说明.md','qa_manifest.json']
    for name in required:
        if not (PROJECT/'delivery'/name).is_file():raise ValueError('Missing final deliverable: '+name)
    qa=json.loads((PROJECT/'delivery/qa_manifest.json').read_text(encoding='utf-8'))
    report=PROJECT/'delivery/实验报告.docx'
    if not qa.get('all_pages_visually_inspected') or qa['docx_sha256']!=hashlib.sha256(report.read_bytes()).hexdigest():
        raise ValueError('Final DOCX visual review is missing or stale')
    if qa.get('pdf_sha256')!=hashlib.sha256((PROJECT/'delivery/实验报告.pdf').read_bytes()).hexdigest():
        raise ValueError('Final PDF differs from the visually reviewed render')
    if qa.get('pages_checked')!=list(range(1,qa.get('page_count',0)+1)) or qa.get('page_count',0)<1:
        raise ValueError('Visual review does not cover every final report page')
    verification=json.loads((PROJECT/'results/final_verification.json').read_text(encoding='utf-8'))
    if verification['tests']['exit_code']!=0 or verification['documents']['docx_sha256']!=qa['docx_sha256']:
        raise ValueError('Final verification is missing, failed or stale')
    for group in ('tests_sha256','postprocessing_sha256'):
        for name,expected in verification[group].items():
            if hashlib.sha256((PROJECT/Path(name)).read_bytes()).hexdigest()!=expected:raise ValueError('Verified code changed: '+name)
    output=(PROJECT/a.output).resolve()
    if output.parent!=PROJECT/'delivery' or output.suffix.lower()!='.zip':raise ValueError('Package must be a ZIP in project delivery directory')
    entries={}
    for f in selected_files():entries[PREFIX/'实验题目2'/'alfworld_agent_lab'/f.relative_to(PROJECT)]=f
    for name in ['一键启动实验.cmd','打开实验代码.cmd','start-lab.ps1','先读我.md']:
        f=PROJECT.parent.parent/name
        if not f.is_file():raise ValueError('Missing portable entry point: '+name)
        entries[PREFIX/name]=f
    for f in PROJECT.parent.glob('*.docx'):
        if not f.name.startswith('~$'):entries[PREFIX/'实验题目2'/f.name]=f
    original=PROJECT.parent/'alfworld_agent_lab.zip'
    if not original.is_file():raise ValueError('Original classroom template missing')
    entries[PREFIX/'实验题目2'/original.name]=original
    manifest={}
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,f in sorted(entries.items()):
            if any(part in ('models','data','.venv','.git','.playwright-cli') for part in name.parts) or f.name in ('.env','id_ed25519','id_rsa'):
                raise ValueError('Forbidden private/runtime path: '+str(name))
            payload=f.read_bytes();archive.writestr(name.as_posix(),payload)
            manifest[name.as_posix()]=dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
        archive.writestr((PREFIX/'SUBMISSION_MANIFEST.json').as_posix(),json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:raise ValueError('ZIP CRC check failed')
        for name,info in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=info['sha256']:raise ValueError('Archive byte verification failed')
    digest=hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(digest+'  '+output.name+'\n',encoding='utf-8')
    print(json.dumps(dict(archive=str(output),files=len(manifest),bytes=output.stat().st_size,sha256=digest),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
