"""Use the canonical Codex DOCX renderer with a task-owned Linux LO backend.

Windows bundle has Python/Poppler but no soffice.exe. Only the PDF conversion
backend is adapted; OOXML preparation, page sizing and PNG generation remain
in the bundled render_docx.py. No user's desktop office application is used.
"""
from __future__ import annotations
import importlib.util,os,subprocess
from pathlib import Path

renderer_path=Path(os.getenv('CODEX_DOCX_RENDERER',r'C:\Users\18300\.codex\plugins\cache\openai-primary-runtime\documents\26.1116.12020\skills\documents\render_docx.py'))
spec=importlib.util.spec_from_file_location('canonical_docx_renderer',renderer_path)
renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer)

def container_convert(doc_path,user_profile,convert_tmp_dir,stem,verbose):
    source=Path(doc_path).resolve();target=Path(convert_tmp_dir).resolve()
    command=['docker','run','--rm','--mount',f'type=bind,source={source.parent},target=/input,readonly',
             '--mount',f'type=bind,source={target},target=/output']
    windows_fonts=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    if windows_fonts.exists():command.extend(['--mount',f'type=bind,source={windows_fonts},target=/usr/share/fonts/windows,readonly'])
    command.extend(['alfworld-report-renderer:ubuntu24','--convert-to','pdf','--outdir','/output','/input/'+source.name])
    process=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=180)
    log='Task-owned Linux LibreOffice conversion\n'+process.stdout+'\n'+process.stderr
    if verbose:print(log)
    pdf=target/(source.stem+'.pdf')
    if process.returncode or not pdf.exists() or pdf.stat().st_size==0:return '',log
    expected=target/(stem+'.pdf')
    if pdf!=expected:pdf.replace(expected)
    return str(expected),log

renderer.convert_to_pdf=container_convert
if __name__=='__main__':renderer.main()
