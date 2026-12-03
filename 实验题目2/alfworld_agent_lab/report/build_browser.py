"""Make a portable offline trace viewer from complete audited real suites."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_results import read_suite


def build(roots,output,development=False):
    suites=[]
    for label,root in roots:
        spec,rows,metrics=read_suite(Path(root))
        suites.append(dict(label=label,spec=spec,rows=rows,metrics=metrics,
            development=development or Path(root).name=='sensitivity_dev',
            suite_sha256=hashlib.sha256((Path(root)/'suite_metadata.json').read_bytes()).hexdigest()))
    payload=dict(development=development,suites=suites)
    # Escaping '<' also prevents user/model text from ending the data script.
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    template=Path(__file__).with_name('browser_template.html').read_text(encoding='utf-8')
    if template.count('@@PAYLOAD@@')!=1:raise ValueError('Template data marker is not unique')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(template.replace('@@PAYLOAD@@',data),encoding='utf-8')
    print('Offline audited viewer:',output,'bytes=',output.stat().st_size)


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',action='append',required=True,help='LABEL=PATH')
    p.add_argument('--output',default='delivery/结果浏览器.html');p.add_argument('--development',action='store_true')
    a=p.parse_args();build([v.split('=',1) for v in a.suite],a.output,a.development)


if __name__=='__main__':main()
