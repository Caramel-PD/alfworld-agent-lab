"""Build and independently CRC/SHA-verify a portable course submission."""
import hashlib
import json
from pathlib import Path
import zipfile
from revision.analyze import analyze
from revision.run import digest

ROOT=Path(__file__).resolve().parents[1]
PREFIX="ALFWorld课程作业"
INNER=PREFIX+"/实验题目2/alfworld_agent_lab/"
OLD=ROOT/"delivery/ALFWorld课程作业_源码与实验证据.zip"
NEW=ROOT/"delivery/ALFWorld新版课程作业.zip"

def package():
    analyze()
    review=json.loads((ROOT/"revision/qa/review.json").read_text(encoding="utf8"))
    for name in ("新版实验报告.docx","新版实验报告.pdf","新版结果浏览器.html"):
        if review["sha256"][name]!=digest(ROOT/"delivery"/name):
            raise ValueError(f"Reviewed output differs: {name}")
    if review["pages"]!=list(range(1,review["page_count"]+1)):
        raise ValueError("Incomplete page review")
    extracted_manifest=ROOT.parents[1]/"SUBMISSION_MANIFEST.json"
    if OLD.exists():
        originals=OLD.with_suffix(".zip.sha256").read_text(encoding="utf-8-sig").split()[0]
        assert digest(OLD)==originals
    elif not extracted_manifest.is_file():
        raise FileNotFoundError("Missing verified baseline archive or extracted submission manifest")
    extra={INNER+"launch.ps1":ROOT/"launch.ps1",INNER+"README.md":ROOT/"README.md"}
    for name in ("一键启动实验.cmd","打开实验代码.cmd","start-lab.ps1","先读我.md"):
        extra[PREFIX+"/"+name]=ROOT.parents[1]/name
    for p in (ROOT/"revision").rglob("*"):
        rel=p.relative_to(ROOT)
        if not p.is_file() or any(s in ("__pycache__",".pytest_cache","qa") for s in rel.parts) or p.suffix==".pyc":
            continue
        if "runs" in rel.parts and rel.parts[2].startswith("demo_"):
            continue
        extra[INNER+rel.as_posix()]=p
    extra[INNER+"revision/qa/review.json"]=ROOT/"revision/qa/review.json"
    for p in (ROOT/"delivery").glob("新版*"):
        if p.is_file():
            extra[INNER+"delivery/"+p.name]=p
    keys={}
    def write(out,name,data):
        if name in keys or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(name)
        out.writestr(name,data)
        keys[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    index=PREFIX+"/SUBMISSION_MANIFEST.json"
    tmp=NEW.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as out:
        if OLD.exists():
            with zipfile.ZipFile(OLD) as old:
                for name in old.namelist():
                    if name not in extra and name!=index:
                        write(out,name,old.read(name))
        else:
            # An extracted submission contains all the files; no nested copy of the older ZIP is needed.
            previous=json.loads(extracted_manifest.read_text(encoding="utf-8-sig"))
            source_root=ROOT.parents[1].resolve()
            for name,entry in previous.items():
                if name in extra or name==index:
                    continue
                if not name.startswith(PREFIX+"/"):
                    raise ValueError("Unexpected submission prefix: "+name)
                source=(source_root/name[len(PREFIX)+1:]).resolve()
                if not source.is_relative_to(source_root) or not source.is_file():
                    raise ValueError("Invalid archive source: "+name)
                payload=source.read_bytes()
                if len(payload)!=entry["bytes"] or hashlib.sha256(payload).hexdigest()!=entry["sha256"]:
                    raise ValueError("Extracted baseline file differs: "+name)
                write(out,name,payload)
        for name,file in sorted(extra.items()):
            write(out,name,file.read_bytes())
        out.writestr(index,json.dumps(keys,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist())==len(keys)+1
        for name,entry in keys.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==entry["sha256"]
    tmp.replace(NEW)
    NEW.with_suffix(".zip.sha256").write_text(digest(NEW)+"  "+NEW.name+"\n",encoding="utf8")
    print(NEW,len(keys),NEW.stat().st_size)
if __name__=="__main__":
    package()
