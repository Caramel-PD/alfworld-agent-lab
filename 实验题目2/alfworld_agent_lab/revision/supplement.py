"""Real constant-risk control on the same thirty tasks and identical executor."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from revision.analyze import summary, paired, read_games, verify_configuration
from revision.run import atomic, digest
from revision.pipeline import FORMAL

root=Path(__file__).resolve().parents[1]
plan=Path("revision/supplement.json")
directory=Path("revision/runs/random40_v6/ablation/learn_balanced")

def compute():
    mark=json.loads((directory/"COMPLETE.json").read_text())
    meta=directory/"metadata.json"
    assert mark["meta_sha256"]==digest(meta)
    verify_configuration(json.loads(meta.read_text()),"learn_balanced","ablation")
    trace=directory/"trace.jsonl"
    assert mark["trace_sha256"]==digest(trace)
    ids=json.loads(Path("revision/manifests/ablation.json").read_text())["game_files"]
    es=[json.loads(x) for x in trace.read_text(encoding="utf8").splitlines()]
    assert ids==[e["game_file"] for e in es] and mark["games"]==len(ids)==30
    with zipfile.ZipFile(directory/"sources.zip") as z:
        for name,sha in json.loads(meta.read_text())["identity"]["hashes"].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==sha
            assert sha==digest(plan if name=="revision/trigger.json" else name)
    for ep in es:
        records=ep["records"]
        assert not ep["error"] and len(records)==ep["steps"]<=50
        assert ep["llm_calls"]==sum(s["attempts"] for s in records)
        assert ep["shadow_calls"]==0 and all(s["risk"] in (None,0) for s in records)
    stats={}
    for name in ("learn_balanced","rule"):
        by={e["game_file"]:e for e in read_games("seen",name)}
        stats[name+"_minus_random"]=paired([by[k] for k in ids],es)
    atomic(Path("revision/analysis/random40.json"),dict(summary=summary(es),paired=stats,
           trace_sha256=digest(trace),protocol_sha256=digest(plan)))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--volume")
    parser.add_argument("--analyze-only",action="store_true")
    args=parser.parse_args()
    if not args.analyze_only:
        primary=Path("revision/runs")/FORMAL/"ablation/fixed5_repair/COMPLETE.json"
        if not primary.is_file():
            raise RuntimeError("Complete the previously registered formal conditions first")
        cmd=["docker","compose","run","--rm","-T","--name","alfworld-revision-random40"]
        if args.volume:
            cmd.extend(["-v",args.volume+":/data/alfworld"])
        cmd.extend(["--volume",str((root/plan).resolve())+":/app/revision/trigger.json:ro",
              "lab","python","-u","-m","revision.run","--split","ablation","--policies","learn_balanced","--label","random40_v6"])
        subprocess.run(cmd,cwd=root,check=True)
    compute()
    if not args.analyze_only:
        verifier=["docker","compose","run","--rm","-T","--name","alfworld-revision-verify"]
        if args.volume:
            verifier.extend(["-v",args.volume+":/data/alfworld"])
        subprocess.run([*verifier,"lab","python","-u","-m","revision.audit_schedule"],cwd=root,check=True)
        # Verify the no-host-Python path after the timed experiments have ended.
        check=subprocess.run(["docker","compose","run","--rm","-T","--no-deps","-v",
                              "alfworld-course-refit-py311:/opt/course-refit","lab","python","-u","-m",
                              "revision.refit_container"],cwd=root,capture_output=True,encoding="utf8",errors="replace")
        Path("revision/qa").mkdir(parents=True,exist_ok=True)
        atomic(Path("revision/qa/container_cpu.json"),dict(returncode=check.returncode,
               stdout_sha256=hashlib.sha256(check.stdout.encode()).hexdigest(),
               verified=check.returncode==0 and "留出成绩均与保存结果一致" in check.stdout,
               diagnostic=check.stderr[-1500:] if check.returncode else ""))


if __name__=="__main__":
    main()
