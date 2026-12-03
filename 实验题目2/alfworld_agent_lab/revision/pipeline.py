"""Serial host entry point for a resumable training, freeze, and evaluation."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from revision.run import RUNTIME, atomic, digest

ROOT=Path(__file__).resolve().parents[1]
FORMAL="formal_v6"
TRAIN="collected_v6"

def complete(label,split,policy):
    out=Path("revision/runs")/label/split/policy
    return out/"COMPLETE.json"

def call(split,policies,label,volume=None):
    cmd=["docker","compose","run","--rm","-T","--name","alfworld-revision-worker"]
    if volume:
        cmd.extend(["-v",volume+":/data/alfworld"])
    subprocess.run([*cmd,"lab","python","-u","-m","revision.run","--split",split,
                    "--policies",*policies,"--label",label],check=True,cwd=ROOT)

def freeze(path,files,note):
    hashes={Path(f).as_posix():digest(f) for f in files}
    if path.exists():
        if json.loads(path.read_text())["sha256"]!=hashes:
            raise RuntimeError(f"Frozen input changed: {path}")
    else:
        with zipfile.ZipFile(path.with_suffix(".zip"),"w",compression=zipfile.ZIP_DEFLATED) as z:
            for f in hashes:
                z.write(f,f)
        atomic(path,dict(when=datetime.now(timezone.utc).isoformat(),purpose=note,sha256=hashes,
                         snapshot_sha256=digest(path.with_suffix(".zip"))))

def validate_manifests():
    ids={k:set(json.loads(Path(f"revision/manifests/{k}.json").read_text())["game_files"])
         for k in ("train","dev","seen","unseen","ablation","demo")}
    assert {k:len(v) for k,v in ids.items()}==dict(train=102,dev=12,seen=60,unseen=30,ablation=30,demo=1)
    for i,k in enumerate(("train","dev","seen","unseen")):
        for j in ("train","dev","seen","unseen")[i+1:]:
            assert ids[k].isdisjoint(ids[j])
    assert ids["ablation"]<=ids["seen"] and ids["demo"]<=ids["dev"]
    prior={json.loads(line)["game_file"] for f in Path("results").rglob("trace_*_openai.jsonl")
           for line in f.read_text(encoding="utf8").splitlines() if line.strip()}
    assert not ids["unseen"] & prior, "Fresh unseen set overlaps old model runs"

def pipeline(volume,pilot):
    import os
    os.chdir(ROOT)
    validate_manifests()
    design=json.loads(Path("revision/design.json").read_text())
    # Require a complete paired developmental check before committing the runtime.
    for policy in ("rule","react"):
        marker=complete(pilot,"dev",policy)
        if not marker.exists():
            raise RuntimeError("Developmental comparison pending: "+str(marker))
    freeze(Path("revision/pretrain_freeze.json"),[*RUNTIME,"revision/learn.py",*sorted(Path("revision/manifests").glob("*.json"))],
           "Collected policy and supervised learning design before starting training")
    call("train",["collect"],TRAIN,volume)
    trace=complete(TRAIN,"train","collect").parent/"trace.jsonl"
    from revision.learn import fit
    fit(trace)
    call("dev",["learn_balanced"],"dev_model_v6",volume)
    files=[*RUNTIME,"revision/trigger.json","revision/pretrain_freeze.json","revision/learn.py",
           "revision/training/partitions.json","revision/training/metrics.json","revision/pipeline.py",
           *sorted(Path("revision/manifests").glob("*.json"))]
    freeze(Path("revision/formal_freeze.json"),files,"All policies, model, gates and test games fixed before formal rollouts")
    for split in ("seen","unseen","ablation"):
        call(split,design["formal"][split],FORMAL,volume)
    # Counterfactual audit runs only after all latency measurements have finished.
    cmd=["docker","compose","run","--rm","-T","--name","alfworld-revision-replay"]
    if volume:
        cmd.extend(["-v",volume+":/data/alfworld"])
    subprocess.run([*cmd,"lab","python","-u","-m","revision.branches"],check=True,cwd=ROOT)
    from revision.viewer import build
    from revision.figures import figures
    build()
    figures()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--volume",help="Optional prepopulated Docker volume for the same official dataset")
    p.add_argument("--pilot",default="pilot2")
    args=p.parse_args()
    pipeline(args.volume,args.pilot)
