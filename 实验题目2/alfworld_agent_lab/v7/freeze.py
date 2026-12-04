"""Record a freeze point (plan section 6, steps 2 and 4): source hashes, model hash, manifests, and a zip.

Usage: python -m v7.freeze 1     # executor + prompt (before training data collection)
       python -m v7.freeze 2     # everything incl. trigger.json (before the formal experiment)
"""
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from v7.run import RUNTIME

EXTRA = {1: ["v7/manifests/train.json", "v7/manifests/prompt.json", "v7/test_v7.py"],
         2: ["v7/manifests/train.json", "v7/manifests/seen.json", "v7/manifests/unseen.json",
             "v7/manifests/ablation.json", "v7/trigger.json", "v7/learn.py", "v7/voc.py",
             "v7/training/metrics.json", "v7/training/partitions.json", "v7/test_v7.py"]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    n = int(sys.argv[1])
    files = sorted(set(RUNTIME + EXTRA[n]))
    weights = Path("../models/Qwen2.5-7B-Instruct.sha256")
    record = dict(freeze=n, when=datetime.now(timezone.utc).isoformat(),
                  files={f: digest(f) for f in files},
                  model_weights_sha256=weights.read_text().splitlines() if weights.exists() else "see server",
                  serve_sh=Path("../serve.sh").read_text() if Path("../serve.sh").exists() else "")
    if n == 2:
        f1 = json.loads(Path("v7/freeze_1.json").read_text())
        changed = [f for f, h in f1["files"].items() if f in record["files"] and record["files"][f] != h]
        record["changed_since_freeze_1"] = changed
        if any(f in RUNTIME for f in changed):
            raise SystemExit(f"Runtime changed after freeze 1: {changed}. Restart from step 3 with a new label.")
    Path(f"v7/freeze_{n}.json").write_text(json.dumps(record, indent=1) + "\n")
    with zipfile.ZipFile(f"v7/freeze_{n}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f)
    print(f"freeze {n}: {len(files)} files recorded")


if __name__ == "__main__":
    main()
