"""Refit from recorded official train episodes in an isolated temporary working directory."""
from io import StringIO
from contextlib import chdir, redirect_stdout
import hashlib
import json
from pathlib import Path
import tempfile

from revision.learn import fit
from revision.policy import score_tree

PROJECT=Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def teaching_example(model, original, trace):
    # First held-out positive with a nonzero model risk and a next-action incompatibility.
    rows=(json.loads(line) for line in (original/"training/examples.jsonl").read_text(encoding="utf8").splitlines())
    row=next((r for r in rows if r["role"]=="test" and r["label"]==1 and r["label_reason"]=="next_inadmissible"
              and score_tree(model,r["features"])>=.25),None)
    if row is None:
        return
    with trace.open(encoding="utf8") as handle:
        episode=next(e for e in map(json.loads,handle) if e["game_file"]==row["game"])
    i=row["step"]-1
    chain=episode["records"][i:i+3]
    print(f"看一条留出样本　{episode['task_desc']}")
    print(f"第 {row['step']} 步执行前，树给出的近期故障风险为 {score_tree(model,row['features']):.0%}。")
    for rec in chain:
        if "inadmissible" in rec["hard"]:
            print(f"第 {rec['step']} 步原计划 {rec['cached_action']} 当时不可执行，实际改为 {rec['action']}。")
            break
        observation=". ".join(rec["observation"].split(". ")[:2]).rstrip(".")+"."
        print(f"第 {rec['step']} 步　{rec['action']}　{observation}")


def check():
    original=PROJECT/"revision"
    trace=original/"runs/collected_v6/train/collect/trace.jsonl"
    with tempfile.TemporaryDirectory(prefix="alfworld-cpu-refit-") as work:
        replica=Path(work)/"revision"
        manifests=replica/"manifests"
        manifests.mkdir(parents=True)
        (manifests/"train.json").write_bytes((original/"manifests/train.json").read_bytes())
        with chdir(work), redirect_stdout(StringIO()):
            fit(trace)
        result=json.loads((replica/"trigger.json").read_text(encoding="utf8"))
        expected=json.loads((original/"trigger.json").read_text(encoding="utf8"))
        if result!=expected:
            raise ValueError("重训得到的树或阈值与已保存的模型不同，请核对 Python 和训练依赖的版本。")
        for f in ("partitions.json","metrics.json","logistic.json"):
            a=json.loads((replica/"training"/f).read_text(encoding="utf8"))
            b=json.loads((original/"training"/f).read_text(encoding="utf8"))
            if f=="logistic.json":
                import numpy as np
                equal=a["features"]==b["features"] and all(np.allclose(a[k],b[k],rtol=1e-8,atol=1e-10)
                        for k in ("mean","scale","coefficient","intercept"))
            elif f=="metrics.json":
                equal=all(a["parts"][s][k]==b["parts"][s][k] for s in ("fit","cal","test")
                          for k in ("eligible","observed","positives","games","label_reasons"))
                equal=equal and all(abs(a["parts"]["test"]["weighted"][m][k]-b["parts"]["test"]["weighted"][m][k])<1e-8
                          for m in ("tree","logistic") for k in ("brier","ap"))
            else:
                equal=(a==b)
            if not equal:
                raise ValueError("重训核验存在差异，请查看 "+f)
        metrics=json.loads((replica/"training/metrics.json").read_text(encoding="utf8"))
        test=metrics["parts"]["test"]
        print("使用已保存的 102 局官方训练轨迹，新增大模型调用 0 次。")
        print("按整局分组后，66 局拟合，18 局标定阈值，18 局独立检查。")
        print(f"留出组有标签的决策 {test['observed']} 个，其中近期故障 {test['positives']} 个。")
        for key,name in (("tree","浅层决策树"),("logistic","逻辑回归")):
            m=test["weighted"][key]
            print(f"{name}　平均精确率 AP {m['ap']:.3f}　Brier 分数 {m['brier']:.3f}")
        print("树的分支、风险阈值、整局分组及留出成绩均与保存结果一致。")
        teaching_example(result,original,trace)
        print("训练输入 SHA256　"+sha(trace))
        return result

if __name__=="__main__":
    check()
