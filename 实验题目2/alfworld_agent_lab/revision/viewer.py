"""Build the revised offline viewer, retaining the course viewer's navigation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from revision.analyze import analyze, read_games, summary, NAMES, ROOT

LABELS={"initial":"第一次规划","empty":"计划或路线已走完","inadmissible":"下一动作当前无法执行",
        "previous_rejection":"上步动作被拒绝","discovery":"看到目标或灯","contract":"候选动作违反任务约束",
        "stale_route":"找到目标后旧路线失效","effect_mismatch":"反馈和预期不同","no_progress":"循环或停滞",
        "reuse":"继续执行","interval":"固定间隔已到","each_step":"逐步策略","learned_risk":"风险门槛触发"}

def build(dev=False):
    suites=[]
    if dev:
        data={"dev":{p:read_games("dev",p,"pilot2") for p in ("react","rule")}}
        if (ROOT/"runs/dev_model_v6/dev/learn_balanced/COMPLETE.json").exists():
            data["dev"]["learn_balanced"]=read_games("dev","learn_balanced","dev_model_v6")
    else:
        data=analyze()
    for split,rows in data.items():
        metrics={}
        for k,es in rows.items():
            m=summary(es)
            metrics[k]=dict(successes=m["wins"],episodes=m["n"],success_rate=m["mean"]["success"],llm_calls_avg=m["mean"]["calls"],
                            steps_avg=m["mean"]["steps"],latency_avg_per_episode=m["mean"]["inference"])
        evidence={k:hashlib.sha256(json.dumps(es,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest() for k,es in rows.items()}
        sig=hashlib.sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest()
        label={"dev":"开发集","seen":"已见房间","unseen":"新抽取的未见房间","ablation":"同任务消融与执行器对照"}[split]
        suites.append(dict(label=label,rows=rows,metrics=metrics,suite_sha256=sig,development=dev))
    model=ROOT/"trigger.json"
    payload=dict(gates=json.loads(model.read_text())["gates"] if model.exists() else {},development=dev,suites=suites)
    template=Path("report/browser_template.html").read_text(encoding="utf8")
    template=re.sub(r"^const LABELS=.*?;$","const LABELS="+json.dumps(NAMES,ensure_ascii=False)+";",template,flags=re.M)
    template=re.sub(r"^const TRIGGERS=.*?;$","const TRIGGERS="+json.dumps(LABELS,ensure_ascii=False)+";",template,flags=re.M)
    template=template.replace("keys.includes('event')?'event'","keys.includes('rule')?'rule'")
    template=template.replace("套件元数据 SHA256","本页轨迹摘要索引 SHA256").replace("function renderTrace(","function renderBaseTrace(")
    template=template.replace("function renderStep()", (ROOT/"view_fields.js").read_text(encoding="utf8")+"\nfunction renderStep()")
    template=template.replace("按当前逐步或固定调度重新调用模型。","本步调度原因　'+(TRIGGERS[rec.trigger] || rec.trigger)+'")
    template=template.replace("没有触发事件，继续剩余计划。","继续执行缓存动作。")
    template=template.replace("ALFWorld 实验结果与逐步轨迹","ALFWorld 搜索与重规划实验")
    path=Path("delivery")/("新版开发集演示.html" if dev else "新版结果浏览器.html")
    encoded=json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace("\u2028","\\u2028").replace("\u2029","\\u2029")
    path.write_text(template.replace("@@PAYLOAD@@",encoded),encoding="utf8")
    print(path,path.stat().st_size)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dev",action="store_true")
    build(p.parse_args().dev)
