"""Plot observed costs and success with episode-level uncertainty."""
import json
from pathlib import Path
import numpy as np
from report.figures import plt,save
from revision.analyze import NAMES

OUT=Path("revision/analysis")

def figures():
    data=json.loads((OUT/"results.json").read_text(encoding="utf8"))
    seen=data["summaries"]["seen"]
    keys=list(seen)
    labels=["逐步","固定 3","固定 5","手写规则","学习 20%","学习 40%","学习 60%"]
    fig,ax=plt.subplots(figsize=(8.3,3.4),layout="constrained")
    y=np.arange(len(keys))
    a=np.array([seen[k]["mean"]["search_calls"] for k in keys])
    b=np.array([seen[k]["mean"]["delivery_calls"] for k in keys])
    ax.barh(y,a,color="#17675f",label="仍需找物体或灯")
    ax.barh(y,b,left=a,color="#96b6bc",label="已知位置或正在搬运")
    for i,v in enumerate(a+b):
        ax.text(v+.12,i,f"{v:.1f}",va="center",fontsize=9)
    ax.set_yticks(y,labels,fontsize=10)
    ax.set(xlabel="平均每局真实模型请求次数",xlim=(0,float(max(a+b))*1.16))
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.15)
    ax.legend(frameon=False,fontsize=9,loc="lower right")
    save(fig,OUT/"phase_cost")
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(8.3,3.2),layout="constrained")
    for split,ax,title in (("seen",ax1,"已见房间 · 60 局"),("unseen",ax2,"未见房间 · 30 局")):
        rows=data["summaries"][split]
        for i,(k,v) in enumerate(rows.items()):
            rate=100*v["mean"]["success"]
            col="#197769" if k=="rule" else "#a8622b" if k.startswith("learn") else "#486485"
            # Slightly overlapping points are numbered and listed in the source table.
            ax.plot(v["mean"]["calls"],rate,"o",color=col,ms=6)
            ax.annotate(str(keys.index(k)+1),(v["mean"]["calls"],rate),xytext=((3 if i%2 else -8),6 if i%2 else -10),
                        textcoords="offset points",fontsize=8,color=col)
        learned=[v for k,v in rows.items() if k.startswith("learn")]
        if len(learned)>1:
            ax.plot([v["mean"]["calls"] for v in learned],[100*v["mean"]["success"] for v in learned],color="#a8622b",alpha=.5,lw=1)
        ax.set(title=title,xlabel="每局模型调用",ylabel="成功率（%）")
        rates=[100*v["mean"]["success"] for v in rows.values()]
        ax.set_ylim(max(0,min(rates)-8),min(103,max(rates)+6))
        ax.grid(alpha=.2)
    save(fig,OUT/"tradeoff")

if __name__=="__main__":
    figures()
