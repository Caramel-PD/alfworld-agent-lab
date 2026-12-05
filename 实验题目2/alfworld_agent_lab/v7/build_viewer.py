"""Build the single-file offline result viewer for v7 (no server, no model, opens in any browser).

Usage: python -m v7.build_viewer      -> delivery/v7_结果浏览器.html
Tabs: 1 results and hypotheses, 2 side-by-side step replay, 3 what the trigger learned.
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "v7" / "runs" / "formal"
OUT = ROOT / "delivery" / "v7_结果浏览器.html"
NAMES = {
    "react": "逐步（ReAct）", "fixed3": "标准固定 k=3", "fixed5": "标准固定 k=5",
    "fixedx2": "固定 k=2 + 执行器", "fixedx3": "固定 k=3 + 执行器", "fixedx5": "固定 k=5 + 执行器",
    "fixedx8": "固定 k=8 + 执行器", "rule": "手写规则触发", "random_economy": "随机触发 15%",
    "random_balanced": "随机触发 30%", "random_safe": "随机触发 45%", "learn_economy": "学习触发 省钱档",
    "learn_balanced": "学习触发 均衡档", "learn_safe": "学习触发 稳妥档",
}
REPLAY = ["react", "fixed3", "rule", "random_balanced", "learn_economy", "learn_balanced", "learn_safe"]
STEP_KEYS = ["step", "phase", "action", "observation", "llm_called", "trigger", "origin", "risk", "note",
             "cached_action", "blocked", "latency"]


def load_seen():
    eps = {}
    for t in sorted(RUNS.glob("seen_s*/*/trace.jsonl")):
        if t.parent.name not in REPLAY:
            continue
        for line in t.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            g = e["game_file"].split("json_2.1.1/")[-1]
            slim = dict(success=e["success"], calls=e["llm_calls"], steps=e["steps"],
                        latency=round(e["llm_latency_total"], 1),
                        records=[{k: r.get(k) for k in STEP_KEYS} for r in e["records"]])
            for r in slim["records"]:
                r["observation"] = r["observation"][:400]
                if r["risk"] is not None:
                    r["risk"] = round(r["risk"], 3)
                r["latency"] = round(r["latency"] or 0, 2)
            eps.setdefault(g, dict(task=e["task_desc"], type=e["task_type"], runs={}))["runs"][t.parent.name] = slim
    return eps


def main():
    res = json.loads((ROOT / "v7/analysis/results.json").read_text())
    metrics = json.loads((ROOT / "v7/training/metrics.json").read_text())
    voc = json.loads((ROOT / "v7/analysis/voc.json").read_text())
    coefs = (ROOT / "v7/training/logistic_coefs.txt").read_text().splitlines()[:12]
    png = base64.b64encode((ROOT / "v7/analysis/tradeoff.png").read_bytes()).decode()
    prompt = {}
    for d in sorted((ROOT / "v7/runs/prompt/prompt").iterdir()):
        eps = [json.loads(l) for l in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        prompt[d.name.split("@")[-1]] = dict(wins=sum(e["success"] for e in eps), n=len(eps),
                                             calls=round(sum(e["llm_calls"] for e in eps) / len(eps), 1))
    data = dict(names=NAMES, seen=res["seen"], unseen=res["unseen"], hyp=res["hypotheses_seen"],
                hyp_unseen=res["hypotheses_unseen"], ablation=res["ablation"], ablation_paired=res["ablation_paired"],
                triggers=res["triggers_seen"], h3=metrics["H3"], models=metrics["models"],
                train=dict(rows=metrics["rows"], games=metrics["games"], positive=metrics["positive_rate"],
                           by_phase=metrics["positive_by_phase"], gates=metrics["gates"]),
                voc=voc, coefs=coefs, prompt=prompt, episodes=load_seen(), replay=REPLAY)
    html = TEMPLATE.replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":"))).replace("%PNG%", png)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), {len(data['episodes'])} games")


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ALFWorld 事件触发推理 v7 结果浏览器</title>
<style>
:root{--ink:#1d2330;--mute:#667085;--line:#e4e7ec;--bg:#f7f8fa;--call:#d92d20;--reuse:#98a2b3;--ok:#067647;--bad:#b42318;--acc:#1849a9}
*{box-sizing:border-box}body{margin:0;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:var(--ink);background:var(--bg)}
header{background:#fff;border-bottom:1px solid var(--line);padding:14px 24px;position:sticky;top:0;z-index:5}
h1{font-size:19px;margin:0 0 8px}nav button{font:inherit;border:1px solid var(--line);background:#fff;padding:6px 14px;border-radius:6px;margin-right:6px;cursor:pointer}
nav button.on{background:var(--acc);color:#fff;border-color:var(--acc)}main{max-width:1200px;margin:0 auto;padding:20px 24px}
section{display:none}section.on{display:block}.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:16px 20px;margin-bottom:16px}
h2{font-size:17px;margin:0 0 10px}h3{font-size:15px;margin:14px 0 6px}p{margin:6px 0}.mute{color:var(--mute);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{background:#f2f4f7;font-weight:600}tr.hl td{background:#eef4ff}.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}select{font:inherit;padding:4px 6px;max-width:100%}
.ctrl{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px}.ctrl button{font:inherit;padding:5px 14px;border-radius:6px;border:1px solid var(--line);background:#fff;cursor:pointer}
.lane h3{margin:0 0 4px}.dots{display:flex;flex-wrap:wrap;gap:3px;margin:6px 0 10px}.dot{width:14px;height:14px;border-radius:50%;border:2px solid var(--reuse);cursor:pointer}
.dot.c{background:var(--call);border-color:var(--call)}.dot.cur{outline:2px solid var(--ink);outline-offset:1px}.dot.future{opacity:.25}
.step{border:1px solid var(--line);border-radius:6px;padding:10px 12px;background:#fcfcfd;min-height:150px;font-size:14px}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;margin-right:6px}.tag.c{background:#fee4e2;color:var(--call)}.tag.r{background:#f2f4f7;color:#475467}
code{background:#f2f4f7;padding:1px 5px;border-radius:4px;font-size:13px}.kv td{text-align:left}img{max-width:100%}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
</style></head><body>
<header><h1>ALFWorld 事件触发推理：什么时候值得再问一次模型</h1>
<nav><button data-t="r" class="on">① 结果与结论</button><button data-t="p">② 逐步对比回放</button><button data-t="l">③ 学习触发器学到了什么</button></nav></header>
<main>
<section id="r" class="on"></section>
<section id="p"></section>
<section id="l"></section>
</main>
<script>
const D=/*DATA*/;
const N=k=>D.names[k]||k, pct=x=>(100*x).toFixed(1)+"%", f1=x=>x.toFixed(1), f2=x=>x.toFixed(2);
const ci=c=>"["+(100*c[0]).toFixed(1)+", "+(100*c[1]).toFixed(1)+"]";
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{document.querySelectorAll("nav button,section").forEach(x=>x.classList.remove("on"));b.classList.add("on");document.getElementById(b.dataset.t).classList.add("on")});
function table(rows,cols,hl){return "<table><tr>"+cols.map(c=>"<th>"+c[0]+"</th>").join("")+"</tr>"+rows.map(r=>"<tr"+(hl&&hl(r)?' class="hl"':"")+">"+cols.map(c=>"<td>"+c[1](r)+"</td>").join("")+"</tr>").join("")+"</table>"}
const yes=b=>b?'<span class="ok">成立</span>':'<span class="bad">不成立</span>';
(function(){
const S=D.seen, H=D.hyp, main=["react","fixed3","fixed5","rule","learn_economy","learn_balanced","learn_safe"];
const row=k=>Object.assign({k},S[k]);
const cols=[["策略",r=>N(r.k)],["成功",r=>r.wins+"/"+r.n],["成功率",r=>pct(r.success)],["95% 区间",r=>ci(r.ci)],["每局调用",r=>f2(r.calls)],["每局步数",r=>f1(r.steps)],["推理耗时(s)",r=>f1(r.latency)]];
const all=Object.keys(S).map(row);
const p=D.prompt, h1=H.H1, h2=H.H2;
let html=`<div class="card"><h2>一句话结论</h2>
<p>在 128 个已见房间任务上，<b>学习触发器稳妥档</b>成功率 ${pct(S.learn_safe.success)}，与逐步策略的 ${pct(S.react.success)} 相当，每局调用从 ${f1(S.react.calls)} 次降到 ${f1(S.learn_safe.calls)} 次；<b>省钱档</b>只用 ${f1(S.learn_economy.calls)} 次调用就达到 ${pct(S.learn_economy.success)}。三档学习触发器的成功率都高于课程定义的标准固定间隔（k=3 为 ${pct(S.fixed3.success)}，k=5 为 ${pct(S.fixed5.success)}）。</p>
<p class="mute">所有策略使用同一个 Qwen2.5-7B-Instruct（bf16）、同一套提示和示例、温度 0、最多 256 个 token、每局最多 50 步。</p></div>
<div class="card"><h2>主表：逐步、固定间隔、事件触发三类对比（已见房间，128 局）</h2>${table(main.map(row),cols,r=>r.k.startsWith("learn"))}
<h3>未见房间（134 局，检验泛化）</h3>${table(Object.keys(D.unseen).map(k=>Object.assign({k},D.unseen[k])),cols,r=>r.k.startsWith("learn"))}</div>
<div class="card"><h2>成本与成功率</h2><p class="mute">横轴是每局调用次数，越靠左越省；纵轴是成功率，越靠上越好。</p><img src="data:image/png;base64,%PNG%"></div>
<div class="card"><h2>事先登记的假设检验</h2><p class="mute">假设和判据写在正式实验之前（见 改进方案2.0.md 第 5.4 节）。H1、H2 以学习触发器均衡档作为"事件触发"的代表，这是开跑前指定的。</p>
<table class="kv"><tr><th>编号</th><th>内容</th><th>结果</th><th>数据</th></tr>
<tr><td>H1</td><td>成功率接近逐步（配对差的 95% 区间下界 ≥ −5 个百分点），调用和耗时都减少一半以上</td><td>已见 ${yes(h1.holds)}；未见 ${yes(D.hyp_unseen.H1.holds)}</td><td>已见：成功率差 ${(100*h1.success.delta).toFixed(1)} 个百分点，区间 ${ci(h1.success.ci)}；调用减少 ${pct(h1.calls.reduction)}；耗时减少 ${pct(h1.latency.reduction)}</td></tr>
<tr><td>H2</td><td>成功率高于标准固定 k=3 和 k=5</td><td>${yes(h2.holds)}</td><td>对 k=3：+${(100*h2.fixed3.delta).toFixed(1)}，区间 ${ci(h2.fixed3.ci)}；对 k=5：+${(100*h2.fixed5.delta).toFixed(1)}，区间 ${ci(h2.fixed5.ci)}</td></tr>
<tr><td>H3</td><td>离线：学习触发器挑中"模型会改主意"时刻的命中率高于随机</td><td>${yes(D.h3.economy.holds&&D.h3.balanced.holds&&D.h3.safe.holds)}</td><td>15% 触发率下命中率 ${pct(D.models.logistic.economy.precision)}，随机为 ${pct(D.train.positive.test)}</td></tr>
<tr><td>H4</td><td>在线：同档学习触发的成功率高于随机触发</td><td>${yes(H.H4.holds)}</td><td>三档合并差 ${(100*H.H4.delta).toFixed(1)} 个百分点，区间 ${ci(H.H4.ci)}</td></tr>
<tr><td>H5</td><td>优于调用次数最接近的"固定 k + 执行器"</td><td>${yes(H.H5.holds)}</td><td>对 ${N(H.H5.nearest_fixed)}：${(100*H.H5.success.delta).toFixed(1)} 个百分点，区间 ${ci(H.H5.success.ci)}</td></tr>
<tr><td>H6</td><td>反事实回放：学习分数高的时刻，调用的实际价值更高</td><td>${yes(D.voc.H6_holds)}</td><td>240 个决策点中，调用改变最终成败的只有 ${["low","mid","high"].reduce((a,b)=>a+D.voc.bands[b].saved_rescued+D.voc.bands[b].lost,0)} 个</td></tr></table>
<h3>看过数据后的补充发现（探索性，不作为假设检验）</h3>
<p>· 稳妥档满足老师的性价比口径：成功率与逐步相当，调用和耗时减少一半以上，并显著高于标准固定间隔。</p>
<p>· 同档对比时，学习触发器每局比随机触发少调用 1.6–2.5 次，成功率持平。它学会了在不值得问的时候不问。</p>
<p>· 反事实回放显示，在这个环境里多问一次模型很少改变结局。这限制了任何触发时机策略能带来的成功率提升，是本实验最重要的负面结论。</p></div>
<div class="card"><h2>提示词选择（训练划分 36 局，逐步策略）</h2>
${table([["A","v6 原样示例"],["B","v6 示例 + 三条文字规则（采用）"],["C","按任务类型挑选的完整示例"]].map(x=>({v:x[0],d:x[1]})),[["版本",r=>r.v+"："+r.d],["成功",r=>p[r.v].wins+"/"+p[r.v].n],["每局调用",r=>p[r.v].calls]],r=>r.v==="B")}
<p class="mute">按事先规定选成功率最高的 B。示例比规则更好的猜想在这里没有得到支持。</p></div>
<div class="card"><h2>全部 14 个条件（已见房间）</h2>${table(all,cols,r=>r.k.startsWith("learn"))}
<p class="mute">消融：关闭触发原因提示与重复屏蔽后，学习均衡档在同一批 60 局上成功 ${D.ablation.learn_balanced_nohygiene.wins} 局（开启时 ${D.ablation.learn_balanced_same_games.wins} 局），两种通用机制没有可测的作用。</p></div>`;
document.getElementById("r").innerHTML=html;
})();
(function(){
const E=D.episodes, games=Object.keys(E).sort();
const featured=["valid_seen/pick_clean_then_place_in_recep-Fork-None-Drawer-8"];
const first=games.find(g=>g.startsWith(featured[0]))||games[0];
const opt=g=>{const e=E[g];return `<option value="${g}">${e.type.replace(/_/g," ")} | ${e.task}</option>`};
const pol=d=>D.replay.map(k=>`<option value="${k}"${k===d?" selected":""}>${N(k)}</option>`).join("");
document.getElementById("p").innerHTML=`<div class="card"><h2>同一任务，两种策略并排</h2>
<p class="mute">实心红点表示这一步调用了模型，空心灰点表示沿用已有计划，没有调用。点任意一个点可以跳到那一步。默认任务里，标准固定间隔失败，而学习触发器只调用很少几次就完成了。</p>
<div class="ctrl"><select id="pg">${games.map(opt).join("")}</select></div>
<div class="ctrl">左：<select id="pa">${pol("fixed3")}</select> 右：<select id="pb">${pol("learn_economy")}</select>
<button id="prev">上一步</button><button id="next">下一步</button><button id="end">看结局</button><span id="pos" class="mute"></span></div>
<div class="grid"><div class="lane" id="la"></div><div class="lane" id="lb"></div></div></div>
<div class="card"><h2>怎么读一步</h2><p>· <b>调用原因</b>：<code>initial</code> 开局；<code>plan_exhausted</code> 计划用完；<code>invalid_next</code> 计划的下一步当前不能执行；<code>scheduled</code> 由间隔、随机数或学习分数决定的检查；<code>discovery</code>、<code>subgoal_done</code> 是手写规则的事件。</p>
<p>· <b>来源</b>：<code>model</code> 是模型刚给出的动作；<code>plan</code> 是沿用上次计划；<code>search_list</code> 是按模型给的搜索清单去下一个地点；<code>auto_open</code> 是执行器自动打开关着的容器。</p>
<p>· <b>学习分数</b>：学习触发器估计的"现在问模型，它会改主意"的概率，高于该档阈值才调用。</p></div>`;
let step=0;
const $=id=>document.getElementById(id);
$("pg").value=first;
function lane(el,k){
  const e=E[$("pg").value], run=e.runs[k];
  if(!run){el.innerHTML="<p class='mute'>该策略没有这一局。</p>";return}
  const rs=run.records, i=Math.min(step,rs.length-1), r=rs[i];
  const dots=rs.map((x,j)=>`<span class="dot${x.llm_called?" c":""}${j===i?" cur":""}${j>step?" future":""}" data-j="${j}" title="第 ${x.step} 步 ${x.action}"></span>`).join("");
  const res=step>=rs.length-1?(run.success?'<span class="ok">成功</span>':'<span class="bad">失败</span>'):"进行中";
  el.innerHTML=`<h3>${N(k)}</h3><p class="mute">结局：${run.success?'<span class="ok">成功</span>':'<span class="bad">失败</span>'}，共 ${run.steps} 步，调用 ${run.calls} 次，推理 ${run.latency} 秒</p>
  <div class="dots">${dots}</div>
  <div class="step"><p>第 ${r.step} 步 / 共 ${rs.length} 步　<span class="tag ${r.llm_called?"c":"r"}">${r.llm_called?"调用模型："+r.trigger:"沿用计划"}</span>来源 <code>${r.origin}</code>${r.risk!=null?`　学习分数 ${r.risk}`:""}</p>
  <p><b>动作</b> <code>${r.action}</code></p><p><b>环境反馈</b> ${r.observation}</p>
  ${r.llm_called&&r.note?`<p class="mute">提示中的触发原因：${r.note}</p>`:""}${r.blocked&&r.blocked.length?`<p class="mute">被屏蔽的重复动作：${r.blocked.join(", ")}</p>`:""}
  <p class="mute">到这一步为止已调用 ${rs.slice(0,i+1).filter(x=>x.llm_called).length} 次　当前状态：${res}</p></div>`;
  el.querySelectorAll(".dot").forEach(d=>d.onclick=()=>{step=+d.dataset.j;draw()});
  if(location.hash==="#p"&&!window._jumped){window._jumped=1;step=8;setTimeout(draw,0)}
}
function draw(){
  const e=E[$("pg").value], ka=$("pa").value, kb=$("pb").value;
  const n=Math.max(...[ka,kb].map(k=>e.runs[k]?e.runs[k].records.length:0));
  step=Math.max(0,Math.min(step,n-1));
  lane($("la"),ka);lane($("lb"),kb);$("pos").textContent=`第 ${step+1} / ${n} 步`;
}
$("pg").onchange=()=>{step=0;draw()};$("pa").onchange=draw;$("pb").onchange=draw;
$("prev").onclick=()=>{step--;draw()};$("next").onclick=()=>{step++;draw()};$("end").onclick=()=>{step=99;draw()};
draw();
})();
(function(){
const T=D.train, M=D.models, V=D.voc.bands, TR=D.triggers;
const tier=[["省钱档","economy",0.15],["均衡档","balanced",0.30],["稳妥档","safe",0.45]];
const reasons=k=>Object.entries(TR[k].call_reasons).map(([a,b])=>`${a} ${b}`).join("，");
document.getElementById("l").innerHTML=`<div class="card"><h2>学习目标：模型会不会改主意</h2>
<p>一次调用值不值，取决于模型的回答和旧计划是否不同。如果模型照样会说"继续去柜子 3"，这次调用就是浪费。训练时在官方 train 划分上运行 240 局，每个决策点都额外问一次模型（影子调用），把它的回答和旧计划比较：意图改变记为 1，否则记为 0。部署时只用一个逻辑回归根据公开状态打分，<b>运行时判断要不要调用不调用大模型</b>。</p>
<p class="mute">样本 ${T.rows.fit+T.rows.cal+T.rows.test} 个决策点，按整局划分：拟合 ${T.games.fit} 局，定阈值 ${T.games.cal} 局，留出检验 ${T.games.test} 局。留出集正样本比例 ${pct(T.positive.test)}；搜索阶段 ${pct(T.by_phase.search)}，搬运阶段 ${pct(T.by_phase.delivery)}。</p></div>
<div class="card"><h2>留出检验（H3）：挑时刻的能力</h2>
${table(tier.map(t=>({t})),[["档位（触发率）",r=>r.t[0]+"（"+(100*r.t[2])+"%）"],["学习命中率",r=>pct(M.logistic[r.t[1]].precision)],["决策树命中率",r=>pct(M.tree[r.t[1]].precision)],["只在搬运阶段问",r=>pct(M.delivery_only[r.t[1]].precision)],["随机",r=>pct(T.positive.test)],["学习召回率",r=>pct(M.logistic[r.t[1]].recall)]])}
<p class="mute">逻辑回归 AUC ${M.logistic.auc.toFixed(3)}，决策树 ${M.tree.auc.toFixed(3)}，"只在搬运阶段问"规则 ${M.delivery_only.auc.toFixed(3)}。</p></div>
<div class="card"><h2>权重最大的特征</h2><p class="mute">正数表示更该问，负数表示更不该问。特征已标准化。</p>
<table class="kv"><tr><th>权重</th><th>特征</th></tr>${D.coefs.map(l=>{const [w,...n]=l.trim().split(/\s+/);return `<tr><td>${w}</td><td><code>${n.join(" ")}</code></td></tr>`}).join("")}</table>
<p>读法：搬运阶段、沿搜索清单走、刚看到目标时更该问；正在执行模型给的多步计划、清单还剩很多地点、刚拿起东西时不必问。</p></div>
<div class="card"><h2>正式实验中各策略的调用原因（已见房间）</h2>
${table(["rule","random_balanced","learn_economy","learn_balanced","learn_safe","fixedx5"].map(k=>({k})),[["策略",r=>N(r.k)],["每百步调用",r=>f1(TR[r.k].calls_per_100_steps)],["调用原因与次数",r=>"<span class='mute'>"+reasons(r.k)+"</span>"]])}</div>
<div class="card"><h2>反事实回放（H6）：改主意不等于有用</h2>
<p>在留出的训练局中按学习分数高、中、低各抽 80 个决策点。每个点把环境恢复到当时状态，分两路跑到结束：A 路这一步调用模型，B 路继续旧计划，之后两路都用固定 k=3 加执行器。</p>
${table(["high","mid","low"].map(b=>({b})),[["学习分数",r=>({high:"高",mid:"中",low:"低"})[r.b]],["决策点",r=>V[r.b].n],["调用救回失败",r=>V[r.b].saved_rescued],["调用反而导致失败",r=>V[r.b].lost],["平均价值 A−B",r=>V[r.b].mean_voc.toFixed(3)],["都成功时节省步数",r=>V[r.b].mean_steps_saved_when_both_win==null?"-":f2(V[r.b].mean_steps_saved_when_both_win)]])}
<p>全部 ${D.voc.points} 个点都完全复现了原轨迹。调用改变结局的点很少，而且有好有坏。学习器确实学会了预测"模型会改主意"，但在这个环境里，改主意很少改变结局。这解释了为什么在线实验中学习触发器省下了调用，成功率却没有显著高于随机触发。</p></div>`;
})();
if(location.hash){const b=document.querySelector('nav button[data-t="'+location.hash.slice(1)+'"]');if(b)b.click()}
</script></body></html>"""

if __name__ == "__main__":
    main()
