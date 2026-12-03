"""Scientific figures from audited results. No inferred or placeholder results."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from tools.analyze_results import read_suite

FONT=Path('C:/Windows/Fonts/msyh.ttc')
if FONT.exists():font_manager.fontManager.addfont(str(FONT))
FAMILY=font_manager.FontProperties(fname=str(FONT)).get_name() if FONT.exists() else 'Noto Sans CJK SC'
plt.rcParams.update({'font.family':FAMILY,'font.size':14,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'svg.fonttype':'none','figure.dpi':120})
COLORS={'react':'#536273','fixed_k3':'#899aa9','fixed_k5':'#b0bbc4','naive_event':'#c49849','event':'#177c78'}
LABELS={'react':'逐步\n重规划','fixed_k3':'固定\nk=3','fixed_k5':'固定\nk=5','naive_event':'朴素\n事件','event':'增强\n事件',
    'without_target_discovery':'移除\n目标发现','without_no_progress':'移除\n无进展','without_plan_contract':'移除\n计划契约'}
TASKS={'pick_and_place_simple':'普通放置','pick_two_obj_and_place':'双物品放置','pick_clean_then_place_in_recep':'清洁后放置',
       'pick_heat_then_place_in_recep':'加热后放置','pick_cool_then_place_in_recep':'冷却后放置','look_at_obj_in_light':'灯下观察'}
ORDER=['react','fixed_k3','fixed_k5','naive_event','event']

def save(fig,target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target.with_suffix('.png'),dpi=260,bbox_inches='tight',facecolor='white')
    fig.savefig(target.with_suffix('.svg'),bbox_inches='tight',facecolor='white');plt.close(fig)

def architecture(dest):
    fig,ax=plt.subplots(figsize=(10.4,4.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    nodes={'memory':(.04,.69,'公开观察记忆\n位置、持物、处理状态'),
           'scheduler':(.37,.69,'低开销调度器\n逐步 / 固定 / 事件'),
           'llm':(.70,.69,'同一语言模型\n受约束的短计划'),
           'environment':(.04,.12,'官方 ALFWorld\n执行动作并判定成功'),
           'guard':(.37,.12,'共享执行器\n语义与目标契约守卫'),
           'plan':(.70,.12,'剩余计划缓冲\n刷新时替换旧计划')}
    for key,(x,y,label) in nodes.items():
        ax.add_patch(FancyBboxPatch((x,y),.26,.18,boxstyle='round,pad=.007,rounding_size=.01',
            facecolor='#edf6f4' if key=='scheduler' else 'white',edgecolor='#73838c',linewidth=1.05))
        ax.text(x+.13,y+.09,label,ha='center',va='center',fontsize=14)
    def arrow(a,b,label='',pos=None):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color='#38525a',linewidth=1.1))
        if label:ax.text(*(pos or ((a[0]+b[0])/2,(a[1]+b[1])/2)),label,fontsize=11,ha='center',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=1))
    arrow((.30,.78),(.36,.78))
    arrow((.64,.78),(.69,.78),'触发',(.665,.92))
    arrow((.83,.68),(.83,.31),'生成新计划',(.88,.50))
    arrow((.69,.21),(.64,.21))
    arrow((.36,.21),(.31,.21))
    arrow((.17,.31),(.17,.68),'观察与\n合法动作',(.17,.50))
    ax.plot([.50,.50,.75],[.68,.47,.31],color='#177c78',linewidth=1.1)
    ax.add_patch(FancyArrowPatch((.72,.33),(.755,.305),arrowstyle='-|>',mutation_scale=13,color='#177c78'))
    ax.text(.55,.49,'不触发：沿用计划',ha='left',va='bottom',fontsize=11,color='#13635f')
    fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
    save(fig,Path(dest)/'method')

def summary_plot(metrics,dest,title):
    names=[n for n in ORDER if n in metrics]+[n for n in metrics if n not in ORDER]
    values=[metrics[n] for n in names];labels=[LABELS.get(n,n) for n in names]
    colors=[COLORS.get(n,'#9eacae') for n in names]
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.2),layout='constrained')
    y=[m['success_rate']*100 for m in values]
    error=[[max(0,y[i]-m['success_rate_ci95'][0]*100) for i,m in enumerate(values)],
           [max(0,m['success_rate_ci95'][1]*100-y[i]) for i,m in enumerate(values)]]
    axes[0].bar(labels,y,color=colors,yerr=error,capsize=4,width=.65)
    for i,m in enumerate(values):axes[0].text(i,m['success_rate_ci95'][1]*100+3,f"{m['successes']}/{m['episodes']}",ha='center',fontsize=11)
    axes[0].set(ylim=(0,113),ylabel='成功率（%）',title='（a）任务成功率与 95% 区间')
    bars=axes[1].bar(labels,[m['llm_calls_avg'] for m in values],color=colors,width=.65)
    axes[1].bar_label(bars,fmt='%.2f',padding=4,fontsize=11)
    axes[1].set(ylabel='每任务平均实际请求数',title='（b）模型调用成本')
    axes[1].set_ylim(0,max(m['llm_calls_avg'] for m in values)*1.22)
    for ax in axes:ax.grid(axis='y',color='#dce2e3',linewidth=.5);ax.set_axisbelow(True);ax.tick_params(axis='x',labelsize=12)
    fig.suptitle(title,fontsize=15)
    save(fig,dest)

def tradeoff_plot(metrics,dest):
    names=[n for n in ORDER if n in metrics]
    offsets={'react':(7,-18),'fixed_k3':(8,-22),'fixed_k5':(-38,10),'naive_event':(8,10),'event':(8,-22)}
    fig,ax=plt.subplots(figsize=(9.0,4.7),layout='constrained')
    for name in names:
        m=metrics[name];x=m['llm_calls_avg'];y=100*m['success_rate'];lo,hi=m['success_rate_ci95']
        ax.errorbar([x],[y],yerr=[[y-100*lo],[100*hi-y]],fmt='o',markersize=9,
            color=COLORS[name],ecolor=COLORS[name],capsize=4,elinewidth=1.1)
        ax.annotate(LABELS[name].replace('\n',''),(x,y),xytext=offsets[name],textcoords='offset points',fontsize=13)
    ax.set(xlabel='每任务平均实际模型请求次数',ylabel='任务成功率（%）',
        xlim=(min(metrics[n]['llm_calls_avg'] for n in names)*.80,max(metrics[n]['llm_calls_avg'] for n in names)*1.19),ylim=(65,100))
    ax.grid(color='#dce2e3',linewidth=.5);ax.set_axisbelow(True)
    save(fig,dest)


def resource_plot(metrics,dest):
    names=[n for n in ORDER if n in metrics];labels=[LABELS[n] for n in names];colors=[COLORS[n] for n in names]
    fig,axes=plt.subplots(1,2,figsize=(10.4,4),layout='constrained')
    for ax,key,label,scale in [(axes[0],'latency_avg_per_episode','每任务推理耗时（秒）',1),
                              (axes[1],'prompt_tokens_total','每任务输入 token（千）',1000)]:
        y=[metrics[n][key]/(metrics[n]['episodes'] if key.endswith('_total') else 1)/scale for n in names]
        bars=ax.bar(labels,y,color=colors,width=.65);ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=11)
        ax.set_ylabel(label);ax.set_ylim(0,max(y)*1.22);ax.grid(axis='y',color='#dce2e3',linewidth=.5);ax.set_axisbelow(True);ax.tick_params(axis='x',labelsize=12)
    save(fig,dest)

def type_plot(rows,dest):
    names=[n for n in ORDER if n in rows];kinds=list(TASKS)
    values=[];counts=[]
    for kind in kinds:
        group=[[r for r in rows[n] if r['task_type']==kind] for n in names]
        values.append([sum(x['success'] for x in g)/len(g) if g else 0 for g in group]);counts.append([(sum(x['success'] for x in g),len(g)) for g in group])
    fig,ax=plt.subplots(figsize=(10.2,5.0),layout='constrained')
    ax.imshow(values,cmap='YlGnBu',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(len(names)),[LABELS[n] for n in names],fontsize=12)
    ax.set_yticks(range(len(kinds)),[TASKS[k] for k in kinds],fontsize=13)
    for j,row in enumerate(counts):
        for i,(won,total) in enumerate(row):ax.text(i,j,f'{won}/{total}',ha='center',va='center',color='white' if values[j][i]>=.65 else '#1f313a',fontsize=14)
    ax.tick_params(length=0);save(fig,dest)

def trigger_plot(metrics,dest):
    counts=metrics['event']['trigger_counts']
    names=['initial_plan','plan_exhausted','T1_action_failed','T2_target_discovered','T4_no_progress','T5_not_admissible','T6_plan_contract']
    labels=['初始规划','计划用尽','失败或守卫拒绝 T1','目标发现 T2','无进展或循环 T4','物理不合法 T5','计划契约冲突 T6']
    fig,ax=plt.subplots(figsize=(10.2,4.1),layout='constrained')
    bars=ax.barh(labels,[counts.get(n,0) for n in names],color='#3b8984',height=.65)
    ax.bar_label(bars,padding=5,fontsize=12);ax.invert_yaxis();ax.set_xlabel('作为主原因触发重新规划的次数')
    ax.set_xlim(0,max([counts.get(n,0) for n in names]+[1])*1.16);ax.grid(axis='x',color='#dce2e3',linewidth=.5);ax.set_axisbelow(True)
    save(fig,dest)

def case_plot(rows,index,dest):
    fig,ax=plt.subplots(figsize=(10.2,2.9),layout='constrained')
    for y,name in [(1,'react'),(0,'event')]:
        row=rows[name][index];color=COLORS[name]
        calls=[r['step'] for r in row['records'] if r['llm_called']]
        plan=[r['step'] for r in row['records'] if not r['llm_called']]
        ax.plot([1,row['steps']],[y,y],color=color,alpha=.5,linewidth=1)
        ax.scatter(calls,[y]*len(calls),s=38,c=color,zorder=3)
        if plan:ax.scatter(plan,[y]*len(plan),s=38,facecolors='white',edgecolors=color,zorder=3)
        ax.scatter([row['steps']],[y],s=120,c=color,marker='*' if row['success'] else 'X',zorder=4)
        ax.text(51.5,y,f"{'成功' if row['success'] else '失败'}\n{row['llm_calls']} 次调用 / {row['steps']} 步",va='center',fontsize=12)
    ax.set(xlim=(0,65),ylim=(-.45,1.45),xlabel='环境执行步数')
    ax.set_yticks([0,1],['增强事件','逐步重规划']);ax.set_xticks([0,10,20,30,40,50]);ax.grid(axis='x',color='#e1e6e7',linewidth=.5)
    ax.text(.02,-.42,'实心点：请求模型    空心点：沿用计划    星形：成功    ×：未成功',transform=ax.transAxes,fontsize=11)
    save(fig,dest)

def generalization_plot(seen,unseen,dest):
    names=[n for n in ['react','fixed_k3','event'] if n in unseen]
    fig,ax=plt.subplots(figsize=(8.8,4.2),layout='constrained');width=.30
    for shift,metrics,color,label in [(-width/2,seen,'#8d9da9','seen'),(width/2,unseen,'#23847e','unseen')]:
        x=[i+shift for i in range(len(names))];y=[metrics[n]['success_rate']*100 for n in names]
        err=[[max(0,y[i]-metrics[n]['success_rate_ci95'][0]*100) for i,n in enumerate(names)],
             [max(0,metrics[n]['success_rate_ci95'][1]*100-y[i]) for i,n in enumerate(names)]]
        ax.bar(x,y,width=width,color=color,label=label,yerr=err,capsize=4)
    ax.set_xticks(range(len(names)),[LABELS[n].replace('\n',' ') for n in names]);ax.set(ylim=(0,110),ylabel='成功率（%）')
    ax.legend(frameon=False,ncol=2,loc='lower left');ax.grid(axis='y',color='#dce2e3',linewidth=.5);ax.set_axisbelow(True);save(fig,dest)

def sensitivity_plot(metrics,dest):
    keys=sorted(metrics,key=lambda k:int(k.rsplit('_',1)[1]));x=[int(k.rsplit('_',1)[1]) for k in keys]
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.6),layout='constrained')
    axes[0].plot(x,[metrics[k]['llm_calls_avg'] for k in keys],'o-',color='#177c78',markersize=8)
    axes[1].plot(x,[100*metrics[k]['success_rate'] for k in keys],'o-',color='#536273',markersize=8)
    axes[0].set_ylabel('每任务平均模型调用');axes[1].set(ylabel='成功率（%）',ylim=(0,110))
    for ax in axes:ax.set_xticks(x);ax.set_xlabel('无进展阈值（步）');ax.grid(color='#dce2e3',linewidth=.5)
    save(fig,dest)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite-dir');parser.add_argument('--dest',default='report/figures');parser.add_argument('--development',action='store_true')
    args=parser.parse_args();dest=Path(args.dest);dest.mkdir(parents=True,exist_ok=True);architecture(dest)
    if args.suite_dir:
        spec,rows,metrics=read_suite(Path(args.suite_dir))
        prefix='开发集' if args.development else '冻结评测集'
        summary_plot(metrics,dest/'main',f'{prefix}，每条件 {next(iter(metrics.values()))["episodes"]} 个任务')
        resource_plot(metrics,dest/'resources');type_plot(rows,dest/'by_type');trigger_plot(metrics,dest/'triggers')
        if 'react' in rows and 'event' in rows:
            ranked=sorted(range(len(rows['react'])),key=lambda i:(int(rows['event'][i]['success'])-int(rows['react'][i]['success']),rows['react'][i]['llm_calls']-rows['event'][i]['llm_calls']),reverse=True)
            case_plot(rows,ranked[0],dest/'case_timeline')
        (dest/'scope.json').write_text(json.dumps(dict(development=args.development,suite_dir=args.suite_dir,episodes=next(iter(metrics.values()))['episodes']),indent=2),encoding='utf-8')
    print('Figures generated:',dest)

if __name__=='__main__':main()
