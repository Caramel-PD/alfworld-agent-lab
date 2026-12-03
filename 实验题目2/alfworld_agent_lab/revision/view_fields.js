const SOURCES = {model:'本步请求模型',plan:'计划里的下一步',local_open:'执行器打开容器',search_list:'模型排好的搜索地点',empty:'缓存为空'};
function renderTrace(target,row,key,n) {
  renderBaseTrace(target,row,key,n);
  const r=row.records[n-1];
  if (!r) return;
  field(target,'本步动作来源',SOURCES[r.origin] || r.origin);
  field(target,'行动前的候选',r.cached_action || '尚无候选动作');
  if (r.risk != null) {
    const gate=DATA.gates[key.slice(6)];
    field(target,'浅层树判断', '估计风险 '+(100*r.risk).toFixed(1)+'%　阈值 '+(100*gate.threshold).toFixed(1)+'%\n相等时按固定散列选择 '+(100*gate.tie_fraction).toFixed(1)+'%');
  }
  field(target,'搜索清单剩余地点',(r.search_remaining||[]).join(' → ') || '空');
  field(target,'预期反馈与实测',r.expected+'　'+(r.effect_ok?'相符':'有偏差'));
  const d=node('details');
  d.append(node('summary','查看决策前的特征和缓存'));
  field(d,'当时可见的特征',JSON.stringify(r.features,null,2));
  field(d,'采取动作前的普通计划',(r.plan_before||[]).join('\n') || '空');
  field(d,'采取动作前的搜索清单',(r.route_before||[]).join(' → ') || '空');
  target.append(d);
}
