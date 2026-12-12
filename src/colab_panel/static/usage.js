(() => {
  let root, api, loaded, version=0;
  const fields = {
    interval:["自动采样间隔（分钟）",1440],
    retain_days:["保留天数",3650],
    low_balance:["余额低于（CU）",10000000],
    high_rate:["消耗达到（CU/h）",10000000],
    hunt_minutes:["抢卡等待（分钟）",10080],
    quiet_minutes:["重复告警静默（分钟）",10080],
  };
  const fmt = t => new Date(t*1000).toLocaleString("zh-CN");
  const $ = id => document.getElementById(id);
  async function load(settings=false) {
    const token = ++version;
    try {
      const data = await api("/api/usage?account_id="+encodeURIComponent($("cuAccount").value));
      if (token!==version) return;
      if (settings) {
        for (const field of Object.keys(fields)) $("usage-"+field).value = data.preferences[field];
        $("usageBark").checked = data.preferences.bark;
        loaded = data.preferences;
        $("usageSave").disabled = false;
      }
      const points = data.points;
      const chart = $("cuChart");
      chart.replaceChildren();
      if (!points.length) chart.textContent = "暂无采样。可从总览刷新采样或开启自动采样。";
      else {
        const peak = Math.max(1,...points.map(p=>p.balance));
        const span = points.at(-1).at - points[0].at || 1;
        let path = "", markers = "";
        points.forEach((p,i)=>{
          const x=10+780*(p.at-points[0].at)/span, y=130-115*p.balance/peak;
          path += (i && !p.gap && !p.refill ? "L":"M")+x+" "+y+" ";
          markers += `<circle cx="${x}" cy="${y}" r="${p.refill?5:2.5}" fill="${p.refill?"var(--keepalive)":"var(--accent)"}"><title>${fmt(p.at)} · ${p.balance} CU · ${p.rate} CU/h</title></circle>`;
        });
        chart.innerHTML = `<div class="cu-line"><strong>最近余额 ${points.at(-1).balance.toFixed(2)} CU</strong>
          <span>已观测下降 ${data.spent} CU · 余额增加 ${data.refills} 次 · 缺测 ${data.gaps} 段</span></div>
          <svg viewBox="0 0 800 140" role="img" aria-label="采样余额变化"><path d="${path}" fill="none" stroke="var(--accent)" stroke-width="2"/>${markers}</svg>
          <div class="cu-line muted"><span>${fmt(points[0].at)}</span><span>${fmt(points.at(-1).at)}</span></div>
          <p class="muted">最近 ${points.length} 次采样 · 本地时间。断点不计入下降量，橙点表示充值或余额增加。数值仅反映账号余额变化。</p>`;
      }
      $("inbox").replaceChildren(...data.inbox.map(note=>{
        const li = document.createElement("li");
        li.textContent = (note.read?"已读":"未读")+" · "+fmt(note.at)+" · "+note.text;
        return li;
      }));
      if (!data.inbox.length) $("inbox").textContent="暂无提醒";
    } catch (e) { if (token===version) $("usageResult").textContent=e.message; }
  }
  function render(container,state,request) {
    api = request;
    if (root!==container) {
      root=container;
      root.innerHTML = `<div class="card-head"><h2>计算单元余额</h2><select id="cuAccount" aria-label="用量账号" class="select-sm"></select><button id="usageReload" class="btn btn-secondary">刷新记录</button></div>
        <div id="cuChart"></div><div class="card-head"><h2>站内通知</h2><button class="btn btn-ghost" id="usageRead">全部已读</button></div><ul id="inbox"></ul>
        <h2>采样与提醒设置</h2><p class="muted">0 表示关闭相应规则或不清理记录。静默期至少 5 分钟。每个账号单独判断，告警不会自动停卡。</p>
        <form id="usageForm"><div class="adv-panel">${Object.entries(fields).map(([id,[name,max]])=>
          `<label class="adv-item">${name}<input id="usage-${id}" type="number" class="input-sm" min="${id==="quiet_minutes"?5:0}" max="${max}" required step="${max===10000000?"any":1}"></label>`).join("")}</div>
        <label><input type="checkbox" id="usageBark"> 同时发送 Bark 摘要</label>
        <button id="usageSave" class="btn btn-primary" disabled>保存设置</button></form><p id="usageResult" role="status"></p>`;
      $("cuAccount").onchange=()=>load();
      $("usageReload").onclick=()=>load(!loaded);
      $("usageRead").onclick=async()=>{
        try { await api("/api/usage/read",{method:"POST"}); await load(); }
        catch(e){ if(root) $("usageResult").textContent=e.message; }
      };
      $("usageForm").onsubmit=async e=>{
        e.preventDefault();
        const prefs=Object.fromEntries(Object.keys(fields).map(k=>[k,Number($("usage-"+k).value)]));
        prefs.bark=$("usageBark").checked;
        if(prefs.retain_days && prefs.retain_days!==loaded.retain_days &&
           !confirm("将定期永久删除超过 "+prefs.retain_days+" 天的采样记录，确认继续？")) return;
        try {
          loaded=await api("/api/usage",{method:"PUT",body:JSON.stringify(prefs)});
          $("usageResult").textContent="设置已保存";
          await load();
        } catch(e){ if(root) $("usageResult").textContent=e.message; }
      };
    }
    const accounts=state.accounts.map(a=>[a.id,a.display_name||a.label]);
    const sel=$("cuAccount");
    if (sel.dataset.key!==JSON.stringify(accounts)) {
      const previous=sel.value||state.selectedAccountId;
      sel.replaceChildren(...accounts.map(([id,label])=>new Option(label,id)));
      if (accounts.some(([id])=>id===previous)) sel.value=previous;
      sel.dataset.key=JSON.stringify(accounts);
      void load(!loaded);
    }
  }
  window.Usage={render, reset(){version++; root=null; loaded=null;}};
})();
