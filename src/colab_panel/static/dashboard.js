(() => {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const pages = {
    home: ["总览","M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"],
    workers: ["GPU 实例","M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"],
    models: ["模型服务","M3 7l9-5 9 5-9 5zM3 12l9 5 9-5M3 17l9 5 9-5"],
    playground: ["在线调试","M8 5l-6 7 6 7m8-14 6 7-6 7M14 3l-4 18"],
    workflows: ["抢卡中心","M13 2L4 14h7l-1 8 10-13h-8z"],
    operations: ["租约与批量操作","M8 5H4v17h16V5h-4M8 3h8v4H8zM8 14l3 3 5-6"],
    accounts: ["账号与部署","M16 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0M4 21a8 7 0 1 1 16 0"],
    gateway: ["网关配置","M9 3h6v6H9zM3 16h6v5H3zM15 16h6v5h-6zM12 9v4M6 16v-3h12v3"],
    usage: ["用量与通知","M3 3v18h18M7 16v-4m6 4V6m6 10V9"],
  };
  const statuses = {available:"可调用",busy:"繁忙，可排队",starting:"启动中",unroutable:"当前路由不可用",undeployed:"未部署",unknown:"状态待确认"};
  const groups = {issue:"需处理",starting:"启动与同步",ready:"已就绪",hunt:"抢卡任务",history:"历史记录"};
  const group = w => {
    if (w.phase === "ready") return "ready";
    if (["hunting","paused"].includes(w.phase)) return "hunt";
    if (["idle","stopped"].includes(w.phase)) return "history";
    if (["preparing","allocating","reconnecting","stopping","loading"].includes(w.phase)) return "starting";
    return "issue";
  };
  const classic = location.pathname === "/classic" || document.body.dataset.classic === "true";
  const settings = {
    get(key, fallback) { try { return localStorage.getItem(key) || fallback; } catch { return fallback; } },
    put(key, value) { try { localStorage.setItem(key, value); } catch { /* private browsing */ } },
  };
  let state, api, renderWorkers, refresh, copy, page, drawerId;
  let historyOpen = false, previousModels = "", logTrigger;
  function init(ctx) {
    ({state, api, renderWorkers, refresh, copy} = ctx);
    const hooks = {api,refresh,toast:ctx.toast};
    Operations.init(hooks);
    Workflows.init(hooks);
    $("closeLogs").onclick = () => $("logDrawer").close();
    $("logDrawer").onclose = () => {
      state.expandedLogs.clear();
      drawerId = null;
      $("logText").textContent = "";
      if (logTrigger?.isConnected) logTrigger.focus();
      else if (!classic) $("instanceSearch").focus();
    };
    if (classic) return;
    document.body.classList.add("console");
    const sidebar = document.querySelector(".sidebar");
    const main = document.querySelector(".container");
    const account = sidebar.querySelector(".side-block");
    const channel = sidebar.querySelector(".channel-panel");
    sidebar.insertAdjacentHTML("beforeend", `<nav aria-label="主导航">${Object.entries(pages).map(([id,[title,icon]]) =>
      `<a href="#${id}" id="nav-${id}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${icon}"/></svg>${title}</a>`).join("")}</nav>
      <a href="/classic" class="classic-link">经典面板 ↗</a>`);
    main.insertAdjacentHTML("afterbegin",`<header id="topbar">
      <h1 id="pageTitle">总览</h1>
      <span id="liveStatus">正在连接…</span>
      <select class="select-sm" id="theme" aria-label="主题"><option value="system">跟随系统</option><option value="light">浅色</option><option value="dark">深色</option></select>
      <a href="#accounts" class="btn btn-primary">＋ 启动 GPU</a>
    </header>`);
    $("topbar").append($("logoutBtn"));
    $("topbar").after($("globalAlert"));
    $("globalAlert").insertAdjacentHTML("afterend",`
      <section data-pages="home" class="overview">
        <div class="summary-grid" id="summaryGrid"></div>
        <div class="cu-line"><span id="cuStatus"></span><button id="refreshCu" class="btn btn-secondary btn-xs">刷新采样</button></div>
      </section>
      <section data-pages="accounts" class="account-panel"></section>
      <section data-pages="gateway" class="gateway-panel"></section>`);
    main.querySelector(".account-panel").append(account);
    main.querySelector(".gateway-panel").append(channel);
    for (const selector of [".header-bar",".metrics-row",".launch-card","#tabInstancesBtn"]) {
      const node = main.querySelector(selector);
      (node.closest(".card") || node).dataset.pages = "accounts";
    }
    main.querySelector(".launch-card").insertAdjacentHTML("afterbegin",'<div id="templates"></div>');
    const card = $("workersContainer").closest("section");
    card.dataset.pages = "home workers";
    card.id = "workerList";
    card.querySelector(".seg-light").hidden = true;
    card.querySelector("h2").textContent = "GPU 实例";
    $("workersContainer").insertAdjacentHTML("beforebegin",`<div class="filters">
      <input type="search" class="input-sm" aria-label="搜索实例" id="instanceSearch" placeholder="搜索名称、实例 ID…">
      <select class="select-sm" aria-label="筛选账号" id="byAccount"></select>
      <select class="select-sm" aria-label="筛选 GPU" id="byGpu"></select>
      <select class="select-sm" aria-label="筛选模型" id="byModel"></select>
      <select class="select-sm" aria-label="筛选状态" id="byGroup"><option value="">全部状态</option>${Object.entries(groups).map(([v,t])=>`<option value="${v}">${t}</option>`).join("")}</select>
      <button class="btn btn-ghost btn-xs" id="clearFilters">清空筛选</button>
      <button class="btn btn-secondary btn-xs" id="density">卡片</button>
      <span id="resultCount" class="muted"></span>
    </div>`);
    main.insertAdjacentHTML("beforeend",`<section data-pages="home models" class="card">
      <div class="card-head"><h2>模型可用性</h2><span id="modelCount"></span></div>
      <div id="availability"></div>
      </section>` + ["operations","workflows","playground","usage"].map(id =>
        `<section class="card" data-pages="${id}" id="${id}"></section>`).join(""));
    $("refreshCu").onclick = () => $("refreshAllBtn").click();
    const theme = $("theme");
    theme.value = settings.get("theme","system");
    const updateTheme = () => {
      document.documentElement.dataset.theme = theme.value === "system"
        ? (matchMedia("(prefers-color-scheme:dark)").matches ? "dark" : "light") : theme.value;
    };
    matchMedia("(prefers-color-scheme:dark)").onchange = updateTheme;
    theme.onchange = () => { settings.put("theme",theme.value); updateTheme(); };
    updateTheme();
    const setDensity = d => {
      card.dataset.density = d;
      $("density").textContent = d === "compact" ? "卡片视图" : "紧凑视图";
    };
    setDensity(settings.get("density","compact"));
    $("density").onclick = () => {
      setDensity(card.dataset.density === "compact" ? "cards" : "compact");
      settings.put("density",card.dataset.density);
    };
    for (const id of ["instanceSearch","byAccount","byGpu","byModel","byGroup"]) $(id).oninput = renderWorkers;
    $("clearFilters").onclick = () => filter("");
    $("summaryGrid").onclick = e => {
      const el = e.target.closest("button");
      if (el) { filter(el.dataset.group); card.scrollIntoView({block:"nearest"}); }
    };
    $("availability").onclick = e => {
      const btn = e.target.closest("button");
      if (!btn) return;
      if (btn.dataset.copy) return copy(btn.dataset.copy,"模型名");
      if (btn.dataset.test) {
        location.hash = "playground";
        route();
        Playground.select(btn.dataset.test);
      }
    };
    window.addEventListener("hashchange",route);
    route();
  }

  function filter(value) {
    for (const id of ["instanceSearch","byAccount","byGpu","byModel"]) $(id).value = "";
    $("byGroup").value = value;
    renderWorkers();
  }

  function route() {
    const id = location.hash.slice(1);
    page = Object.hasOwn(pages,id) ? id : "home";
    $("pageTitle").textContent = pages[page][0];
    document.querySelectorAll("[data-pages]").forEach(node => node.hidden = !node.dataset.pages.split(" ").includes(page));
    for (const name of Object.keys(pages)) $("nav-"+name).setAttribute("aria-current", page===name ? "page":"false");
    if (state.loaded) renderWorkers();
    window.scrollTo(0,0);
  }

  function options(id, label, values) {
    const select = $(id);
    const key = JSON.stringify(values);
    if (key === select.dataset.content) return;
    const previous = select.value;
    select.replaceChildren(new Option(label,""),...values.map(([val,text])=>new Option(text,val)));
    if (values.some(([val])=>val===previous)) select.value=previous;
    select.dataset.content=key;
  }
  function selected(workers) {
    if (classic) return workers;
    options("byAccount","全部账号",state.accounts.map(a => [a.id, a.display_name || a.label]));
    for (const [id,label,key] of [["byGpu","全部卡型","requested_gpu"],["byModel","全部模型","model_alias"]]) {
      options(id,label,[...new Set(state.workers.map(w=>w[key]).filter(Boolean))].sort().map(v=>[v,v]));
    }
    const q = $("instanceSearch").value.trim().toLowerCase();
    const entries = workers.filter(w=>
      (!$("byAccount").value || w.account_id===$("byAccount").value) &&
      (!$("byGpu").value || w.requested_gpu===$("byGpu").value) &&
      (!$("byModel").value || w.model_alias===$("byModel").value) &&
      (!$("byGroup").value || group(w)===$("byGroup").value) &&
      [w.name,w.id,w.account_label,w.model_alias,w.actual_gpu,w.engine].join(" ").toLowerCase().includes(q));
    $("resultCount").textContent = `共 ${entries.length} 条`;
    const rank = Object.keys(groups);
    const sorted = entries.sort((a,b)=>rank.indexOf(group(a))-rank.indexOf(group(b))
      || Number(!!b.pinned)-Number(!!a.pinned) || b.created_at-a.created_at || a.id.localeCompare(b.id));
    const old = sorted.filter(w=>group(w)==="history");
    let toggle = $("historyToggle");
    if (!toggle) {
      toggle = document.createElement("button");
      toggle.id = "historyToggle";
      toggle.className = "btn btn-ghost";
      toggle.onclick = () => { historyOpen = !historyOpen; renderWorkers(); };
      $("workersContainer").after(toggle);
    }
    const open = historyOpen || $("byGroup").value==="history" || !!q;
    toggle.hidden = !old.length || !!$("byGroup").value || !!q;
    toggle.textContent = `${open?"▾ 收起":"▸ 展开"}历史记录 · 已停止 ${old.filter(w=>w.phase==="stopped").length} · 未启动 ${old.filter(w=>w.phase==="idle").length}`;
    toggle.setAttribute("aria-expanded", String(open));
    return open ? sorted : sorted.filter(w=>group(w)!=="history");
  }
  function render() {
    updateDrawer();
    if (classic && state.loaded) Operations.sync?.(state);
    if (classic || !state.loaded) return;
    const pool = state.pool || {};
    const count = key => state.workers.filter(w => group(w)===key).length;
    const stats = [["公共池就绪",pool.ready_workers_count || 0,"ready"],
      ["占用 / 总槽位",`${pool.active_in_flight||0} / ${pool.total_capacity||0}`,"ready"],
      ["排队请求",pool.queued_requests||0,"ready"],["抢卡任务",count("hunt"),"hunt"],["需处理",count("issue"),"issue"]];
    const hash = JSON.stringify(stats);
    if ($("summaryGrid").dataset.key !== hash) {
      $("summaryGrid").dataset.key = hash;
      $("summaryGrid").innerHTML = stats.map(([label,n,key])=>
        `<button data-group="${key}"><span>${label}</span><b>${n}</b></button>`).join("");
    }
    const acc = state.accounts.filter(a=>a.last_sampled_at);
    const time = acc.length ? new Date(Math.max(...acc.map(a=>a.last_sampled_at))*1000).toLocaleString("zh-CN") : "";
    $("cuStatus").textContent = acc.length ?
      `总余额 ${state.summary?.total_balance_cu} CU　消耗 ${state.summary?.total_rate_hourly} CU/h　已采样 ${acc.length}/${state.accounts.length} 个账号 · 最近 ${time}` :
      `总余额 — CU　${state.accounts.length ? "尚未采样" : "请先授权 Google 账号"}`;
    const models = state.model_availability || (state.channel?.models || []).map(name=>({name,status:"unknown"}));
    const fingerprint = JSON.stringify([models,state.stale]);
    if (fingerprint !== previousModels) {
      previousModels = fingerprint;
      const n = models.filter(m=>["available","busy"].includes(m.status)).length;
      $("modelCount").textContent = `已登记 ${models.length} · ${state.stale?"等待同步":"可调用 "+n}`;
      $("availability").innerHTML = models.map(m=>{
        const status = state.stale ? "unknown" : m.status;
        const canTest = !state.stale && m.can_test;
        return `<div class="model-row"><div><strong>${esc(m.name)}</strong>
          <small>${esc(m.service || "")} · ${m.ready ?? "—"} 个节点 · ${m.free_slots ?? "—"} 个空槽</small></div>
          <span class="pill ${status==="available"?"pill-ok":status==="busy"?"pill-warn":"pill-muted"}">${statuses[status]||statuses.unknown}</span>
          <span class="muted small">${esc(state.stale?"连接已中断":m.reason || "")}</span>
          <div><button class="btn btn-xs btn-ghost" data-copy="${esc(m.name)}">复制</button>
          <button class="btn btn-xs btn-secondary" data-test="${esc(m.name)}" ${canTest?"":"disabled"}>调试</button></div></div>`;
      }).join("") || '<a href="#accounts">尚未部署模型，前往启动 GPU</a>';
    }
    if (page==="accounts") Workflows.templates($("templates"),state);
    if (page==="workflows") Workflows.render($("workflows"),state);
    if (page==="operations") Operations.render($("operations"),state);
    else Operations.sync?.(state);
    if (page==="playground") Playground.render($("playground"),state);
    if (page==="usage") Usage.render($("usage"),state,api);
  }

  function showLogs(w, trigger) {
    logTrigger = trigger;
    drawerId = w.id;
    state.expandedLogs.clear();
    state.expandedLogs.add(w.id);
    $("logDrawer").showModal();
    updateDrawer();
    void refresh();
  }

  function updateDrawer() {
    if (!drawerId) return;
    const w = state.workers.find(w=>w.id===drawerId);
    $("logTitle").textContent = "实例日志 · " + drawerId;
    $("logPhase").textContent = w ? (groups[group(w)]+" · "+(w.message || w.phase)) : "该实例已移除";
    const log = $("logText");
    const text = w?.logs?.join("\n") || "暂无日志";
    if (log.textContent === text) return;
    const follow = log.scrollHeight-log.scrollTop-log.clientHeight < 8;
    const top = log.scrollTop;
    log.textContent = text;
    log.scrollTop = follow ? log.scrollHeight : top;
  }

  function clock() {
    if (!state.loaded || classic) return;
    const seconds = Math.floor((Date.now() - state.synced)/1000);
    $("liveStatus").textContent = (state.stale ? "连接中断 · 数据已过期" : state.streaming ? "实时连接" : "轮询同步") + " · " + seconds + " 秒前";
    $("liveStatus").classList.toggle("disconnected",!!state.stale);
    for (const el of document.querySelectorAll("[data-sample]")) {
      const late = Date.now()/1000 - Number(el.dataset.sample)>40;
      el.textContent = late ? "采样已延迟" : "";
    }
  }

  function reset() {
    for (const plugin of [Operations,Workflows,Playground,Usage]) plugin.reset?.();
    $("logDrawer").close();
    previousModels="";
    historyOpen=false;
  }

  window.Dashboard = {init,selected,render,clock,reset,esc,showLogs,classic};
})();
