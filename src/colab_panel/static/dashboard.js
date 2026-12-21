(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Shared UI primitives (contract with ux-views modules: playground, usage, workflows, operations)
  let activePanelDialog = null;
  let unauthorizedHandler = null;

  function openPanelDialog(title, buildBody, onCancel) {
    if (activePanelDialog) {
      activePanelDialog.cancel();
      activePanelDialog = null;
    }
    const opener = document.activeElement;
    const dlg = document.createElement("dialog");
    dlg.className = "ops-dialog panel-dialog";
    const heading = document.createElement("h2");
    heading.id = "panel-dialog-title";
    heading.textContent = title || "请确认";
    dlg.setAttribute("aria-labelledby", heading.id);

    const header = document.createElement("header");
    header.className = "ops-row";
    const dismiss = document.createElement("button");
    dismiss.type = "button";
    dismiss.className = "btn btn-ghost btn-xs";
    dismiss.textContent = "关闭";
    header.append(heading, dismiss);

    const body = document.createElement("div");
    body.className = "ops-body";
    dlg.append(header, body);

    let settled = false;
    const cleanup = () => {
      if (activePanelDialog?.dlg === dlg) activePanelDialog = null;
      if (dlg.open) dlg.close();
      dlg.remove();
      if (opener?.isConnected && typeof opener.focus === "function") opener.focus();
    };
    const cancel = () => {
      if (settled) return;
      settled = true;
      cleanup();
      onCancel();
    };
    const finish = (cb) => {
      if (settled) return;
      settled = true;
      cleanup();
      cb();
    };

    dismiss.addEventListener("click", cancel);
    dlg.addEventListener("cancel", (ev) => { ev.preventDefault(); cancel(); });
    dlg.addEventListener("click", (ev) => { if (ev.target === dlg) cancel(); });

    activePanelDialog = { dlg, cancel };
    buildBody(body, finish, cancel);
    document.body.append(dlg);
    dlg.showModal();
    return dlg;
  }

  function uiConfirm(opts) {
    const cfg = typeof opts === "string" ? { message: opts } : (opts || {});
    const { title = "确认操作", message = "", confirmText = "确认", cancelText = "取消", danger = false } = cfg;
    return new Promise((resolve) => {
      openPanelDialog(title, (body, finish, cancel) => {
        if (message) {
          const p = document.createElement("p");
          p.textContent = message;
          body.append(p);
        }
        const footer = document.createElement("footer");
        footer.className = "ops-row";
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "btn btn-secondary";
        cancelBtn.textContent = cancelText;
        cancelBtn.addEventListener("click", cancel);

        const okBtn = document.createElement("button");
        okBtn.type = "button";
        okBtn.className = "btn " + (danger ? "btn-danger" : "btn-primary");
        okBtn.textContent = confirmText;
        okBtn.autofocus = true;
        okBtn.addEventListener("click", () => finish(() => resolve(true)));

        footer.append(cancelBtn, okBtn);
        body.append(footer);
      }, () => resolve(false));
    });
  }

  function uiPrompt(opts) {
    const cfg = typeof opts === "string" ? { message: opts } : (opts || {});
    const {
      title = "请输入",
      message = "",
      defaultValue = "",
      placeholder = "",
      confirmText = "保存",
      cancelText = "取消",
    } = cfg;
    return new Promise((resolve) => {
      openPanelDialog(title, (body, finish, cancel) => {
        const form = document.createElement("form");
        form.className = "oauth-step";
        if (message) {
          const p = document.createElement("p");
          p.textContent = message;
          form.append(p);
        }
        const input = document.createElement("input");
        input.type = "text";
        input.className = "panel-prompt-input";
        input.value = defaultValue ?? "";
        input.placeholder = placeholder || "";
        input.setAttribute("aria-label", title || message || "输入内容");
        form.append(input);

        const footer = document.createElement("footer");
        footer.className = "ops-row";
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "btn btn-secondary";
        cancelBtn.textContent = cancelText;
        cancelBtn.addEventListener("click", cancel);

        const okBtn = document.createElement("button");
        okBtn.type = "submit";
        okBtn.className = "btn btn-primary";
        okBtn.textContent = confirmText;

        footer.append(cancelBtn, okBtn);
        form.append(footer);
        form.addEventListener("submit", (ev) => {
          ev.preventDefault();
          finish(() => resolve(input.value));
        });
        body.append(form);
        queueMicrotask(() => {
          input.focus();
          input.select();
        });
      }, () => resolve(null));
    });
  }

  function setUsageUnread(count) {
    const n = Math.max(0, Number(count) || 0);
    const badge = $("usageUnreadBadge");
    if (!badge) return;
    badge.hidden = n <= 0;
    badge.textContent = n > 99 ? "99+" : String(n);
    badge.setAttribute("aria-label", `${n} 条未读提醒`);
  }

  window.PanelUI = {
    confirm: uiConfirm,
    prompt: uiPrompt,
    handleUnauthorized(msg) {
      if (typeof unauthorizedHandler === "function") {
        unauthorizedHandler(msg || "会话已失效，请重新输入访问密钥。");
      }
    },
    setUnauthorizedHandler(fn) { unauthorizedHandler = fn; },
    setUsageUnread,
    closeAll() {
      if (activePanelDialog) {
        activePanelDialog.cancel();
        activePanelDialog = null;
      }
    },
  };

  const pages = {
    home: ["总览", "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"],
    workers: ["GPU 实例", "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"],
    models: ["模型服务", "M3 7l9-5 9 5-9 5zM3 12l9 5 9-5M3 17l9 5 9-5"],
    playground: ["在线调试", "M8 5l-6 7 6 7m8-14 6 7-6 7M14 3l-4 18"],
    workflows: ["抢卡中心", "M13 2L4 14h7l-1 8 10-13h-8z"],
    operations: ["租约与批量操作", "M8 5H4v17h16V5h-4M8 3h8v4H8zM8 14l3 3 5-6"],
    accounts: ["账号与部署", "M16 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0M4 21a8 7 0 1 1 16 0"],
    gateway: ["网关配置", "M9 3h6v6H9zM3 16h6v5H3zM15 16h6v5h-6zM12 9v4M6 16v-3h12v3"],
    usage: ["用量与通知", "M3 3v18h18M7 16v-4m6 4V6m6 10V9"],
  };
  const statuses = {
    available: "可调用",
    busy: "繁忙，可排队",
    starting: "启动中",
    unroutable: "当前路由不可用",
    undeployed: "未部署",
    unknown: "状态待确认",
  };
  const serviceLabels = {
    chat: "聊天对话",
    laya: "Laya 分类",
    tts: "语音合成",
    avatar: "数字人",
    v2v: "实时换装",
    unknown: "未知服务",
  };
  const groups = {
    issue: "需处理",
    starting: "启动与同步",
    ready: "已就绪",
    hunt: "抢卡任务",
    history: "历史记录",
  };
  const group = w => {
    if (w.phase === "ready") return "ready";
    if (["hunting", "paused"].includes(w.phase)) return "hunt";
    if (["idle", "stopped"].includes(w.phase)) return "history";
    if (["preparing", "allocating", "reconnecting", "stopping", "loading"].includes(w.phase)) return "starting";
    return "issue";
  };
  const classic = location.pathname === "/classic" || document.body.dataset.classic === "true";
  const settings = {
    get(key, fallback) { try { return localStorage.getItem(key) || fallback; } catch { return fallback; } },
    put(key, value) { try { localStorage.setItem(key, value); } catch { /* private browsing */ } },
  };

  let state, api, renderWorkers, refresh, copy, page, drawerId;
  let historyOpen = false, previousModels = "", logTrigger;

  function renderSkeletons() {
    if (classic) return;
    const grid = $("summaryGrid");
    if (grid && !grid.children.length) {
      grid.innerHTML = Array.from({ length: 5 }, () => '<div class="skeleton-card" aria-hidden="true"></div>').join("");
    }
    const avail = $("availability");
    if (avail && !avail.children.length) {
      avail.innerHTML = Array.from({ length: 3 }, () => '<div class="skeleton-row" aria-hidden="true"></div>').join("");
    }
  }

  function init(ctx) {
    ({ state, api, renderWorkers, refresh, copy } = ctx);
    const hooks = { api, refresh, toast: ctx.toast };
    Operations.init(hooks);
    Workflows.init(hooks);
    $("closeLogs").onclick = () => $("logDrawer").close();
    $("logDrawer").onclose = () => {
      state.expandedLogs.clear();
      drawerId = null;
      $("logText").textContent = "";
      if (!state.loaded) return;
      if (logTrigger?.isConnected) logTrigger.focus();
      else if (!classic) $("instanceSearch")?.focus();
    };
    if (classic) return;
    document.body.classList.add("console");
    const sidebar = document.querySelector(".sidebar");
    const main = document.querySelector(".container");
    const account = sidebar.querySelector(".side-block");
    const channel = sidebar.querySelector(".channel-panel");
    sidebar.insertAdjacentHTML("beforeend", `<nav aria-label="主导航">${Object.entries(pages).map(([id, [title, icon]]) =>
      `<a href="#${id}" id="nav-${id}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${icon}"/></svg><span>${title}</span>${
        id === "usage" ? '<span class="nav-badge" id="usageUnreadBadge" hidden></span>' : ""
      }</a>`).join("")}</nav>
      <a href="/classic" class="classic-link">经典面板 ↗</a>`);
    main.insertAdjacentHTML("afterbegin", `<header id="topbar">
      <h1 id="pageTitle">总览</h1>
      <span id="liveStatus">正在连接…</span>
      <select class="select-sm" id="theme" aria-label="主题"><option value="system">跟随系统</option><option value="light">浅色</option><option value="dark">深色</option></select>
      <a href="#accounts" id="topLaunchBtn" class="btn btn-primary">＋ 启动 GPU</a>
    </header>`);
    $("topbar").append($("logoutBtn"));
    $("topbar").after($("globalAlert"));
    $("globalAlert").insertAdjacentHTML("afterend", `
      <section data-pages="home" class="overview">
        <div class="summary-grid" id="summaryGrid"></div>
        <div class="cu-line"><span id="cuStatus"></span><button type="button" id="refreshCu" class="btn btn-secondary btn-xs">刷新采样</button></div>
      </section>
      <section data-pages="accounts" class="account-panel"></section>
      <section data-pages="gateway" class="gateway-panel"></section>`);
    main.querySelector(".account-panel").append(account);
    main.querySelector(".gateway-panel").append(channel);
    for (const selector of [".header-bar", ".metrics-row", ".launch-card", "#tabInstancesBtn"]) {
      const node = main.querySelector(selector);
      (node.closest(".card") || node).dataset.pages = "accounts";
    }
    main.querySelector(".launch-card").insertAdjacentHTML("afterbegin", '<div id="templates"></div>');
    const card = $("workersContainer").closest("section");
    card.dataset.pages = "home workers";
    card.id = "workerList";
    card.querySelector(".seg-light").hidden = true;
    card.querySelector("h2").textContent = "GPU 实例";
    $("workersContainer").insertAdjacentHTML("beforebegin", `<div class="filters" id="workerFilters">
      <input type="search" class="input-sm" aria-label="搜索实例" id="instanceSearch" placeholder="搜索名称、实例 ID…">
      <button type="button" class="btn btn-secondary btn-xs" id="toggleFiltersBtn" aria-expanded="false">筛选</button>
      <div class="filter-controls">
        <select class="select-sm" aria-label="筛选账号" id="byAccount"></select>
        <select class="select-sm" aria-label="筛选 GPU" id="byGpu"></select>
        <select class="select-sm" aria-label="筛选模型" id="byModel"></select>
        <select class="select-sm" aria-label="筛选状态" id="byGroup"><option value="">全部状态</option>${Object.entries(groups).map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select>
        <button type="button" class="btn btn-ghost btn-xs" id="clearFilters" disabled>清空筛选</button>
        <button type="button" class="btn btn-secondary btn-xs" id="density">卡片视图</button>
      </div>
      <span id="filterActiveBadge" class="filter-badge" hidden>当前筛选</span>
      <span id="resultCount" class="muted small"></span>
    </div>`);
    main.insertAdjacentHTML("beforeend", `<section data-pages="home models" class="card" id="modelAvailabilityCard">
      <div class="card-head">
        <h2>模型可用性</h2>
        <div class="model-head-right">
          <span id="modelCount"></span>
          <a href="#models" id="viewAllModelsLink" class="btn btn-xs btn-ghost">查看全部 →</a>
        </div>
      </div>
      <div id="availability"></div>
      </section>` + ["operations", "workflows", "playground", "usage"].map(id =>
      `<section class="card" data-pages="${id}" id="${id}"></section>`).join(""));

    renderSkeletons();
    $("refreshCu").onclick = () => $("refreshAllBtn").click();
    $("toggleFiltersBtn").onclick = () => {
      const open = $("workerFilters").classList.toggle("filters-open");
      $("toggleFiltersBtn").setAttribute("aria-expanded", String(open));
    };

    const theme = $("theme");
    theme.value = settings.get("theme", "system");
    const updateTheme = () => {
      document.documentElement.dataset.theme = theme.value === "system"
        ? (matchMedia("(prefers-color-scheme:dark)").matches ? "dark" : "light") : theme.value;
    };
    matchMedia("(prefers-color-scheme:dark)").onchange = updateTheme;
    theme.onchange = () => { settings.put("theme", theme.value); updateTheme(); };
    updateTheme();

    const setDensity = d => {
      card.dataset.density = d;
      $("density").textContent = d === "compact" ? "卡片视图" : "紧凑视图";
    };
    setDensity(settings.get("density", "compact"));
    $("density").onclick = () => {
      setDensity(card.dataset.density === "compact" ? "cards" : "compact");
      settings.put("density", card.dataset.density);
    };

    const onFilterChange = () => renderWorkers({ skipDashboard: true });
    for (const id of ["instanceSearch", "byAccount", "byGpu", "byModel", "byGroup"]) {
      $(id).oninput = onFilterChange;
    }
    $("clearFilters").onclick = () => clearFilters();
    $("summaryGrid").onclick = e => {
      const el = e.target.closest("button");
      if (el) {
        const nextGroup = $("byGroup").value === el.dataset.group ? "" : el.dataset.group;
        filter(nextGroup);
        card.scrollIntoView({ block: "nearest" });
      }
    };
    $("availability").onclick = e => {
      const btn = e.target.closest("button");
      if (!btn) return;
      if (btn.dataset.copy) return copy(btn.dataset.copy, "模型名");
      if (btn.dataset.copyConn) {
        const name = btn.dataset.copyConn;
        const url = state.channel?.public_url;
        const text = url
          ? `Base URL: ${url}\nModel: ${name}`
          : `Model: ${name}（请先在「网关配置」开启公网渠道获取上游地址）`;
        return copy(text, "连接信息");
      }
      if (btn.dataset.test) {
        location.hash = "playground";
        route();
        Playground.select(btn.dataset.test);
      }
    };
    window.addEventListener("hashchange", route);
    route();
  }

  function hasActiveFilters() {
    if (classic) return false;
    return Boolean(
      $("instanceSearch")?.value.trim() ||
      $("byAccount")?.value ||
      $("byGpu")?.value ||
      $("byModel")?.value ||
      $("byGroup")?.value
    );
  }

  function clearFilters() {
    if (classic) return;
    filter("");
  }

  function filter(value) {
    for (const id of ["instanceSearch", "byAccount", "byGpu", "byModel"]) $(id).value = "";
    $("byGroup").value = value;
    renderWorkers({ skipDashboard: true });
  }

  function syncSummaryActive() {
    if (classic) return;
    const currentGroup = $("byGroup")?.value || "";
    $("summaryGrid")?.querySelectorAll("button").forEach(btn => {
      const active = Boolean(currentGroup && btn.dataset.group === currentGroup);
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  function route() {
    const id = location.hash.slice(1);
    page = Object.hasOwn(pages, id) ? id : "home";
    $("pageTitle").textContent = pages[page][0];
    document.querySelectorAll("[data-pages]").forEach(node => {
      node.hidden = !node.dataset.pages.split(" ").includes(page);
    });
    for (const name of Object.keys(pages)) {
      $("nav-" + name).setAttribute("aria-current", page === name ? "page" : "false");
    }
    const navLink = $("nav-" + page);
    if (navLink && typeof navLink.scrollIntoView === "function") {
      navLink.scrollIntoView({ inline: "nearest", block: "nearest" });
    }
    const topLaunch = $("topLaunchBtn");
    if (topLaunch) topLaunch.hidden = page === "accounts";
    const viewAll = $("viewAllModelsLink");
    if (viewAll) viewAll.hidden = page === "models";
    if (state.loaded) renderWorkers();
    window.scrollTo(0, 0);
  }

  function options(id, label, values) {
    const select = $(id);
    const key = JSON.stringify(values);
    if (key === select.dataset.content) return;
    const previous = select.value;
    select.replaceChildren(new Option(label, ""), ...values.map(([val, text]) => new Option(text, val)));
    if (values.some(([val]) => val === previous)) select.value = previous;
    select.dataset.content = key;
  }

  function selected(workers) {
    if (classic) return workers;
    options("byAccount", "全部账号", state.accounts.map(a => [a.id, a.display_name || a.label]));
    for (const [id, label, key] of [["byGpu", "全部卡型", "requested_gpu"], ["byModel", "全部模型", "model_alias"]]) {
      options(id, label, [...new Set(state.workers.map(w => w[key]).filter(Boolean))].sort().map(v => [v, v]));
    }
    const q = $("instanceSearch").value.trim().toLowerCase();
    const accVal = $("byAccount").value;
    const gpuVal = $("byGpu").value;
    const modelVal = $("byModel").value;
    const groupVal = $("byGroup").value;
    const filterCount = [q, accVal, gpuVal, modelVal, groupVal].filter(Boolean).length;

    const badge = $("filterActiveBadge");
    if (badge) badge.hidden = filterCount === 0;
    const clearBtn = $("clearFilters");
    if (clearBtn) clearBtn.disabled = filterCount === 0;
    const toggleFilters = $("toggleFiltersBtn");
    if (toggleFilters) toggleFilters.textContent = filterCount ? `筛选 (${filterCount})` : "筛选";
    syncSummaryActive();

    const entries = workers.filter(w =>
      (!accVal || w.account_id === accVal) &&
      (!gpuVal || w.requested_gpu === gpuVal) &&
      (!modelVal || w.model_alias === modelVal) &&
      (!groupVal || group(w) === groupVal) &&
      [w.name, w.id, w.account_label, w.model_alias, w.actual_gpu, w.engine].join(" ").toLowerCase().includes(q)
    );
    const rank = Object.keys(groups);
    const sorted = entries.sort((a, b) => rank.indexOf(group(a)) - rank.indexOf(group(b))
      || Number(!!b.pinned) - Number(!!a.pinned) || b.created_at - a.created_at || a.id.localeCompare(b.id));
    const old = sorted.filter(w => group(w) === "history");
    let toggle = $("historyToggle");
    if (!toggle) {
      toggle = document.createElement("button");
      toggle.id = "historyToggle";
      toggle.type = "button";
      toggle.className = "btn btn-ghost";
      toggle.onclick = () => { historyOpen = !historyOpen; renderWorkers({ skipDashboard: true }); };
      $("workersContainer").after(toggle);
    }
    const open = historyOpen || groupVal === "history" || !!q;
    toggle.hidden = !old.length || !!groupVal || !!q;
    toggle.textContent = `${open ? "▾ 收起" : "▸ 展开"}历史记录 · 已停止 ${old.filter(w => w.phase === "stopped").length} · 未启动 ${old.filter(w => w.phase === "idle").length}`;
    toggle.setAttribute("aria-expanded", String(open));
    const visible = open ? sorted : sorted.filter(w => group(w) !== "history");
    $("resultCount").textContent = visible.length !== sorted.length
      ? `显示 ${visible.length} / 共 ${sorted.length} 条`
      : `共 ${sorted.length} 条`;
    return visible;
  }

  function render() {
    updateDrawer();
    if (classic && state.loaded) Operations.sync?.(state);
    if (classic || !state.loaded) return;
    const pool = state.pool || {};
    const count = key => state.workers.filter(w => group(w) === key).length;
    const stats = [
      ["公共池就绪", pool.ready_workers_count || 0, "ready"],
      ["占用 / 总槽位", `${pool.active_in_flight || 0} / ${pool.total_capacity || 0}`, "ready"],
      ["排队请求", pool.queued_requests || 0, "ready"],
      ["抢卡任务", count("hunt"), "hunt"],
      ["需处理", count("issue"), "issue"],
    ];
    const hash = JSON.stringify(stats);
    if ($("summaryGrid").dataset.key !== hash) {
      $("summaryGrid").dataset.key = hash;
      $("summaryGrid").innerHTML = stats.map(([label, n, key]) =>
        `<button type="button" data-group="${key}" aria-pressed="false"><span>${label}</span><b>${n}</b></button>`).join("");
      syncSummaryActive();
    }
    const acc = state.accounts.filter(a => a.last_sampled_at);
    const time = acc.length ? new Date(Math.max(...acc.map(a => a.last_sampled_at)) * 1000).toLocaleString("zh-CN") : "";
    const totalBal = Number(state.summary?.total_balance_cu || 0).toFixed(2);
    const totalRate = Number(state.summary?.total_rate_hourly || 0).toFixed(2);
    $("cuStatus").textContent = acc.length
      ? `总余额 ${totalBal} CU · 消耗 ${totalRate} CU/h · 已采样 ${acc.length}/${state.accounts.length} 个账号 · 最近 ${time}`
      : `总余额 — CU · ${state.accounts.length ? "尚未采样" : "请先授权 Google 账号"}`;
    const models = state.model_availability || (state.channel?.models || []).map(name => ({ name, status: "unknown" }));
    const fingerprint = JSON.stringify([models, state.stale]);
    if (fingerprint !== previousModels) {
      previousModels = fingerprint;
      const n = models.filter(m => ["available", "busy"].includes(m.status)).length;
      $("modelCount").textContent = `已登记 ${models.length} · ${state.stale ? "等待同步" : "可调用 " + n}`;
      $("availability").innerHTML = models.map(m => {
        const status = state.stale ? "unknown" : m.status;
        const canTest = !state.stale && m.can_test;
        const pillCls = status === "available" ? "pill-ok" : status === "busy" ? "pill-warn" : "pill-muted";
        const svcText = serviceLabels[m.service] || m.service || "未知服务";
        const reasonText = state.stale ? "连接已中断" : (m.reason || "");
        return `<div class="model-row">
          <div><strong>${esc(m.name)}</strong>
            <small>${esc(svcText)} · ${m.ready ?? "—"} 个节点 · ${m.free_slots ?? "—"} 个空槽</small></div>
          <span class="pill pill-status ${pillCls}">${statuses[status] || statuses.unknown}</span>
          <span class="muted small">${esc(reasonText)}</span>
          <div class="model-row-btns">
            <button type="button" class="btn btn-xs btn-ghost" data-copy="${esc(m.name)}">复制模型名</button>
            <button type="button" class="btn btn-xs btn-ghost" data-copy-conn="${esc(m.name)}">复制连接</button>
            <button type="button" class="btn btn-xs btn-secondary" data-test="${esc(m.name)}" ${canTest ? "" : `disabled title="${esc(reasonText || "当前不可调试")}"`}>调试</button>
          </div>
        </div>`;
      }).join("") || '<a href="#accounts">尚未部署模型，前往启动 GPU</a>';
    }
    if (page === "accounts") Workflows.templates($("templates"), state);
    if (page === "workflows") Workflows.render($("workflows"), state);
    if (page === "operations") Operations.render($("operations"), state);
    else Operations.sync?.(state);
    if (page === "playground") Playground.render($("playground"), state);
    if (page === "usage") Usage.render($("usage"), state, api);
  }

  function setCuRefreshing(busy) {
    const btn = $("refreshCu");
    if (!btn) return;
    btn.disabled = Boolean(busy);
    btn.textContent = busy ? "刷新中…" : "刷新采样";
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
    const w = state.workers.find(item => item.id === drawerId);
    $("logTitle").textContent = "实例日志 · " + drawerId;
    $("logPhase").textContent = w ? (groups[group(w)] + " · " + (w.message || w.phase)) : "该实例已移除";
    const log = $("logText");
    const text = w?.logs?.join("\n") || "暂无日志";
    if (log.textContent === text) return;
    const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 8;
    const top = log.scrollTop;
    log.textContent = text;
    log.scrollTop = follow ? log.scrollHeight : top;
  }

  function clock() {
    if (!state.loaded || classic) return;
    const seconds = Math.max(0, Math.floor((Date.now() - state.synced) / 1000));
    $("liveStatus").textContent = (state.stale ? "连接中断 · 数据已过期" : state.streaming ? "实时连接" : "轮询同步") + " · " + seconds + " 秒前";
    $("liveStatus").classList.toggle("disconnected", !!state.stale);
    for (const el of document.querySelectorAll("[data-sample]")) {
      const late = Date.now() / 1000 - Number(el.dataset.sample) > 40;
      el.textContent = late ? "采样已延迟" : "";
    }
  }

  function reset() {
    window.PanelUI.closeAll();
    window.PanelUI.setUsageUnread(0);
    for (const plugin of [Operations, Workflows, Playground, Usage]) plugin.reset?.();
    if ($("logDrawer")?.open) $("logDrawer").close();
    drawerId = null;
    previousModels = "";
    historyOpen = false;
    if (!classic) {
      if ($("summaryGrid")) {
        $("summaryGrid").dataset.key = "";
        $("summaryGrid").replaceChildren();
      }
      if ($("availability")) $("availability").replaceChildren();
      if ($("cuStatus")) $("cuStatus").textContent = "";
      if ($("modelCount")) $("modelCount").textContent = "";
      if ($("resultCount")) $("resultCount").textContent = "";
      if ($("historyToggle")) $("historyToggle").remove();
      for (const id of ["byAccount", "byGpu", "byModel"]) {
        if ($(id)) {
          $(id).dataset.content = "";
          $(id).replaceChildren();
        }
      }
      if ($("byGroup")) $("byGroup").value = "";
      if ($("instanceSearch")) $("instanceSearch").value = "";
    }
  }

  window.Dashboard = {
    init,
    selected,
    render,
    clock,
    reset,
    esc,
    showLogs,
    classic,
    group,
    groupLabels: groups,
    hasActiveFilters,
    clearFilters,
    setCuRefreshing,
  };
})();
