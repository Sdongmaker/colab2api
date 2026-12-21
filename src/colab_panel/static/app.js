(() => {
  const {esc} = Dashboard;
  const state = {
    session: 0,
    loaded: false,
    accounts: [],
    summary: null,
    workers: [],
    pool: null,
    cluster: null,
    clusterBarOpen: false,
    selectedAccountId: "",
    accountSearch: "",
    selectedGpu: "A100",
    workerFilter: "all", // all | current
    activeTab: "instances", // instances | samples
    expandedLogs: new Set(),
    monitoringBusy: new Set(),
    snapshotCache: {}, // accountId -> latest snapshot (enables 0ms instant switching)
    channel: null,
    modelConfig: null,
    notify: null,
    snapshot: null,
    oauthSession: null,
    pollTimer: null,
    pollVersion: 0,
    polling: false,
    clockTimer: null,
    _accountsSig: "",
  };

  const $ = (id) => document.getElementById(id);

  async function withBusy(btn, fn) {
    if (!btn || btn.disabled) return;
    btn.disabled = true;
    try {
      return await fn();
    } finally {
      if (btn.isConnected) btn.disabled = false;
    }
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function showAlert(kind, msg, opts = {}) {
    const el = $("globalAlert");
    const textEl = $("globalAlertText");
    const actionsEl = $("globalAlertActions");
    if (!msg) {
      el.classList.add("hidden");
      if (textEl) textEl.textContent = "";
      if (actionsEl) actionsEl.replaceChildren();
      return;
    }
    el.className = `alert alert-${kind}`;
    if (textEl) textEl.textContent = msg;
    else el.textContent = msg;
    if (actionsEl) {
      actionsEl.replaceChildren();
      if (opts.retryLabel && typeof opts.onRetry === "function") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-xs btn-secondary";
        btn.textContent = opts.retryLabel;
        btn.addEventListener("click", () => {
          showAlert(null, "");
          opts.onRetry();
        });
        actionsEl.append(btn);
      }
    }
    el.classList.remove("hidden");
  }

  async function api(path, options = {}) {
    const session = state.session;
    const resp = await fetch(path, {
      ...options,
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    });
    const text = await resp.text();
    if (session !== state.session) throw new Error("会话已更换");
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (resp.status === 401 && !path.startsWith("/api/auth/")) {
      showAuthGate("会话已失效或需要重新输入访问密钥。");
      throw new Error("需要面板访问密钥（HTTP 401）");
    }
    if (!resp.ok) {
      const detail = data.detail;
      const msg =
        typeof detail === "object" && detail !== null
          ? detail.message || JSON.stringify(detail)
          : detail || `请求失败（HTTP ${resp.status}）`;
      throw Object.assign(new Error(msg), {status:resp.status, detail});
    }
    return data;
  }

  async function copyText(text, label) {
    try {
      await navigator.clipboard.writeText(text);
      showToast(`已复制${label}`);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      let copied = false;
      try { copied = document.execCommand("copy"); } catch { /* manual selection */ }
      ta.remove();
      if (!copied) {
        if (window.PanelUI?.prompt) {
          await window.PanelUI.prompt({
            title: "无法自动复制",
            message: `请手动选中并复制${label}：`,
            defaultValue: text,
            confirmText: "完成",
            cancelText: "关闭",
          });
          return;
        }
        return prompt("无法自动复制，请手动选择", text);
      }
      showToast(`已复制${label}`);
    }
  }

  function fmtTime(ts) {
    if (!ts) return "—";
    return new Date(ts * 1000).toLocaleString("zh-CN", { hour12: false });
  }

  function fmtDuration(seconds) {
    if (seconds == null || seconds < 0) return "—";
    const s = Math.floor(seconds);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    if (h > 0) return `${h}h ${m}m ${sec}s`;
    if (m > 0) return `${m}m ${sec}s`;
    return `${sec}s`;
  }

  function phaseMeta(phase, w = null) {
    if (phase === "hunting") {
      const cap = w && w.hunt_max_attempts > 0 ? `/${w.hunt_max_attempts}` : "";
      const n = w ? w.hunt_attempt || 0 : 0;
      return [`抢卡中 #${n}${cap}`, "pill-hunt"];
    }
    const map = {
      paused: ["已暂停", "pill-warn"],
      idle: ["未启动", "pill-muted"],
      reconnecting: ["热续接中", "pill-warn"],
      allocating: ["申请 GPU 中", "pill-warn"],
      preparing: ["编译下载中", "pill-warn"],
      loading: ["加载显存中", "pill-warn"],
      ready: ["已就绪", "pill-ok"],
      stopping: ["释放中", "pill-warn"],
      stopped: ["已停止", "pill-muted"],
      offline: ["已离线", "pill-err"],
      failed: ["失败", "pill-err"],
    };
    return map[phase] || [phase, "pill-muted"];
  }

  function renderAccounts() {
    const list = $("accountList");
    list.innerHTML = "";
    const chSelect = $("channelAccountSelect");
    chSelect.innerHTML = "";

    $("accountCountTitle").textContent = `Google 账号 (${state.accounts.length})`;
    $("accountSearchInput").classList.toggle("hidden", state.accounts.length < 4);

    if (!state.accounts.some(a=>a.last_sampled_at)) $("accountsSummaryBar").textContent="总余额 — · 总消耗 —";
    else if (state.summary) {
      const bal = Number(state.summary.total_balance_cu || 0).toFixed(2);
      const rate = Number(state.summary.total_rate_hourly || 0).toFixed(2);
      const rateCls = Number(state.summary.total_rate_hourly || 0) > 0 ? "burn" : "";
      $("accountsSummaryBar").innerHTML =
        `总余额 <strong>${bal} CU</strong> · 总消耗 <strong class="${rateCls}">${rate}/h</strong>`;
    }

    const q = state.accountSearch.trim().toLowerCase();
    for (const acc of state.accounts) {
      const opt = document.createElement("option");
      opt.value = acc.id;
      opt.textContent = acc.display_name || acc.label;
      if (state.channel && state.channel.active_account_id === acc.id) opt.selected = true;
      chSelect.appendChild(opt);

      const display = acc.display_name || acc.label;
      if (q && !display.toLowerCase().includes(q) && !acc.label.toLowerCase().includes(q)) {
        continue;
      }

      const li = document.createElement("li");
      const isSelected = acc.id === state.selectedAccountId;
      li.className = "account-item" + (isSelected ? " active" : "");
      li.tabIndex = 0;
      li.setAttribute("role", "button");
      li.setAttribute("aria-pressed", String(isSelected));
      li.addEventListener("keydown", (ev) => {
        if (ev.target !== li) return;
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectAccount(acc.id);
        }
      });

      const top = document.createElement("div");
      top.className = "account-row-top";

      const name = document.createElement("div");
      name.className = "account-name";
      name.textContent = display;
      name.title = acc.alias ? `${acc.alias} (${acc.label})` : acc.label;
      top.appendChild(name);

      const cu = document.createElement("span");
      const hasBal = acc.last_balance != null;
      cu.className = "account-cu" + (!hasBal || Number(acc.last_balance) <= 0 ? " zero" : "");
      cu.textContent = hasBal ? `${Number(acc.last_balance).toFixed(0)} CU` : "—";
      top.appendChild(cu);
      li.appendChild(top);

      const sub = document.createElement("div");
      sub.className = "account-row-sub";

      const tags = document.createElement("div");
      tags.className = "account-tags";
      if (acc.alias) {
        const em = document.createElement("span");
        em.className = "account-email-sub";
        em.textContent = acc.label;
        tags.appendChild(em);
      }
      if (acc.ready_workers > 0) {
        const t = document.createElement("span");
        t.className = "mini-tag tag-ready";
        t.textContent = `${acc.ready_workers} 卡就绪`;
        tags.appendChild(t);
      } else if (acc.hunting_workers > 0) {
        const t = document.createElement("span");
        t.className = "mini-tag tag-hunt";
        t.textContent = "抢卡中";
        tags.appendChild(t);
      } else if (acc.active_workers > 0) {
        const t = document.createElement("span");
        t.className = "mini-tag tag-warn";
        t.textContent = "启动中";
        tags.appendChild(t);
      }
      if (acc.last_rate != null && Number(acc.last_rate) > 0) {
        const t = document.createElement("span");
        t.className = "mini-tag tag-burn";
        t.textContent = `${Number(acc.last_rate).toFixed(2)}/h`;
        tags.appendChild(t);
      }
      if (acc.has_proxy) {
        const t = document.createElement("span");
        t.className = "mini-tag";
        t.textContent = "代理";
        t.title = acc.proxy_masked || "已配置独立出口代理";
        tags.appendChild(t);
      }
      if (!acc.has_grant) {
        const t = document.createElement("span");
        t.className = "mini-tag";
        t.textContent = "未授权";
        tags.appendChild(t);
      }
      sub.appendChild(tags);

      const acts = document.createElement("div");
      acts.className = "account-hover-acts";

      const proxyBtn = document.createElement("button");
      proxyBtn.className = "btn-remove";
      proxyBtn.type = "button";
      proxyBtn.textContent = "IP";
      proxyBtn.title = acc.has_proxy ? `出口代理：${acc.proxy_masked}（点击修改）` : "设置独立出口代理";
      proxyBtn.setAttribute("aria-label", `设置 ${display} 的出口代理`);
      proxyBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const nextProxy = await window.PanelUI.prompt({
          title: "设置独立出口代理",
          message: acc.has_proxy
            ? `账号：${acc.label}\n当前已配置：${acc.proxy_masked}\n输入新代理地址（http:// 或 socks5://），留空提交可清除：`
            : `为 ${acc.label} 设置独立出口代理（http:// 或 socks5://）：`,
          defaultValue: "",
          placeholder: "http://127.0.0.1:7890 或 socks5://user:pass@host:port",
          confirmText: "保存",
        });
        if (nextProxy === null) return;
        await withBusy(proxyBtn, async () => {
          try {
            const res = await api(`/api/accounts/${encodeURIComponent(acc.id)}/proxy`, {
              method: "PUT",
              body: JSON.stringify({ proxy_url: nextProxy.trim() }),
            });
            state.accounts = res.accounts;
            state.summary = res.summary;
            state._accountsSig = JSON.stringify(state.accounts);
            renderAccounts();
            showToast(res.account.has_proxy ? "已更新账号出口代理" : "已清除账号出口代理");
          } catch (err) {
            showAlert("err", err.message);
          }
        });
      });
      acts.appendChild(proxyBtn);

      const editBtn = document.createElement("button");
      editBtn.className = "btn-remove";
      editBtn.type = "button";
      editBtn.textContent = "✎";
      editBtn.title = "设置备注名";
      editBtn.setAttribute("aria-label", `修改 ${display} 备注名`);
      editBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const nextAlias = await window.PanelUI.prompt({
          title: "设置账号备注",
          message: `为 ${acc.label} 设置简短备注（留空恢复邮箱显示）：`,
          defaultValue: acc.alias || "",
          placeholder: "例如：主力号 01",
          confirmText: "保存",
        });
        if (nextAlias === null) return;
        await withBusy(editBtn, async () => {
          try {
            const res = await api(`/api/accounts/${encodeURIComponent(acc.id)}/alias`, {
              method: "PUT",
              body: JSON.stringify({ alias: nextAlias }),
            });
            state.accounts = res.accounts;
            state.summary = res.summary;
            state._accountsSig = JSON.stringify(state.accounts);
            renderAccounts();
            if (state.selectedAccountId === acc.id && state.snapshot) {
              $("currentAccountTitle").textContent = res.account.display_name;
            }
            showToast("备注已更新");
          } catch (err) {
            showAlert("err", err.message);
          }
        });
      });
      acts.appendChild(editBtn);

      const rm = document.createElement("button");
      rm.className = "btn-remove";
      rm.type = "button";
      rm.textContent = "✕";
      rm.title = "移除账号";
      rm.setAttribute("aria-label", `移除账号 ${display}`);
      rm.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const ok = await window.PanelUI.confirm({
          title: "移除账号",
          message: `确定从控制台移除账号「${display}」吗？\n若该账号存在活跃实例或租约，请先停止释放后再移除。`,
          confirmText: "确认移除",
          danger: true,
        });
        if (!ok) return;
        await withBusy(rm, async () => {
          try {
            const res = await api(`/api/accounts/${encodeURIComponent(acc.id)}`, { method: "DELETE" });
            delete state.snapshotCache[acc.id];
            state.accounts = res.accounts;
            state._accountsSig = JSON.stringify(state.accounts);
            state.workers = res.workers;
            state.pool = res.pool;
            state.channel = res.channel;
            if (state.selectedAccountId === acc.id) {
              state.selectedAccountId = state.accounts[0]?.id || "";
            }
            renderAll();
            if (state.selectedAccountId) {
              await selectAccount(state.selectedAccountId);
            } else {
              state.snapshot = null;
              $("currentAccountTitle").textContent = "尚未添加账号";
              $("sampleMeta").textContent = "请点击左侧「+ 添加」授权 Google 账号";
            }
            showToast("已移除账号");
          } catch (err) {
            showAlert("err", err.message);
          }
        });
      });
      acts.appendChild(rm);
      sub.appendChild(acts);
      li.appendChild(sub);

      li.addEventListener("click", () => selectAccount(acc.id));
      list.appendChild(li);
    }
  }

  async function selectAccount(accountId) {
    if (!accountId) return;
    const changed = state.selectedAccountId !== accountId;
    state.selectedAccountId = accountId;
    renderAccounts();
    if (changed) renderWorkers();

    // 0ms optimistic switch using cached snapshot, then silently refresh live data!
    const cached = state.snapshotCache[accountId];
    if (changed && !cached) {
      state.snapshot = null;
      $("currentAccountTitle").textContent = state.accounts.find(a=>a.id===accountId)?.display_name || accountId;
      $("sampleMeta").textContent = "正在读取所选账号…";
      for (const id of ["kpiBalance","kpiRate","kpiHours","kpiCount"]) $(id).textContent = "—";
      renderGpuPills([]);
    }
    if (cached) {
      state.snapshot = cached;
      renderSnapshot();
      $("sampleMeta").textContent = `采样于 ${fmtTime(cached.sampled_at)} · 正在同步最新数据…`;
    }
    await refreshSnapshot(true);
  }

  function renderPoolStrip() {
    const pool = state.pool || {
      ready_workers_count: 0,
      direct_workers_count: 0,
      total_capacity: 0,
      active_in_flight: 0,
      queued_requests: 0,
      total_requests: 0,
    };
    $("poolReadyCount").textContent = String(pool.ready_workers_count);
    $("poolDirectCount").textContent = String(pool.direct_workers_count || 0);
    $("poolConcurrency").textContent = `${pool.active_in_flight}/${pool.total_capacity}`;
    $("poolQueued").textContent = String(pool.queued_requests);
    $("poolTotalReq").textContent = String(pool.total_requests);
    $("globalDot").classList.toggle("live", pool.ready_workers_count > 0);
  }

  function renderCluster() {
    const c = state.cluster;
    if (!c) return;
    const bar = $("clusterBar");
    const open = Boolean(state.clusterBarOpen || c.enabled || state.editingCluster);
    bar.classList.toggle("hidden", !open);
    $("toggleClusterBarBtn").setAttribute("aria-expanded", String(open));
    $("toggleClusterBarBtn").textContent = c.enabled
      ? `集群 ${c.active_replicas}/${c.target_replicas}`
      : open
      ? "集群编排 ▴"
      : "集群编排 ▾";

    const pill = $("clusterStatusPill");
    const toggleBtn = $("clusterToggleBtn");
    if (c.enabled) {
      pill.className = "pill pill-hunt";
      pill.textContent = `自动补位中 ${c.ready_replicas}/${c.target_replicas}`;
      toggleBtn.textContent = "停止集群补位";
      toggleBtn.className = "btn btn-xs btn-danger";
    } else {
      pill.className = "pill pill-muted";
      pill.textContent = "未开启";
      toggleBtn.textContent = "开启集群补位";
      toggleBtn.className = "btn btn-xs btn-hunt";
    }

    if (!state.editingCluster && document.activeElement !== $("clusterTargetInput")) {
      $("clusterTargetInput").value = String(c.target_replicas || 8);
    }
    if (!state.editingCluster && document.activeElement !== $("clusterMaxPerAccInput")) {
      $("clusterMaxPerAccInput").value = String(c.max_per_account || 2);
    }
    if (!state.editingCluster && document.activeElement !== $("clusterConcInput")) {
      $("clusterConcInput").value = String(c.max_concurrency || 1);
    }
    const gpuVal = (c.gpu_priority || ["A100", "H100"]).join(",");
    const sel = $("clusterGpuSelect");
    if (!state.editingCluster && document.activeElement !== sel && Array.from(sel.options).some((o) => o.value === gpuVal)) {
      sel.value = gpuVal;
    }

    const parts = [
      `就绪 ${c.ready_replicas} · 抢卡 ${c.hunting_replicas} · 启动中 ${c.starting_replicas}`,
      `可用账号 ${c.eligible_accounts}（可承载上限 ${c.max_cluster_capacity} 卡）`,
    ];
    if (c.last_action) parts.push(c.last_action);
    $("clusterSummaryText").textContent = parts.join(" · ");
  }

  function renderChannel() {
    const ch = state.channel;
    if (!ch) return;
    const badge = $("channelBadge");
    const btn = $("toggleChannelBtn");
    const urlText = $("channelUrlText");
    const copyUrlBtn = $("copyUrlBtn");

    if (ch.direct_mode && ch.public_url) {
      badge.className = "pill pill-ok";
      badge.textContent = "已就绪 · 内网直连";
      btn.classList.add("hidden");
      urlText.textContent = ch.public_url;
      urlText.title = ch.public_url;
      copyUrlBtn.disabled = false;
    } else if (ch.state === "open" && ch.public_url) {
      btn.classList.remove("hidden");
      badge.className = "pill pill-ok";
      badge.textContent = ch.provider === "localhost_run" ? "已开启 · 备用隧道" : "已开启";
      btn.textContent = "关闭公网渠道";
      btn.className = "btn btn-sm btn-danger btn-block";
      urlText.textContent = ch.public_url;
      urlText.title = ch.public_url;
      copyUrlBtn.disabled = false;
    } else if (ch.state === "starting") {
      btn.classList.remove("hidden");
      badge.className = "pill pill-warn";
      badge.textContent = "启动中";
      btn.textContent = "正在启动…";
      urlText.textContent = "建立隧道中…";
      copyUrlBtn.disabled = true;
    } else {
      btn.classList.remove("hidden");
      badge.className = "pill pill-muted";
      badge.textContent = "未开启";
      btn.textContent = "开启公网渠道";
      btn.className = "btn btn-sm btn-accent btn-block";
      urlText.textContent = "未开启";
      urlText.title = "";
      copyUrlBtn.disabled = true;
    }

    const mode = ch.routing_mode || "pool";
    $("modePoolBtn").classList.toggle("active", mode === "pool");
    $("modeSingleBtn").classList.toggle("active", mode === "single_account");
    $("modePoolBtn").setAttribute("aria-pressed", String(mode === "pool"));
    $("modeSingleBtn").setAttribute("aria-pressed", String(mode === "single_account"));
    $("singleAccountWrap").classList.toggle("hidden", mode !== "single_account");
    $("channelAccountSelect").value = ch.active_account_id;
    $("channelKeyText").textContent = ch.key_masked || "—";
    $("channelModelText").textContent = ch.models_csv || ch.model_alias || "—";
    $("channelModelText").title = ch.models_csv || ch.model_alias || "";
    const newApiLink = $("newApiLink");
    if (ch.new_api_url) {
      newApiLink.href = ch.new_api_url;
      newApiLink.classList.remove("hidden");
    } else {
      newApiLink.classList.add("hidden");
    }
  }

  function renderPolicy(policy) {
    if (!policy) return;
    $("idleMinutesInput").value = policy.idle_minutes;
    const btn = $("keepAliveBtn");
    const on = Boolean(policy.keep_alive);
    btn.classList.toggle("is-on", on);
    btn.setAttribute("aria-pressed", String(on));
    btn.textContent = on ? "持续在线：开" : `空闲 ${policy.idle_minutes}m 释放`;
    $("idleMinutesInput").disabled = on;
  }

  function launchHint() {
    const m = state.modelConfig;
    const model = m?.presets?.find(p => p.preset_id === $("launchModelSelect").value) || m?.active;
    const chosen = state.snapshot?.gpu_options?.find(g => g.name === state.selectedGpu);
    const hint = $("gpuHint");
    const useHint = model?.engine === "llama_cpp" && !!chosen;
    hint.className = useHint && chosen.fit === "warning" ? "launch-hint warn" : "launch-hint";
    hint.textContent = useHint ? chosen.note : "";
    $("gpuPills").querySelectorAll(".gpu-pill").forEach((btn,i)=>{
      btn.classList.toggle("warn-pill",useHint && state.snapshot?.gpu_options[i]?.fit === "warning");
    });
  }

  function renderGpuPills(gpuOptions, preferredGpu) {
    const wrap = $("gpuPills");
    wrap.innerHTML = "";
    if (!gpuOptions || gpuOptions.length === 0) {
      wrap.innerHTML = `<span class="muted small">暂无可选卡型</span>`;
      $("launchWorkerBtn").disabled = true;
      $("huntWorkerBtn").disabled = true;
      $("gpuHint").textContent = "";
      return;
    }
    $("launchWorkerBtn").disabled = false;
    $("huntWorkerBtn").disabled = false;
    const validNames = gpuOptions.filter((g) => g.selectable).map((g) => g.name);
    if (!validNames.length) {
      $("launchWorkerBtn").disabled = $("huntWorkerBtn").disabled = true;
    }
    if (!validNames.includes(state.selectedGpu)) {
      state.selectedGpu = validNames.includes(preferredGpu) ? preferredGpu : validNames[0] || gpuOptions[0].name;
      syncLaunchModelForGpu(state.selectedGpu);
    }

    for (const g of gpuOptions) {
      const b = document.createElement("button");
      const active = g.name === state.selectedGpu;
      b.type = "button";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(active));
      b.className =
        "gpu-pill" +
        (active ? " active" : "") +
        (g.fit === "warning" ? " warn-pill" : "");
      b.disabled = !g.selectable;
      b.innerHTML = `<span>${esc(g.name)}</span><span class="vram-sub">${esc(g.vram)}</span>`;
      b.addEventListener("click", () => {
        state.selectedGpu = g.name;
        syncLaunchModelForGpu(g.name);
        renderGpuPills(gpuOptions, preferredGpu);
      });
      b.addEventListener("keydown", (ev) => {
        if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(ev.key)) return;
        ev.preventDefault();
        const buttons = Array.from(wrap.querySelectorAll("button:not(:disabled)"));
        const idx = buttons.indexOf(b);
        if (idx < 0 || buttons.length < 2) return;
        const delta = ev.key === "ArrowLeft" || ev.key === "ArrowUp" ? -1 : 1;
        const target = buttons[(idx + delta + buttons.length) % buttons.length];
        target.click();
        wrap.querySelector('button[aria-checked="true"]')?.focus();
      });
      wrap.appendChild(b);
    }

    launchHint();
  }

  function renderTelemetryStrip(w) {
    if (w.phase !== "ready") return "";
    const t = w.telemetry;
    const usedGb = t && t.vram_used_mb != null ? (t.vram_used_mb / 1024).toFixed(1) : null;
    const totalGb = t && t.vram_total_mb != null ? (t.vram_total_mb / 1024).toFixed(1) : null;
    const pct =
      t && t.vram_used_mb != null && t.vram_total_mb > 0
        ? Math.min(100, Math.round((t.vram_used_mb / t.vram_total_mb) * 100))
        : 0;
    const fillCls = pct >= 92 ? "crit" : pct >= 80 ? "high" : "";

    const utilText = t && t.gpu_util_pct != null ? `${t.gpu_util_pct}%` : "—";
    const tempText = t && t.temp_c != null ? `${t.temp_c}°C` : "—";
    const healthHtml =
      t == null
        ? `<span class="muted">待采集</span>`
        : t.model_ready
        ? `<span class="pill pill-ok">${w.engine === "ssh" ? "SSH 服务正常" : "推理服务正常"}</span>`
        : `<span class="pill pill-err">服务异常</span>`;

    let idleText = w.keep_alive ? "持续在线（防断连）" : `空闲 ${w.idle_minutes}m 释放`;
    if (t && t.idle_status) {
      if (t.idle_status.keep_alive) {
        idleText = "持续在线（已同步）";
      } else if (t.idle_status.remaining_seconds != null) {
        idleText = `剩余空闲 ${fmtDuration(t.idle_status.remaining_seconds)}`;
      }
    }

    const vramLabel = usedGb && totalGb ? `${usedGb} / ${totalGb} GB (${pct}%)` : "待采集";
    const latency = w.avg_latency_ms != null ? `${(w.avg_latency_ms / 1000).toFixed(1)}s` : "—";

    return `
      <div class="monitor-strip">
        <div class="mon-cell">
          <div class="mon-label"><span>显存 VRAM</span><strong>${vramLabel}</strong></div>
          <div class="vram-bar"><div class="vram-fill ${fillCls}" style="width:${pct}%"></div></div>
        </div>
        <div class="mon-cell">
          <div class="mon-label"><span>GPU 负载 / 温度</span></div>
          <div class="mon-val">${utilText} · ${tempText}</div>
        </div>
        <div class="mon-cell">
          <div class="mon-label"><span>并发 / 处理 / 均耗</span></div>
          <div class="mon-val">${w.in_flight}/${w.max_concurrency} · ${w.served_requests}次 · ${latency}</div>
        </div>
        <div class="mon-cell">
          <div class="mon-label"><span>健康 / 释放策略</span></div>
          <div class="mon-val">${healthHtml} <span class="muted small">${idleText}</span></div>
        </div>
      </div>
    `;
  }

  function workerCardFingerprint(w) {
    return JSON.stringify([
      w.id, w.name, w.pinned, w.phase, w.busy, w.hunting, w.paused,
      w.requested_gpu, w.actual_gpu, w.high_mem, w.engine, w.model_alias,
      w.account_label, w.in_pool, w.keep_alive, w.idle_minutes,
      w.in_flight, w.max_concurrency, w.served_requests, w.avg_latency_ms,
      w.transport, w.tunnel_rtt_ms, w.allocated_at, w.created_at,
      w.hunt_attempt, w.hunt_max_attempts, w.next_attempt_at,
      w.message, w.reply_preview, w.telemetry_at, w.telemetry,
      w.active_leases, state.monitoringBusy.has(w.id),
    ]);
  }

  function formatHuntCountdown(nextAt) {
    const remain = Math.max(0, Math.ceil(Number(nextAt) - Date.now() / 1000));
    return remain > 0 ? `${remain} 秒后重试` : "申请中";
  }

  function renderWorkers(opts = {}) {
    const container = $("workersContainer");
    if (!opts.skipDashboard) Dashboard.render();
    const filtered = Dashboard.selected(
      state.workerFilter === "all"
        ? state.workers
        : state.workers.filter((w) => w.account_id === state.selectedAccountId));

    $("filterAllBtn").classList.toggle("active", state.workerFilter === "all");
    $("filterCurrentBtn").classList.toggle("active", state.workerFilter === "current");
    $("filterAllBtn").setAttribute("aria-pressed", String(state.workerFilter === "all"));
    $("filterCurrentBtn").setAttribute("aria-pressed", String(state.workerFilter === "current"));

    const hasStoppable = state.workers.some((w) => w.hunting || ["ready", "offline"].includes(w.phase));
    $("stopAllBtn").classList.toggle("hidden", !hasStoppable && !state.cluster?.enabled);

    if (filtered.length === 0) {
      container.innerHTML = '<div class="empty-state"></div>';
      const empty = container.firstChild;
      if (!Dashboard.classic && Dashboard.hasActiveFilters?.()) {
        empty.append(document.createTextNode("当前筛选条件下没有匹配的实例。 "));
        const clearBtn = document.createElement("button");
        clearBtn.type = "button";
        clearBtn.className = "btn btn-xs btn-secondary";
        clearBtn.textContent = "清空筛选";
        clearBtn.addEventListener("click", () => Dashboard.clearFilters());
        empty.append(clearBtn);
      } else {
        empty.textContent = state.workers.length ? "当前视图没有活动实例，可展开下方历史记录查看。" : "暂无受管 GPU 实例。";
        if (!Dashboard.classic) {
          const link = document.createElement("a");
          link.href = "#accounts";
          link.textContent = state.accounts.length ? " 前往启动 GPU" : " 前往添加 Google 账号";
          empty.append(link);
        }
      }
      return;
    }

    const focused = document.activeElement;
    const restore = [focused?.closest("[data-worker-id]")?.dataset.workerId, focused?.dataset.act];
    const existingCards = new Map();
    const existingHeads = new Map();
    for (const child of Array.from(container.children)) {
      if (child.dataset.workerId) existingCards.set(child.dataset.workerId, child);
      else if (child.dataset.groupHead) existingHeads.set(child.dataset.groupHead, child);
    }

    const groupCounts = {};
    if (!Dashboard.classic) {
      for (const w of filtered) {
        const g = Dashboard.group(w);
        groupCounts[g] = (groupCounts[g] || 0) + 1;
      }
    }

    const next = [];
    const nowSec = Math.floor(Date.now() / 1000);
    let lastGroup = null;
    for (const w of filtered) {
      if (!Dashboard.classic) {
        const g = Dashboard.group(w);
        if (g !== lastGroup) {
          lastGroup = g;
          const headText = `${Dashboard.groupLabels[g] || g} (${groupCounts[g]})`;
          let head = existingHeads.get(g);
          if (!head) {
            head = document.createElement("div");
            head.dataset.groupHead = g;
          }
          head.className = `worker-group-head group-${g}`;
          if (head.textContent !== headText) head.textContent = headText;
          next.push(head);
        }
      }

      const previous = existingCards.get(w.id);
      const fingerprint = workerCardFingerprint(w);
      if (previous && previous.fingerprint === fingerprint) {
        next.push(previous);
        continue;
      }
      const [phaseLabel, phaseCls] = phaseMeta(w.phase, w);
      const card = document.createElement("div");
      card.dataset.workerId = w.id;
      card.fingerprint = fingerprint;
      card.className =
        "worker-card" +
        (w.phase === "ready" ? " is-ready" : "") +
        (w.phase === "failed" || w.phase === "offline" ? " is-error" : "");

      const isStarting = ["allocating", "preparing", "loading", "reconnecting", "stopping"].includes(w.phase);
      const policyLocked = Boolean(w.busy || isStarting);
      const canRestart = !w.busy && ["stopped", "failed", "offline", "idle"].includes(w.phase);
      const canStop = !w.busy && ["ready", "offline"].includes(w.phase);
      const canCancelHunt = Boolean(w.hunting);
      const canMonitor = !w.busy && w.phase === "ready" && !state.monitoringBusy.has(w.id);
      const canRemove = !w.busy && !w.paused && w.phase !== "ready";
      const startedTs = w.phase === "ready" ? w.allocated_at : (isStarting ? (w.allocated_at || w.created_at) : null);
      const durationLabel = w.phase === "ready" ? "运行" : "已进行";
      const uptimeHtml = startedTs
        ? `<span class="muted small">${durationLabel} <span data-started-at="${Number(startedTs)}">${fmtDuration(Math.max(0, nowSec - startedTs))}</span></span>`
        : "";
      const huntCountdownHtml = w.phase === "hunting" && w.next_attempt_at
        ? `<span class="pill pill-hunt" data-next-at="${Number(w.next_attempt_at)}">${formatHuntCountdown(w.next_attempt_at)}</span>`
        : "";

      const transportBadge =
        w.phase === "ready"
          ? w.transport === "direct_ws"
            ? `<span class="pill pill-direct" title="直连 WebSocket 隧道">${
                w.tunnel_rtt_ms != null ? `直连 ${Math.round(w.tunnel_rtt_ms)}ms` : "直连"
              }</span>`
            : `<span class="pill pill-muted" title="标准 CLI 转发">标准链路</span>`
          : "";

      const badgeClass =
        w.engine === "ssh"
          ? "pill-ok"
          : w.engine === "flashhead" || w.engine === "joyai"
          ? "pill-ok"
          : w.engine === "tts"
          ? "pill-warn"
          : w.engine === "laya"
          ? "pill-hunt"
          : "pill-muted";
      const modelBadge = w.model_alias
        ? `<span class="pill ${badgeClass}" title="绑定模型（${esc(w.engine || "llama_cpp")}）">${esc(w.model_alias)}</span>`
        : "";
      const leases = w.active_leases || [];
      const hasExclusive = leases.some((item) => item.exclusive);
      const leaseBadge = leases.map((item) =>
        `<span class="pill pill-warn">${item.lease_type === "ssh" ? "SSH" : "API"}${item.exclusive ? "独占" : "共享"} · ${esc(item.assignee_name)}${item.ssh_port ? ` :${Number(item.ssh_port)}` : ""}</span>`
      ).join("");

      card.innerHTML = `
        <div class="worker-head">
          <div class="worker-id-group">
            <strong class="worker-name">${w.pinned ? "★ " : ""}${esc(w.name || "")}</strong>
            <span class="worker-gpu-tag">${esc(w.requested_gpu)}${w.high_mem ? " HM" : ""}</span>
            ${modelBadge}
            ${leaseBadge}
            <span class="pill pill-status ${phaseCls}">${esc(phaseLabel)}</span>
            ${huntCountdownHtml}
            ${transportBadge}
            <span class="worker-code">${esc(w.id)}</span>
            <span class="pill pill-muted">${esc(w.account_label)}</span>
            ${uptimeHtml}
          </div>
          <div class="worker-btns">
            <button class="btn btn-xs btn-pool ${w.in_pool ? "is-on" : ""}" data-act="pool" type="button" ${hasExclusive || policyLocked ? "disabled" : ""}>
              ${w.in_pool ? "池内" : "池外"}
            </button>
            <button class="btn btn-xs btn-keepalive ${w.keep_alive ? "is-on" : ""}" data-act="keepalive" type="button" ${policyLocked ? "disabled" : ""}>
              ${w.keep_alive ? "持续在线" : `空闲 ${Number(w.idle_minutes)}m`}
            </button>
            ${canCancelHunt ? `<button class="btn btn-xs btn-danger" data-act="cancel-hunt" type="button">取消抢卡</button>` : ""}
            ${w.phase === "ready" && !hasExclusive ? `<button class="btn btn-xs btn-secondary" data-act="lease" type="button">分配成员</button>` : ""}
            ${leases.map((item) => `<button class="btn btn-xs btn-danger" data-act="revoke-lease" type="button">收回${leases.length > 1 ? " · " + esc(item.assignee_name) : "租约"}</button>`).join("")}
            ${w.phase === "ready" && w.engine === "joyai" ? `<a class="btn btn-xs btn-primary" href="/v1/v2v/${encodeURIComponent(w.id)}/?mode=character-replacement" target="_blank" rel="noopener">V2V 实时编辑 Pro</a>` : ""}
            ${w.phase === "ready" ? `<button class="btn btn-xs btn-secondary" data-act="monitor" type="button" ${canMonitor ? "" : "disabled"}>${state.monitoringBusy.has(w.id) ? "采集中…" : "刷新监控"}</button>` : ""}
            ${canRestart ? `<button class="btn btn-xs btn-primary" data-act="restart" type="button">重连/启动</button>` : ""}
            ${canStop ? `<button class="btn btn-xs btn-danger" data-act="stop" type="button">停止</button>` : ""}
            <button class="btn btn-xs btn-ghost" data-act="rename" type="button" title="修改实例名称">改名</button>
            <button class="btn btn-xs btn-ghost" data-act="pin" type="button" aria-pressed="${Boolean(w.pinned)}" title="${w.pinned ? "取消置顶" : "置顶显示"}">${w.pinned ? "取消置顶" : "置顶"}</button>
            <button class="btn btn-xs btn-ghost" data-act="logs" type="button">日志</button>
            ${canRemove ? `<button class="btn btn-xs btn-ghost" data-act="remove" type="button">移除</button>` : ""}
          </div>
        </div>
        ${renderTelemetryStrip(w)}
        <div class="worker-sub">
          <span>硬件：<strong>${w.phase === "ready" || w.busy ? esc(w.actual_gpu || "待分配") : ["offline", "failed"].includes(w.phase) ? "请核对释放状态" : "未运行"}</strong></span>
          <span>状态：<strong>${esc(w.message || "—")}</strong></span>
          ${w.phase === "ready" && w.telemetry_at ? `<span>GPU 采样 ${fmtTime(w.telemetry_at)} <b data-sample="${Number(w.telemetry_at)}"></b></span>` : ""}
        </div>
        ${w.reply_preview ? `<div class="worker-reply">自检回答：${esc(w.reply_preview)}</div>` : ""}
      `;

      const leaseBtn = card.querySelector('[data-act="lease"]');
      if (leaseBtn) {
        leaseBtn.addEventListener("click", () => openLeaseModal(w));
      }

      card.querySelectorAll('[data-act="revoke-lease"]').forEach((revokeBtn, index) => {
        revokeBtn.addEventListener("click", async () => {
          const item = leases[index];
          const returnToPool = item.exclusive && item.lease_type === "api" && leases.length === 1;
          const suffix = returnToPool ? "并将实例归还公共池" : "";
          const ok = await window.PanelUI.confirm({
            title: "收回租约",
            message: `确认立即收回「${item.assignee_name}」的租约${suffix}吗？`,
            confirmText: "确认收回",
            danger: true,
          });
          if (!ok) return;
          await withBusy(revokeBtn, async () => {
            try {
              const res = await api(`/api/leases/${encodeURIComponent(item.id)}?return_to_pool=${returnToPool}`, { method: "DELETE" });
              showToast(res.message || "已收回租约");
              await pollWorkers();
            } catch (err) {
              showToast(err.message);
            }
          });
        });
      });

      const poolBtn = card.querySelector('[data-act="pool"]');
      poolBtn.addEventListener("click", () => withBusy(poolBtn, async () => {
        try {
          const res = await api(`/api/workers/${encodeURIComponent(w.id)}/policy`, {
            method: "PUT",
            body: JSON.stringify({ in_pool: !w.in_pool }),
          });
          state.workers = res.workers;
          state.pool = res.pool;
          renderPoolStrip();
          renderWorkers();
          showToast(w.in_pool ? `${w.id} 已移出并发池` : `${w.id} 已加入并发池`);
        } catch (err) {
          showAlert("err", err.message);
        }
      }));

      const keepBtn = card.querySelector('[data-act="keepalive"]');
      keepBtn.addEventListener("click", () => withBusy(keepBtn, async () => {
        try {
          const res = await api(`/api/workers/${encodeURIComponent(w.id)}/policy`, {
            method: "PUT",
            body: JSON.stringify({ keep_alive: !w.keep_alive }),
          });
          state.workers = res.workers;
          state.pool = res.pool;
          renderPoolStrip();
          renderWorkers();
          showToast(res.message);
        } catch (err) {
          showAlert("err", err.message);
        }
      }));

      const cancelHuntBtn = card.querySelector('[data-act="cancel-hunt"]');
      if (cancelHuntBtn) {
        cancelHuntBtn.addEventListener("click", () => withBusy(cancelHuntBtn, async () => {
          try {
            const res = await api(`/api/workers/${encodeURIComponent(w.id)}/cancel-hunt`, { method: "POST" });
            state.workers = res.workers;
            state.pool = res.pool;
            state.accounts = res.accounts;
            state._accountsSig = JSON.stringify(state.accounts);
            renderAll();
            showToast(`已请求取消抢卡 ${w.id}`);
          } catch (err) {
            showAlert("err", err.message);
          }
        }));
      }

      const monBtn = card.querySelector('[data-act="monitor"]');
      if (monBtn) {
        monBtn.addEventListener("click", () => probeWorkerMonitor(w.id));
      }

      const restartBtn = card.querySelector('[data-act="restart"]');
      if (restartBtn) {
        restartBtn.addEventListener("click", () => withBusy(restartBtn, async () => {
          try {
            const res = await api(`/api/workers/${encodeURIComponent(w.id)}/restart`, { method: "POST" });
            state.workers = res.workers;
            state.pool = res.pool;
            state.accounts = res.accounts;
            state._accountsSig = JSON.stringify(state.accounts);
            state.expandedLogs.add(w.id);
            renderAll();
            showToast(`已重新启动 ${w.id}`);
          } catch (err) {
            showAlert("err", err.message);
          }
        }));
      }

      const stopBtn = card.querySelector('[data-act="stop"]');
      if (stopBtn) {
        stopBtn.addEventListener("click", () => Operations.stopOne(w.id));
      }

      const renameBtn = card.querySelector('[data-act="rename"]');
      if (renameBtn) {
        renameBtn.addEventListener("click", async () => {
          const nextName = await window.PanelUI.prompt({
            title: "修改实例名称",
            message: `为实例 ${w.id} 设置自定义名称（留空恢复默认显示）：`,
            defaultValue: w.name || "",
            placeholder: "例如：主推理节点",
            confirmText: "保存名称",
          });
          if (nextName === null) return;
          await withBusy(renameBtn, async () => {
            try {
              await api(`/api/workers/${encodeURIComponent(w.id)}/details`, {
                method: "PATCH",
                body: JSON.stringify({ name: nextName.trim() }),
              });
              showToast("名称已保存");
              await pollWorkers();
            } catch (err) {
              showAlert("err", err.message);
            }
          });
        });
      }

      const pinBtn = card.querySelector('[data-act="pin"]');
      if (pinBtn) {
        pinBtn.addEventListener("click", () => withBusy(pinBtn, async () => {
          try {
            await api(`/api/workers/${encodeURIComponent(w.id)}/details`, {
              method: "PATCH",
              body: JSON.stringify({ pinned: !w.pinned }),
            });
            showToast(w.pinned ? "已取消置顶" : "已置顶");
            await pollWorkers();
          } catch (err) {
            showAlert("err", err.message);
          }
        }));
      }

      const trigger = card.querySelector('[data-act="logs"]');
      trigger.addEventListener("click", () => Dashboard.showLogs(w, trigger));

      const rmBtn = card.querySelector('[data-act="remove"]');
      if (rmBtn) {
        rmBtn.addEventListener("click", async () => {
          const ok = await window.PanelUI.confirm({
            title: "移除实例记录",
            message: `确定从控制台移除实例记录「${w.name || w.id}」吗？`,
            confirmText: "确认移除",
            danger: true,
          });
          if (!ok) return;
          await withBusy(rmBtn, async () => {
            try {
              const res = await api(`/api/workers/${encodeURIComponent(w.id)}`, { method: "DELETE" });
              state.workers = res.workers;
              state.pool = res.pool;
              state.accounts = res.accounts;
              state._accountsSig = JSON.stringify(state.accounts);
              state.expandedLogs.delete(w.id);
              renderAll();
              showToast(`已移除 ${w.id}`);
            } catch (err) {
              showAlert("err", err.message);
            }
          });
        });
      }

      next.push(card);
    }

    for (const [index, el] of next.entries()) {
      const current = container.children[index];
      if (el === current) continue;
      if (current && el.dataset.workerId && current.dataset.workerId === el.dataset.workerId) {
        current.replaceWith(el);
      } else {
        container.insertBefore(el, current || null);
      }
    }
    while (container.children.length > next.length) container.lastElementChild.remove();
    if (restore[0] && restore[1] && !focused.isConnected) {
      const card = next.find((c) => c.dataset.workerId === restore[0]);
      Array.from(card?.querySelectorAll("button") || []).find((btn) => btn.dataset.act === restore[1])?.focus({ preventScroll: true });
    }
  }

  async function probeWorkerMonitor(workerId) {
    state.monitoringBusy.add(workerId);
    renderWorkers();
    try {
      const res = await api(`/api/workers/${encodeURIComponent(workerId)}/monitor`, { method: "POST" });
      state.workers = res.workers;
      state.pool = res.pool;
      showToast(`已刷新 ${workerId} 监控数据`);
    } catch (err) {
      showAlert("err", err.message);
    } finally {
      state.monitoringBusy.delete(workerId);
      renderPoolStrip();
      renderWorkers();
    }
  }

  function renderTabs() {
    const instCount = state.snapshot?.instances?.length || 0;
    const sampleCount = state.snapshot?.samples?.length || 0;
    $("tabInstancesBtn").textContent = `Google 实时实例 (${instCount})`;
    $("tabSamplesBtn").textContent = `近期 CU 采样 (${sampleCount})`;
    $("tabInstancesBtn").classList.toggle("active", state.activeTab === "instances");
    $("tabSamplesBtn").classList.toggle("active", state.activeTab === "samples");
    $("tabInstancesBtn").setAttribute("aria-selected", String(state.activeTab === "instances"));
    $("tabSamplesBtn").setAttribute("aria-selected", String(state.activeTab === "samples"));
    $("tabInstancesPanel").classList.toggle("hidden", state.activeTab !== "instances");
    $("tabSamplesPanel").classList.toggle("hidden", state.activeTab !== "samples");
  }

  function renderInstances() {
    const snap = state.snapshot;
    const tbody = $("instancesBody");
    tbody.innerHTML = "";
    if (!snap || !snap.instances || snap.instances.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">当前账号无活动实例</td></tr>`;
      return;
    }
    const nowSec = Math.floor(Date.now() / 1000);
    for (const inst of snap.instances) {
      const tr = document.createElement("tr");
      const elapsed = Math.max(0, nowSec - inst.started_at);
      const badge = inst.is_dedicated_session
        ? `<span class="pill pill-ok">${esc(inst.session_name || "本项目受管")}</span>`
        : `<span class="pill pill-muted">外部实例</span>`;
      const timePrefix = inst.time_source === "created" ? "已运行" : "已观测";
      tr.innerHTML = `
        <td><strong>${esc(inst.accelerator)}</strong></td>
        <td>${esc(inst.machine_shape)}</td>
        <td>${badge}</td>
        <td>${timePrefix} <span data-started-at="${Number(inst.started_at)}">${fmtDuration(elapsed)}</span></td>
      `;
      tbody.appendChild(tr);
    }
  }

  function renderSamples(samples) {
    const tbody = $("samplesBody");
    tbody.innerHTML = "";
    if (!samples || samples.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">暂无采样记录</td></tr>`;
      return;
    }
    for (const s of samples) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${fmtTime(s.at)}</td>
        <td>${Number(s.balance).toFixed(2)}</td>
        <td>${Number(s.rate).toFixed(2)}</td>
        <td>${s.count}</td>
      `;
      tbody.appendChild(tr);
    }
  }

  function renderSnapshot() {
    const snap = state.snapshot;
    if (!snap) return;

    const accObj = state.accounts.find((a) => a.id === snap.account_id);
    $("currentAccountTitle").textContent = (accObj && accObj.display_name) || snap.account_label || snap.account_id;
    if (snap.ok) {
      $("sampleMeta").textContent = `采样于 ${fmtTime(snap.sampled_at)}`;
      showAlert(null, "");
    } else {
      const cachedTime = snap.sampled_at ? `缓存于 ${fmtTime(snap.sampled_at)}` : "无缓存";
      $("sampleMeta").textContent = `采样失败 · ${cachedTime}`;
      showAlert("warn", snap.error);
    }

    $("kpiBalance").textContent = snap.balance != null ? Number(snap.balance).toFixed(2) : "—";
    $("kpiBalanceSub").textContent = snap.stale ? "缓存数据" : "Google 实时余额";
    $("kpiRate").textContent = snap.rate != null ? Number(snap.rate).toFixed(2) : "—";
    $("kpiRateSub").textContent = snap.rate > 0 ? "计费中" : "当前未消耗 CU";

    if (snap.estimated_hours_remaining != null) {
      $("kpiHours").textContent = `${snap.estimated_hours_remaining} h`;
      $("kpiBudgetSub").textContent = `2,000 CU 约 ${snap.budget_2000_hours} h`;
    } else if (snap.balance != null && Number(snap.rate) > 0) {
      const est = (Number(snap.balance) / Number(snap.rate)).toFixed(1);
      const b2k = (2000 / Number(snap.rate)).toFixed(1);
      $("kpiHours").textContent = `${est} h`;
      $("kpiBudgetSub").textContent = `2,000 CU 约 ${b2k} h`;
    } else {
      $("kpiHours").textContent = "待测算";
      $("kpiBudgetSub").textContent = "启动 GPU 获取费率后估算";
    }

    $("kpiCount").textContent = snap.assignments_count != null ? String(snap.assignments_count) : "—";
    const readyCount = state.workers.filter((w) => w.account_id === snap.account_id && w.phase === "ready").length;
    $("kpiDedicatedSub").textContent = `受管就绪 ${readyCount} 台`;

    renderPolicy(snap.policy);
    renderGpuPills(snap.gpu_options, snap.policy?.preferred_gpu);
    renderInstances();
    renderSamples(snap.samples);
    renderTabs();
  }

  function renderNotify() {
    const n = state.notify;
    if (!n) return;
    $("barkStatusText").textContent = n.configured
      ? `已配置 (${n.url_masked})`
      : "未配置";
  }

  function recommendedConcurrencyFor(gpu, modelPreset) {
    return Workflows.recommend(state, gpu, modelPreset);
  }

  function syncLaunchModelForGpu(gpu) {
    const lSel = $("launchModelSelect");
    const recommended = state.modelConfig?.default_presets?.[gpu] || "default";
    let target = "default";
    if (lSel && lSel.options.length > 0) {
      target = Array.from(lSel.options).some(o => o.value === recommended) ? recommended : "default";
      lSel.value = target;
      state.selectedLaunchModel = target;
    }
    const concEl = $("maxConcInput");
    if (concEl && document.activeElement !== concEl) {
      concEl.value = String(recommendedConcurrencyFor(gpu, target));
    }
  }

  function renderModelConfig() {
    const m = state.modelConfig;
    if (!m || !m.active) return;
    const sel = $("modelPresetSelect");
    const lSel = $("launchModelSelect");
    const active = m.active;
    const presets = m.presets || [];
    if (sel.options.length === 0) {
      for (const p of presets) {
        if ((p.engine || "llama_cpp") !== "llama_cpp") continue;
        const opt = document.createElement("option");
        opt.value = p.preset_id;
        opt.textContent = p.name || p.alias;
        sel.appendChild(opt);
      }
      const customOpt = document.createElement("option");
      customOpt.value = "custom";
      customOpt.textContent = "自定义 HuggingFace GGUF…";
      sel.appendChild(customOpt);
    }
    if (lSel && document.activeElement !== lSel) {
      const sig = `${active.preset_id}:${active.alias}:${presets.map((p) => p.preset_id).join(",")}`;
      if (lSel.dataset.sig !== sig) {
        const prevVal = state.selectedLaunchModel || lSel.value;
        lSel.innerHTML = "";
        const defOpt = document.createElement("option");
        defOpt.value = "default";
        defOpt.textContent = `默认 · ${active.alias}`;
        lSel.appendChild(defOpt);
        for (const p of presets) {
          if (p.preset_id === active.preset_id && p.alias === active.alias) continue;
          const opt = document.createElement("option");
          opt.value = p.preset_id;
          opt.textContent = p.name || p.alias;
          lSel.appendChild(opt);
        }
        lSel.dataset.sig = sig;
        if (prevVal && Array.from(lSel.options).some((o) => o.value === prevVal)) {
          lSel.value = prevVal;
        } else {
          syncLaunchModelForGpu(state.selectedGpu);
        }
      }
    }
    const isPreset = presets.some((p) => p.preset_id === active.preset_id);
    if (document.activeElement !== sel) {
      sel.value = isPreset ? active.preset_id : "custom";
    }
    const rSel = $("modelReasoningSelect");
    if (document.activeElement !== rSel) {
      rSel.value = active.reasoning === "off" ? "off" : active.reasoning_effort || "low";
    }
    const showCustom = sel.value === "custom";
    $("customModelFields").classList.toggle("hidden", !showCustom);
    if (showCustom) {
      if (document.activeElement !== $("modelAliasInput")) $("modelAliasInput").value = active.alias || "";
      if (document.activeElement !== $("modelRepoInput")) $("modelRepoInput").value = active.repo || "";
      if (document.activeElement !== $("modelFileInput")) $("modelFileInput").value = active.filename || "";
      if ($("modelLoraInput") && document.activeElement !== $("modelLoraInput")) $("modelLoraInput").value = active.lora_file || "";
      if (document.activeElement !== $("modelOffloadInput")) $("modelOffloadInput").value = active.offload_pattern || "";
    }
    $("modelStatusText").textContent = `当前：${active.alias}`;
  }

  function renderAll() {
    renderAccounts();
    renderPoolStrip();
    renderCluster();
    renderChannel();
    renderModelConfig();
    renderNotify();
    renderWorkers();
  }

  function applyPanel(res) {
    const busy = state.workers.some(w => w.busy);
    for (const key of ["workers", "pool", "cluster", "channel", "accounts", "summary", "model_availability"]) {
      if (res[key]) state[key] = res[key];
    }
    state.synced = Date.now();
    state.stale = false;
    if (!state.accounts.some(a => a.id === state.selectedAccountId)) {
      state.selectedAccountId = state.accounts[0]?.id || "";
      state.snapshot = null;
    }
    const nextAccountsSig = JSON.stringify(state.accounts);
    if (nextAccountsSig !== state._accountsSig) {
      state._accountsSig = nextAccountsSig;
      renderAccounts();
    }
    renderPoolStrip();
    renderCluster();
    renderChannel();
    renderWorkers();
    Dashboard.clock();
    if (busy && !state.workers.some(w => w.busy)) void refreshSnapshot(true);
  }

  async function pollWorkers() {
    if (!state.loaded) return;
    const version = ++state.pollVersion;
    state.polling = true;
    const before = state.seq;
    try {
      const ids = [...state.expandedLogs].join(",");
      const res = await api(`/api/workers?log_workers=${encodeURIComponent(ids)}`,{signal:AbortSignal.timeout(12000)});
      if (version !== state.pollVersion) return;
      if (state.streaming && state.seq !== before) {
        for (const w of state.workers) {
          const row = res.workers.find(item=>item.id===w.id);
          if (row) {w.logs = row.logs; w.message = row.message;}
        }
        Dashboard.render();
        return;
      }
      applyPanel(res);
    } catch {
      if (version===state.pollVersion) {
        state.stale = true;
        Dashboard.render();
        Dashboard.clock();
      }
    } finally {
      if (version === state.pollVersion) state.polling = false;
    }
  }

  function disconnect() {
    state.feed?.close();
    state.feed = null;
    state.streaming = false;
    clearTimeout(state.retry);
    clearTimeout(state.watchdog);
  }

  function connect() {
    disconnect();
    if (!state.loaded || document.hidden || Dashboard.classic || document.body.dataset.polling || !window.EventSource) return;
    const feed = state.feed = new EventSource("/api/events");
    const fail = () => {
      if (state.feed !== feed) return;
      disconnect();
      state.stale = true;
      Dashboard.render();
      Dashboard.clock();
      if (!state.polling) void pollWorkers();
      state.delay = Math.min(30000,(state.delay || 1000)*2);
      state.retry = setTimeout(connect,state.delay);
    };
    const watch = () => {
      clearTimeout(state.watchdog);
      state.watchdog = setTimeout(fail,35000);
    };
    watch();
    feed.onerror = fail;
    feed.onmessage = e => {
      if (feed !== state.feed) return;
      watch();
      let payload;
      try {
        payload = JSON.parse(e.data);
      } catch {
        return fail();
      }
      const { kind, epoch, seq, data } = payload || {};
      const full = kind === "snapshot";
      if (!full && (state.epoch !== epoch || seq !== state.seq + Number(kind === "delta"))) return fail();
      if (kind === "heartbeat") {
        state.synced = Date.now();
        return;
      }
      if (!data || typeof data !== "object") return fail();
      state.streaming = true;
      state.delay = 1000;
      state.epoch = epoch;
      state.seq = seq;
      // Messages and connection details are deliberately absent from the stream.
      // Fetch them on a phase/endpoint change without polling on every telemetry tick.
      const phases = new Map(state.workers.map(w => [w.id,w.phase]));
      const needDetails = data.workers?.some(w=>phases.get(w.id)!==w.phase)
        || (data.channel && data.channel.state !== state.channel?.state);
      for (const key of ["accounts","workers"]) {
        if (!data[key]) continue;
        const old = new Map(state[key].map(row => [row.id,row]));
        const merged = full ? new Map() : new Map(old);
        for (const row of data[key]) merged.set(row.id, {...old.get(row.id), ...row});
        for (const id of data["removed_"+key] || []) merged.delete(id);
        data[key] = [...merged.values()];
      }
      for (const key of ["pool","cluster","channel"]) {
        if (data[key]) data[key] = {...state[key], ...data[key]};
      }
      applyPanel(data);
      if (needDetails && !state.polling) void pollWorkers();
    };
  }

  async function refreshSnapshot(silent = false) {
    const accountId = state.selectedAccountId;
    if (!accountId) return;
    if (!silent) $("refreshBtn").disabled = true;
    try {
      const snap = await api(`/api/accounts/${encodeURIComponent(accountId)}/snapshot`);
      state.snapshotCache[accountId] = snap;
      const idx = state.accounts.findIndex((a) => a.id === accountId);
      if (idx >= 0) {
        if (snap.account_label) state.accounts[idx].label = snap.account_label;
        if (snap.balance != null) state.accounts[idx].last_balance = Number(snap.balance);
        if (snap.rate != null) state.accounts[idx].last_rate = Number(snap.rate);
        if (snap.assignments_count != null) state.accounts[idx].last_count = Number(snap.assignments_count);
        if (snap.sampled_at) state.accounts[idx].last_sampled_at = snap.sampled_at;
        // Recompute sidebar summary immediately
        state.summary = {
          total_accounts: state.accounts.length,
          total_balance_cu: state.accounts.reduce((s, a) => s + (a.last_balance != null ? Number(a.last_balance) : 0), 0),
          total_rate_hourly: state.accounts.reduce((s, a) => s + (a.last_rate != null ? Number(a.last_rate) : 0), 0),
          total_active_instances: state.accounts.reduce((s, a) => s + (a.last_count != null ? Number(a.last_count) : 0), 0),
        };
        renderAccounts();
      }
      if (state.selectedAccountId !== accountId) return;
      state.snapshot = snap;
      if (snap.pool) state.pool = snap.pool;
      renderPoolStrip();
      renderSnapshot();
    } catch (err) {
      if (!silent) showAlert("err", err.message);
    } finally {
      if (!silent) $("refreshBtn").disabled = false;
    }
  }

  async function refreshAllAccounts() {
    const btn = $("refreshAllBtn");
    if (btn.disabled) return;
    btn.disabled = true;
    btn.textContent = "刷新中…";
    Dashboard.setCuRefreshing?.(true);
    try {
      const res = await api("/api/accounts/refresh-all", { method: "POST" });
      state.accounts = res.accounts;
      state._accountsSig = JSON.stringify(state.accounts);
      state.summary = res.summary;
      for (const [aid, snap] of Object.entries(res.snapshots || {})) {
        state.snapshotCache[aid] = snap;
      }
      renderAccounts();
      Dashboard.render();
      if (state.selectedAccountId && state.snapshotCache[state.selectedAccountId]) {
        state.snapshot = state.snapshotCache[state.selectedAccountId];
        renderSnapshot();
      }
      const failed = Object.values(res.snapshots || {}).filter(s => !s.ok).length;
      showToast(failed ? `刷新完成 · ${failed} 个账号采样失败` : `已刷新全部 ${state.accounts.length} 个账号`);
    } catch (err) {
      showAlert("err", err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "全刷";
      Dashboard.setCuRefreshing?.(false);
    }
  }

  function showAuthGate(errMsg = "") {
    state.loaded = false;
    state.session++;
    state.pollVersion++;
    state.polling = false;
    state.delay = 1000;
    state.epoch = null;
    state.seq = 0;
    disconnect();
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }

    // Wipe sensitive state and DOM in-place without reloading (preserves errMsg)
    state.accounts = [];
    state._accountsSig = "";
    state.summary = null;
    state.workers = [];
    state.pool = null;
    state.cluster = null;
    state.channel = null;
    state.modelConfig = null;
    state.notify = null;
    state.snapshot = null;
    state.snapshotCache = {};
    state.model_availability = null;
    state.selectedAccountId = "";
    state.oauthSession = null;
    state.expandedLogs.clear();
    state.monitoringBusy.clear();

    Dashboard.reset();
    if ($("oauthModal")?.open) $("oauthModal").close();
    if ($("leaseModal")?.open) $("leaseModal").close();
    $("workersContainer").replaceChildren();
    $("accountList").replaceChildren();
    $("channelAccountSelect").replaceChildren();
    $("instancesBody").replaceChildren();
    $("samplesBody").replaceChildren();
    if ($("launchModelSelect")) {
      $("launchModelSelect").dataset.sig = "";
      $("launchModelSelect").replaceChildren();
    }
    if ($("modelPresetSelect")) $("modelPresetSelect").replaceChildren();
    $("currentAccountTitle").textContent = "";
    $("sampleMeta").textContent = "";
    $("channelUrlText").textContent = "未开启";
    $("channelKeyText").textContent = "—";
    $("channelModelText").textContent = "—";
    $("logText").textContent = "";
    showAlert(null, "");
    document.querySelectorAll("input, textarea").forEach((el) => {
      if (el.id === "authKeyInput") return;
      if (el.type === "checkbox" || el.type === "radio") el.checked = el.defaultChecked;
      else el.value = el.defaultValue;
    });

    const shell = document.querySelector(".shell");
    shell.inert = true;
    shell.hidden = true;

    $("authGate").classList.remove("hidden");
    const errEl = $("authError");
    if (errMsg) {
      errEl.textContent = errMsg;
      errEl.classList.remove("hidden");
    } else {
      errEl.classList.add("hidden");
    }
    setTimeout(() => $("authKeyInput").focus(), 50);
  }

  function hideAuthGate() {
    const shell = document.querySelector(".shell");
    shell.hidden = false;
    shell.inert = false;
    $("authGate").classList.add("hidden");
    $("authKeyInput").value = "";
    $("authError").classList.add("hidden");
  }

  async function bootstrapApp() {
    const auth = await api("/api/auth/status");
    $("logoutBtn").classList.toggle("hidden", !auth.auth_required);
    if (auth.auth_required && !auth.authenticated) {
      showAuthGate();
      return;
    }
    hideAuthGate();
    await loadInitialState();
  }

  async function loadInitialState() {
    const data = await api("/api/state?log_workers=");
    state.model_availability = data.model_availability;
    state.loaded = true;
    state.synced = Date.now();
    state.stale = false;
    state.accounts = data.accounts;
    state._accountsSig = JSON.stringify(state.accounts);
    state.summary = data.summary || null;
    state.workers = data.workers || [];
    state.pool = data.pool;
    state.cluster = data.cluster || null;
    state.channel = data.channel;
    state.modelConfig = data.model || null;
    state.notify = data.notify || null;
    $("logoutBtn").classList.toggle("hidden", !data.auth_required);
    if (!state.accounts.some((a) => a.id === state.selectedAccountId)) {
      state.selectedAccountId = state.accounts[0]?.id || "";
    }
    renderAll();
    if (state.selectedAccountId) {
      void refreshAllAccounts();
    } else {
      $("currentAccountTitle").textContent = "尚未添加账号";
      $("sampleMeta").textContent = "请点击左侧「+ 添加」授权 Google 账号";
    }
    connect();
    Dashboard.clock();
    if (!state.pollTimer) {
      state.pollTimer = setInterval(() => {
        if (navigator.onLine && !document.hidden && !state.polling && (!state.streaming || state.expandedLogs.size)) void pollWorkers();
      }, 2500);
    }
  }

  async function saveAccountPolicy(patch) {
    try {
      const res = await api(`/api/accounts/${encodeURIComponent(state.selectedAccountId)}/policy`, {
        method: "PUT",
        body: JSON.stringify(patch),
      });
      if (state.snapshot) {
        state.snapshot.policy = {
          idle_minutes: res.idle_minutes,
          keep_alive: res.keep_alive,
          preferred_gpu: res.preferred_gpu,
        };
      }
      renderPolicy(state.snapshot.policy);
      showToast(res.message);
    } catch (err) {
      showAlert("err", err.message);
    }
  }

  function setOauthFeedback(kind, msg) {
    const el = $("oauthFeedback");
    if (!msg) {
      el.classList.add("hidden");
      return;
    }
    el.className = `alert alert-${kind}`;
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  let oauthOpener = null;

  function openOauthModal() {
    oauthOpener = document.activeElement;
    state.oauthSession = null;
    $("authUrlBox").value = "";
    $("callbackUrlInput").value = "";
    $("copyAuthUrlBtn").disabled = true;
    $("submitCallbackBtn").disabled = true;
    $("addNextAccountBtn").classList.add("hidden");
    $("openAuthUrlLink").href = "#";
    $("openAuthUrlLink").classList.add("disabled-link");
    $("oauthExpiryText").textContent = "";
    setOauthFeedback(null, "");
    const dlg = $("oauthModal");
    if (!dlg.open) dlg.showModal();
    $("genAuthUrlBtn").focus();
  }

  function closeOauthModal() {
    const dlg = $("oauthModal");
    if (dlg.open) dlg.close();
  }

  function bindEvents() {
    $("authForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const key = $("authKeyInput").value.trim();
      if (!key) return;
      $("authSubmitBtn").disabled = true;
      $("authError").classList.add("hidden");
      try {
        await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({ access_key: key }),
        });
        hideAuthGate();
        $("logoutBtn").classList.remove("hidden");
        await loadInitialState();
        showToast("鉴权通过");
      } catch (err) {
        $("authError").textContent = err.message;
        $("authError").classList.remove("hidden");
      } finally {
        $("authSubmitBtn").disabled = false;
      }
    });

    const sessions = window.BroadcastChannel && new BroadcastChannel("colab-session");
    if (sessions) sessions.onmessage = e => {
      if (e.data === "logout" && state.loaded) showAuthGate("其他标签页已退出登录，请重新输入访问密钥。");
    };
    $("globalAlertClose")?.addEventListener("click", () => showAlert(null, ""));
    $("logoutBtn").addEventListener("click", async () => {
      try {
        await api("/api/auth/logout", { method: "POST" });
        sessions?.postMessage("logout");
      } finally {
        showAuthGate("已退出登录，请重新输入访问密钥。");
      }
    });

    $("refreshBtn").addEventListener("click", () => refreshSnapshot(false));
    $("refreshAllBtn").addEventListener("click", refreshAllAccounts);
    $("accountSearchInput").addEventListener("input", (ev) => {
      state.accountSearch = ev.target.value;
      renderAccounts();
    });

    $("clusterBar").addEventListener("input", () => { state.editingCluster = true; });
    $("toggleClusterBarBtn").addEventListener("click", () => {
      state.clusterBarOpen = !state.clusterBarOpen;
      renderCluster();
    });

    function collectClusterPayload(enabledOverride = null) {
      const target = Math.max(1, Math.min(16, Number($("clusterTargetInput").value) || 8));
      const maxPerAcc = Math.max(1, Math.min(5, Number($("clusterMaxPerAccInput").value) || 2));
      const maxConc = Math.max(1, Math.min(32, Number($("clusterConcInput").value) || 1));
      const gpuPriority = $("clusterGpuSelect").value.split(",").filter(Boolean);
      const idleMinutes = Number($("idleMinutesInput").value) || 10;
      const keepAlive = Boolean(state.snapshot?.policy?.keep_alive);
      const payload = {
        target_replicas: target,
        max_per_account: maxPerAcc,
        max_concurrency: maxConc,
        gpu_priority: gpuPriority,
        idle_minutes: idleMinutes,
        keep_alive: keepAlive,
      };
      if (enabledOverride !== null) payload.enabled = enabledOverride;
      return payload;
    }

    $("clusterSaveBtn").addEventListener("click", () => withBusy($("clusterSaveBtn"), async () => {
      try {
        const res = await api("/api/cluster", {
          method: "PUT",
          body: JSON.stringify(collectClusterPayload(null)),
        });
        state.editingCluster = false;
        state.cluster = res.cluster;
        state.workers = res.workers;
        state.pool = res.pool;
        state.accounts = res.accounts;
        state._accountsSig = JSON.stringify(state.accounts);
        state.summary = res.summary;
        renderAll();
        showToast("已保存集群配置");
      } catch (err) {
        showAlert("err", err.message);
      }
    }));

    $("clusterToggleBtn").addEventListener("click", () => withBusy($("clusterToggleBtn"), async () => {
      const active = Boolean(state.cluster?.enabled);
      try {
        if (active) {
          const res = await api("/api/cluster/stop", {
            method: "POST",
            body: JSON.stringify({ cancel_hunts: true, stop_workers: false }),
          });
          state.cluster = res.cluster;
          state.workers = res.workers;
          state.pool = res.pool;
          state.accounts = res.accounts;
          state._accountsSig = JSON.stringify(state.accounts);
          state.summary = res.summary;
          renderAll();
          showToast("已关闭集群自动补位");
        } else {
          const res = await api("/api/cluster", {
            method: "PUT",
            body: JSON.stringify(collectClusterPayload(true)),
          });
          state.cluster = res.cluster;
          state.workers = res.workers;
          state.pool = res.pool;
          state.accounts = res.accounts;
          state._accountsSig = JSON.stringify(state.accounts);
          state.summary = res.summary;
          state.clusterBarOpen = true;
          renderAll();
          showToast(`已开启集群编排（目标 ${res.cluster.target_replicas} 卡）`);
        }
      } catch (err) {
        showAlert("err", err.message);
      }
    }));

    $("stopAllBtn").addEventListener("click", () => Operations.stopAll());

    document.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
      if (ev.altKey && ev.key >= "1" && ev.key <= "9") {
        const idx = Number(ev.key) - 1;
        if (state.accounts[idx]) {
          ev.preventDefault();
          selectAccount(state.accounts[idx].id);
        }
      } else if (!ev.ctrlKey && !ev.metaKey && !ev.altKey && ev.key === "r") {
        refreshSnapshot(false);
      } else if (!ev.ctrlKey && !ev.metaKey && !ev.altKey && ev.key === "R") {
        refreshAllAccounts();
      }
    });

    $("toggleAdvBtn").addEventListener("click", () => {
      const panel = $("advPanel");
      const open = panel.classList.toggle("hidden");
      $("toggleAdvBtn").textContent = open ? "高级 ▾" : "高级 ▴";
      $("toggleAdvBtn").setAttribute("aria-expanded", String(!open));
    });

    $("filterAllBtn").addEventListener("click", () => {
      state.workerFilter = "all";
      renderWorkers();
    });
    $("filterCurrentBtn").addEventListener("click", () => {
      state.workerFilter = "current";
      renderWorkers();
    });

    $("tabInstancesBtn").addEventListener("click", () => {
      state.activeTab = "instances";
      renderTabs();
    });
    $("tabSamplesBtn").addEventListener("click", () => {
      state.activeTab = "samples";
      renderTabs();
    });

    $("monitorAllBtn").addEventListener("click", () => withBusy($("monitorAllBtn"), async () => {
      const ready = state.workers.filter((w) => w.phase === "ready" && !w.busy);
      if (ready.length === 0) {
        showToast("当前没有已就绪的 GPU 实例");
        return;
      }
      await Promise.all(ready.map((w) => probeWorkerMonitor(w.id)));
    }));

    $("saveIdleBtn").addEventListener("click", () => {
      const val = Number($("idleMinutesInput").value);
      if (!Number.isInteger(val) || val < 1 || val > 1440) {
        showAlert("err", "空闲分钟数须在 1~1440 之间。");
        return;
      }
      return withBusy($("saveIdleBtn"), () => saveAccountPolicy({ idle_minutes: val }));
    });

    $("keepAliveBtn").addEventListener("click", () => {
      const current = Boolean(state.snapshot?.policy?.keep_alive);
      return withBusy($("keepAliveBtn"), () => saveAccountPolicy({ keep_alive: !current }));
    });

    $("launchModelSelect").addEventListener("change", (ev) => {
      state.selectedLaunchModel = ev.target.value;
      launchHint();
      const concEl = $("maxConcInput");
      if (concEl && document.activeElement !== concEl) {
        concEl.value = String(recommendedConcurrencyFor(state.selectedGpu, state.selectedLaunchModel));
      }
    });

    $("huntWorkerBtn").addEventListener("click", async () => {
      const gpu = state.selectedGpu;
      if (!gpu) return;
      const modelPreset = $("launchModelSelect")?.value || "default";
      const idleMinutes = Number($("idleMinutesInput").value) || 10;
      const keepAlive = Boolean(state.snapshot?.policy?.keep_alive);
      const highMem = $("highMemCheck").checked;
      const maxConcurrency = Number($("maxConcInput").value) || 1;
      const inPool = $("inPoolCheck").checked;
      const intervalSeconds = Number($("huntIntervalInput").value) || 30;
      const rawMax = $("huntMaxInput").value.trim();
      const maxAttempts = rawMax === "" ? 0 : Number(rawMax);
      const accountId = state.selectedAccountId;
      if (!accountId || !state.snapshot || state.snapshot.account_id !== accountId) return showToast("请先选择已同步的账号");
      const btn = $("huntWorkerBtn");
      if (btn.disabled) return;
      btn.disabled = true;
      try {
        const payload = {
            gpu,
            model_preset: modelPreset,
            interval_seconds: intervalSeconds,
            max_attempts: Number.isFinite(maxAttempts) && maxAttempts >= 0 ? maxAttempts : 0,
            idle_minutes: idleMinutes,
            keep_alive: keepAlive,
            high_mem: highMem,
            max_concurrency: maxConcurrency,
            in_pool: inPool,
        };
        const token = await Workflows.confirmLaunch(true,state,payload);
        if (!token || accountId !== state.selectedAccountId) return;
        const res = await api(`/api/accounts/${encodeURIComponent(accountId)}/hunt`, {
          method: "POST",
          headers: {"X-Deployment-Id":token},
          body: JSON.stringify(payload),
        });
        state.workers = res.workers;
        state.pool = res.pool;
        if (res.channel) state.channel = res.channel;
        state.accounts = res.accounts;
        if (!Dashboard.classic) location.hash = "workers";
        renderAll();
        showToast(`已开始抢卡 ${res.worker.id}（${gpu} · ${res.worker.model_alias || modelPreset}）`);
      } catch (err) {
        showAlert("err", err.message);
      } finally { btn.disabled = false; }
    });

    $("saveBarkBtn").addEventListener("click", () => withBusy($("saveBarkBtn"), async () => {
      try {
        const res = await api("/api/notify", {
          method: "PUT",
          body: JSON.stringify({ bark_url: $("barkUrlInput").value.trim() }),
        });
        state.notify = res;
        $("barkUrlInput").value = "";
        renderNotify();
        showToast(res.configured ? "Bark 通知地址已保存" : "已清除 Bark 通知");
      } catch (err) {
        showAlert("err", err.message);
      }
    }));

    $("testBarkBtn").addEventListener("click", () => withBusy($("testBarkBtn"), async () => {
      try {
        const res = await api("/api/notify/test", { method: "POST" });
        showToast(res.message);
      } catch (err) {
        showAlert("err", err.message);
      }
    }));

    $("modelPresetSelect").addEventListener("change", () => {
      const selVal = $("modelPresetSelect").value;
      const isCustom = selVal === "custom";
      $("customModelFields").classList.toggle("hidden", !isCustom);
      if (isCustom && state.modelConfig?.active) {
        const a = state.modelConfig.active;
        $("modelAliasInput").value = a.alias || "";
        $("modelRepoInput").value = a.repo || "";
        $("modelFileInput").value = a.filename || "";
        if ($("modelLoraInput")) $("modelLoraInput").value = a.lora_file || "";
        $("modelOffloadInput").value = a.offload_pattern || "";
      }
    });

    $("saveModelBtn").addEventListener("click", () => withBusy($("saveModelBtn"), async () => {
      const presetId = $("modelPresetSelect").value;
      const effort = $("modelReasoningSelect").value;
      const payload = {
        preset_id: presetId,
        reasoning: effort === "off" ? "off" : "on",
        reasoning_effort: effort,
      };
      if (presetId === "custom") {
        payload.alias = $("modelAliasInput").value.trim();
        payload.repo = $("modelRepoInput").value.trim();
        payload.filename = $("modelFileInput").value.trim();
        payload.lora_file = $("modelLoraInput") ? $("modelLoraInput").value.trim() : "";
        payload.offload_pattern = $("modelOffloadInput").value.trim();
        payload.revision = "main";
        payload.size_bytes = 0;
        payload.sha256 = "";
        payload.shard2_size_bytes = 0;
        payload.shard2_sha256 = "";
        payload.lora_size_bytes = 0;
        payload.lora_sha256 = "";
      }
      try {
        const res = await api("/api/model", {
          method: "PUT",
          body: JSON.stringify(payload),
        });
        state.modelConfig = res.model;
        if (res.channel) state.channel = res.channel;
        renderChannel();
        renderModelConfig();
        showToast(res.message || "已保存默认模型配置");
      } catch (err) {
        showAlert("err", err.message);
      }
    }));

    $("launchWorkerBtn").addEventListener("click", async () => {
      const gpu = state.selectedGpu;
      if (!gpu) return;
      const modelPreset = $("launchModelSelect")?.value || "default";
      const idleMinutes = Number($("idleMinutesInput").value) || 10;
      const keepAlive = Boolean(state.snapshot?.policy?.keep_alive);
      const highMem = $("highMemCheck").checked;
      const maxConcurrency = Number($("maxConcInput").value) || 1;
      const inPool = $("inPoolCheck").checked;
      const accountId = state.selectedAccountId;
      if (!accountId || !state.snapshot || state.snapshot.account_id !== accountId) return showToast("请先选择已同步的账号");
      const btn = $("launchWorkerBtn");
      if (btn.disabled) return;
      btn.disabled = true;
      try {
        const payload = {
            gpu,
            model_preset: modelPreset,
            idle_minutes: idleMinutes,
            keep_alive: keepAlive,
            high_mem: highMem,
            max_concurrency: maxConcurrency,
            in_pool: inPool,
        };
        const token = await Workflows.confirmLaunch(false,state,payload);
        if (!token || accountId !== state.selectedAccountId) return;
        const res = await api(`/api/accounts/${encodeURIComponent(accountId)}/workers`, {
          method: "POST",
          headers: {"X-Deployment-Id":token},
          body: JSON.stringify(payload),
        });
        state.workers = res.workers;
        state.pool = res.pool;
        if (res.channel) state.channel = res.channel;
        state.accounts = res.accounts;
        if (!Dashboard.classic) location.hash = "workers";
        renderAll();
        showToast(`已启动 ${res.worker.id}（${gpu} · ${res.worker.model_alias || modelPreset}）`);
      } catch (err) {
        showAlert("err", err.message);
      } finally { btn.disabled = false; }
    });

    async function setRouting(mode, accountId = null) {
      try {
        const body = { routing_mode: mode };
        if (accountId) body.account_id = accountId;
        const res = await api("/api/channel/routing", { method: "PUT", body: JSON.stringify(body) });
        state.channel = res.channel;
        state.accounts = res.accounts;
        state.workers = res.workers;
        state.pool = res.pool;
        renderAll();
        showToast(mode === "pool" ? "已切至多卡并发池" : "已切至单账号模式");
      } catch (err) {
        showAlert("err", err.message);
      }
    }

    $("modePoolBtn").addEventListener("click", () => withBusy($("modePoolBtn"), () => setRouting("pool")));
    $("modeSingleBtn").addEventListener("click", () => withBusy($("modeSingleBtn"), () => setRouting("single_account", $("channelAccountSelect").value)));
    $("channelAccountSelect").addEventListener("change", (ev) => setRouting("single_account", ev.target.value));

    $("toggleChannelBtn").addEventListener("click", async () => {
      const isOpen = state.channel && state.channel.state === "open";
      const btn = $("toggleChannelBtn");
      btn.disabled = true;
      try {
        const res = await api(isOpen ? "/api/channel/close" : "/api/channel/open", { method: "POST" });
        state.channel = res;
        renderChannel();
        showToast(isOpen ? "已关闭公网渠道" : "公网渠道已开启");
      } catch (err) {
        showAlert("err", err.message);
      } finally {
        btn.disabled = false;
      }
    });

    $("copyUrlBtn").addEventListener("click", () => {
      if (state.channel?.public_url) copyText(state.channel.public_url, "上游地址");
    });
    $("copyKeyBtn").addEventListener("click", async () => {
      try {
        const res = await api("/api/channel/key/reveal", { method: "POST" });
        await copyText(res.key, "渠道 Key");
      } catch (err) {
        showAlert("err", err.message);
      }
    });
    $("copyModelBtn").addEventListener("click", () => {
      copyText($("channelModelText").textContent, "模型名");
    });

    // OAuth modal (<dialog>)
    $("openAddAccountBtn").addEventListener("click", openOauthModal);
    $("closeOauthModalBtn").addEventListener("click", closeOauthModal);
    $("oauthModal").addEventListener("click", (ev) => {
      if (ev.target === $("oauthModal")) closeOauthModal();
    });
    $("oauthModal").addEventListener("close", () => {
      if (oauthOpener?.isConnected && typeof oauthOpener.focus === "function") oauthOpener.focus();
      oauthOpener = null;
    });
    async function generateAuthLink(triggerBtn) {
      setOauthFeedback(null, "");
      $("addNextAccountBtn").classList.add("hidden");
      await withBusy(triggerBtn, async () => {
        try {
          const sess = await api("/api/oauth/start", { method: "POST" });
          state.oauthSession = sess;
          $("authUrlBox").value = sess.auth_url;
          $("callbackUrlInput").value = "";
          $("copyAuthUrlBtn").disabled = false;
          $("submitCallbackBtn").disabled = false;
          $("openAuthUrlLink").href = sess.auth_url;
          $("openAuthUrlLink").classList.remove("disabled-link");
          $("oauthExpiryText").textContent = `有效期至 ${fmtTime(sess.expires_at)}`;
        } catch (err) {
          setOauthFeedback("err", err.message);
        }
      });
    }

    $("genAuthUrlBtn").addEventListener("click", () => generateAuthLink($("genAuthUrlBtn")));
    $("addNextAccountBtn").addEventListener("click", () => generateAuthLink($("addNextAccountBtn")));
    $("copyAuthUrlBtn").addEventListener("click", () => {
      if (state.oauthSession?.auth_url) copyText(state.oauthSession.auth_url, "授权链接");
    });
    $("submitCallbackBtn").addEventListener("click", async () => {
      const callbackUrl = $("callbackUrlInput").value.trim();
      if (!callbackUrl) {
        setOauthFeedback("err", "请粘贴完整回调网址。");
        return;
      }
      $("submitCallbackBtn").disabled = true;
      setOauthFeedback(null, "");
      try {
        const res = await api("/api/oauth/complete", {
          method: "POST",
          body: JSON.stringify({ callback_url: callbackUrl, expected_state: state.oauthSession?.state || null }),
        });
        state.accounts = res.accounts;
        state.selectedAccountId = res.account.id;
        renderAll();
        setOauthFeedback("ok", res.message);
        $("callbackUrlInput").value = "";
        $("addNextAccountBtn").classList.remove("hidden");
        showToast(res.message);
        await refreshSnapshot(true);
      } catch (err) {
        setOauthFeedback("err", err.message);
        $("submitCallbackBtn").disabled = false;
      }
    });

    let leaseTargetWorker = null;
    let leaseDurationHours = 3;
    let leaseSubmitting = false;
    let leaseOpener = null;

    function syncLeaseDurationPills(hours) {
      leaseDurationHours = hours;
      $("leaseDurPills").querySelectorAll("[data-hours]").forEach((btn) => {
        const active = Number(btn.getAttribute("data-hours") || 0) === hours;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", String(active));
      });
    }

    function closeLeaseModal() {
      if (leaseSubmitting) return;
      const dlg = $("leaseModal");
      if (dlg.open) dlg.close();
    }

    $("leaseModal").addEventListener("cancel", (ev) => {
      if (leaseSubmitting) ev.preventDefault();
    });
    $("leaseModal").addEventListener("close", () => {
      $("leaseDeliveryBox").value = "";
      $("leaseOpenShareLink").removeAttribute("href");
      leaseTargetWorker = null;
      if (leaseOpener?.isConnected && typeof leaseOpener.focus === "function") leaseOpener.focus();
      leaseOpener = null;
    });

    window.openLeaseModal = function openLeaseModal(w) {
      leaseOpener = document.activeElement;
      leaseTargetWorker = w;
      syncLeaseDurationPills(3);
      const isSsh = w.engine === "ssh";
      const shared = !isSsh && w.active_leases?.length > 0;
      $("leaseExclusiveChk").checked = !shared;
      $("leaseExclusiveChk").disabled = isSsh || shared;
      $("leaseAllowStopChk").checked = !shared;
      $("leaseAutoStopChk").checked = !shared && leaseDurationHours > 0;
      $("leaseModalTitle").textContent = isSsh ? "一键分配 SSH 独立开发机" : "一键分配推理 API";
      $("leaseTargetSummary").textContent = `目标实例：${w.actual_gpu || w.requested_gpu} · ${w.id} · ${w.model_alias || w.engine}`;
      $("leaseSshPubkeyWrap").classList.toggle("hidden", !isSsh);
      $("leasePubkeyInput").value = "";
      $("leaseErrorBox").classList.add("hidden");
      $("leaseFormStep").classList.remove("hidden");
      $("leaseResultStep").classList.add("hidden");
      $("confirmLeaseBtn").disabled = false;
      const dlg = $("leaseModal");
      if (!dlg.open) dlg.showModal();
      $("leaseAssigneeInput").focus();
      $("leaseAssigneeInput").select();
    };

    $("leaseExclusiveChk").addEventListener("change", () => {
      const exclusive = $("leaseExclusiveChk").checked;
      $("leaseAllowStopChk").checked = exclusive;
      $("leaseAutoStopChk").checked = exclusive && leaseDurationHours > 0;
    });

    $("leaseDurPills").querySelectorAll("[data-hours]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncLeaseDurationPills(Number(btn.getAttribute("data-hours") || 0));
        $("leaseAutoStopChk").checked = $("leaseExclusiveChk").checked && leaseDurationHours > 0;
      });
    });

    $("closeLeaseModalBtn").addEventListener("click", closeLeaseModal);
    $("cancelLeaseBtn").addEventListener("click", closeLeaseModal);
    $("leaseDoneBtn").addEventListener("click", closeLeaseModal);
    $("leaseModal").addEventListener("click", (ev) => {
      if (ev.target === $("leaseModal")) closeLeaseModal();
    });

    $("leaseCopyAgainBtn").addEventListener("click", async () => {
      const txt = $("leaseDeliveryBox").value;
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        showToast("已复制到剪贴板，可直接发给成员");
      } catch {
        $("leaseDeliveryBox").select();
        document.execCommand("copy");
        showToast("已复制交付信息");
      }
    });

    $("confirmLeaseBtn").addEventListener("click", async () => {
      if (!leaseTargetWorker || leaseSubmitting) return;
      const w = leaseTargetWorker;
      const assignee = $("leaseAssigneeInput").value.trim() || "组员A";
      const isSsh = w.engine === "ssh";
      const pubkey = isSsh ? $("leasePubkeyInput").value.trim() : "";
      const duration = leaseDurationHours;
      leaseSubmitting = true;
      $("confirmLeaseBtn").disabled = true;
      $("leaseErrorBox").classList.add("hidden");
      try {
        const res = await api(`/api/workers/${encodeURIComponent(w.id)}/lease`, {
          method: "POST",
          body: JSON.stringify({
            assignee_name: assignee,
            lease_type: isSsh ? "ssh" : "api",
            duration_hours: duration,
            exclusive: $("leaseExclusiveChk").checked,
            allow_stop: $("leaseAllowStopChk").checked,
            auto_stop_on_expire: duration > 0 && $("leaseAutoStopChk").checked,
            ssh_pubkey: pubkey,
          }),
        });
        const c = res.credentials || {};
        const durText = duration > 0 ? `${duration} 小时` : "长期有效";
        const lines = isSsh
          ? [
              `【专属 GPU 开发机 · ${w.actual_gpu || w.requested_gpu}（${durText}）】`,
              `成员：${assignee}`,
              `SSH 连接：${c.ssh_command}`,
              `用户名：${c.ssh_user || "dev"}`,
              c.ssh_password ? `一次性密码：${c.ssh_password}` : "认证方式：已写入您提供的 SSH 公钥",
              `专属状态页：${c.share_url}`,
            ]
          : [
              `【${res.lease.exclusive ? "独占" : "共享"} GPU API · ${w.actual_gpu || w.requested_gpu}（${durText}）】`,
              `成员：${assignee}`,
              `Base URL：${c.api_base_url}`,
              `API Key：${c.api_key}`,
              `Model：${c.model_alias}`,
              `专属状态页：${c.share_url}`,
            ];
        const delivery = lines.join("\n");
        $("leaseDeliveryBox").value = delivery;
        $("leaseOpenShareLink").href = c.share_url || "#";
        $("leaseFormStep").classList.add("hidden");
        $("leaseResultStep").classList.remove("hidden");
        leaseSubmitting = false;
        try {
          await navigator.clipboard.writeText(delivery);
          showToast("已一键分配并复制交付信息到剪贴板");
        } catch {
          showToast("已一键分配，请点击下方按钮复制交付信息");
        }
        await pollWorkers();
      } catch (err) {
        leaseSubmitting = false;
        $("leaseErrorBox").textContent = err.message || "分配失败";
        $("leaseErrorBox").classList.remove("hidden");
        $("confirmLeaseBtn").disabled = false;
      }
    });

    window.addEventListener("offline", () => {
      if (!state.loaded) return;
      disconnect();
      state.pollVersion++;
      state.polling = false;
      state.stale = true;
      Dashboard.clock();
      Dashboard.render();
    });
    window.addEventListener("online", () => {
      if (!state.loaded || document.hidden) return;
      void pollWorkers();
      connect();
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) disconnect();
      else if (state.loaded) {
        void pollWorkers();
        connect();
      }
    });
    state.clockTimer = setInterval(() => {
      if (!state.loaded || document.hidden) return;
      Dashboard.clock();
      const now = Math.floor(Date.now() / 1000);
      for (const el of document.querySelectorAll("[data-started-at]")) {
        el.textContent = fmtDuration(Math.max(0, now - Number(el.dataset.startedAt)));
      }
      for (const el of $("workersContainer")?.querySelectorAll("[data-next-at]") || []) {
        el.textContent = formatHuntCountdown(el.dataset.nextAt);
      }
    }, 1000);
  }

  function startApp() {
    bootstrapApp().catch((err) => {
      showAlert("err", `控制台初始化失败：${err.message}`, {
        retryLabel: "重试连接",
        onRetry: startApp,
      });
    });
  }

  window.PanelUI.setUnauthorizedHandler(showAuthGate);
  Dashboard.init({ state, api, renderWorkers, refresh: pollWorkers, toast: showToast, copy: copyText });
  bindEvents();
  startApp();
})();
