(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const engines = { llama_cpp: "聊天", laya: "Laya", tts: "语音合成", flashhead: "数字人", joyai: "实时换装", ssh: "SSH 开发机" };
  const failures = {
    capacity: "暂无库存", timeout: "响应超时", auth: "授权异常", quota: "配额或频率限制",
    network: "网络异常", other: "申请失败",
  };
  let ctx, view, templatesView, state, clock, lastLaunch, pending, epoch = 0;
  let catalog = { templates: [], last: null };
  const apiPath = "/api/deployment-templates";
  const stamp = at => at ? new Date(at * 1000).toLocaleString("zh-CN", { hour12: false }) : "—";

  async function uiConfirm(opts) {
    if (window.PanelUI?.confirm) return Boolean(await window.PanelUI.confirm(opts));
    const text = opts.title ? `${opts.title}\n${opts.message || ""}` : (opts.message || "");
    return window.confirm(text);
  }

  async function uiPrompt(opts) {
    if (window.PanelUI?.prompt) return await window.PanelUI.prompt(opts);
    const text = opts.message || opts.title || "";
    return window.prompt(text, opts.defaultValue ?? "");
  }
  const node = (tag, text = "", cls = "") => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  function button(text, fn) {
    const el = node("button", text, "btn btn-sm btn-secondary");
    el.type = "button";
    el.addEventListener("click", async () => {
      const token = epoch;
      el.disabled = true;
      try { await fn(); } catch (e) { if (token === epoch) ctx.toast(e.message); }
      finally { el.disabled = false; }
    });
    return el;
  }
  function option(select, label, value) {
    const el = node("option", label);
    el.value = value;
    select.append(el);
  }
  function changeOptions(select, options) {
    const signature = JSON.stringify(options);
    if (select.dataset.signature === signature) return;
    const previous = select.value;
    select.replaceChildren();
    for (const [label, key] of options) option(select, label, key);
    if (options.some(([, key]) => key === previous)) select.value = previous;
    select.dataset.signature = signature;
  }
  function select(label) {
    const el = node("select", "", "select-sm");
    el.setAttribute("aria-label", label);
    return el;
  }
  function profile(s, preset) {
    const m = s.modelConfig || s.model;
    if (preset === "auto") preset = m?.default_presets?.[s.selectedGpu];
    return m?.presets?.find(p => p.preset_id === preset) || m?.active || {};
  }
  function recommend(s, gpu, preset) {
    const m = s.modelConfig || s.model;
    if (preset === "auto") preset = m?.default_presets?.[gpu];
    return m?.recommended_concurrency?.[profile(s, preset).engine]?.[gpu] || 1;
  }
  function keepPolicy(fallback) {
    const v = templatesView?.policy.value || "account";
    return v === "account" ? Boolean(fallback) : v === "keep";
  }
  function boundedInt(raw, fallback, min, max) {
    const trimmed = String(raw ?? "").trim();
    if (!trimmed) return fallback;
    const n = Math.trunc(Number(trimmed));
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  }
  function configuration() {
    const modelPreset = $("launchModelSelect")?.value || "default";
    return {
      gpu: state.selectedGpu,
      model_preset: modelPreset,
      idle_minutes: boundedInt($("idleMinutesInput")?.value, 10, 1, 1440),
      keep_alive: keepPolicy(state.snapshot?.policy?.keep_alive),
      in_pool: Boolean($("inPoolCheck")?.checked),
      high_mem: Boolean($("highMemCheck")?.checked),
      max_concurrency: boundedInt($("maxConcInput")?.value, recommend(state, state.selectedGpu, modelPreset), 1, 32),
      max_attempts: boundedInt($("huntMaxInput")?.value, 0, 0, 10000),
      interval_seconds: boundedInt($("huntIntervalInput")?.value, 30, 10, 600),
    };
  }
  function applyTemplate(value) {
    if (!value) return;
    const builtIn = value.startsWith("preset:");
    const config = builtIn ? { model_preset: value.slice(7) } :
      value === "last" ? catalog.last : catalog.templates.find(t => "saved:" + t.name === value)?.config;
    if (!config) return;
    if (config.gpu && state.selectedGpu !== config.gpu) {
      const pill = Array.from($("gpuPills").querySelectorAll("button")).find(
        el => el.firstElementChild?.textContent === config.gpu && !el.disabled);
      if (!pill) { ctx.toast("该账号当前不可选 " + config.gpu + "，未应用模板"); return; }
      pill.click();
    }
    const models = $("launchModelSelect");
    const active = (state.modelConfig || state.model)?.active;
    const key = active?.preset_id === config.model_preset ? "default" : config.model_preset;
    if (!Array.from(models.options).some(o => o.value === key)) {
      ctx.toast("模型配置已变更，请重新选择");
      return;
    }
    models.value = key;
    models.dispatchEvent(new Event("change", { bubbles: true }));
    $("maxConcInput").value = String(config.max_concurrency || recommend(state, state.selectedGpu, key));
    if (builtIn) {
      $("inPoolCheck").checked = profile(state, key).engine !== "ssh";
    } else {
      templatesView.policy.value = config.keep_alive ? "keep" : "idle";
      $("idleMinutesInput").value = config.idle_minutes;
      $("highMemCheck").checked = config.high_mem;
      $("inPoolCheck").checked = config.in_pool;
      $("huntIntervalInput").value = config.interval_seconds;
      $("huntMaxInput").value = config.max_attempts;
    }
    updateHint();
    ctx.toast("已应用模板，请核对部署配置");
  }
  function updateHint() {
    if (!templatesView || !$("launchModelSelect")) return;
    const p = $("launchModelSelect").value || "default";
    const slots = recommend(state, state.selectedGpu, p);
    templatesView.hint.textContent = (engines[profile(state, p).engine] || "模型") +
      " · " + state.selectedGpu + " 推荐 " + slots + " 并发";
  }
  function options() {
    if (!templatesView) return;
    const el = templatesView.list;
    const presets = (state.modelConfig || state.model)?.presets || [];
    const sig = JSON.stringify([catalog, presets.map(p => p.alias)]);
    if (el.dataset.sig === sig) return;
    const previous = el.value;
    el.replaceChildren();
    option(el, "选择部署模板", "");
    if (catalog.last) option(el, "上次选择 · " + catalog.last.gpu, "last");
    function group(title, entries) {
      if (!entries.length) return;
      const group = node("optgroup");
      group.label = title;
      for (const [label, key] of entries) option(group, label, key);
      el.append(group);
    }
    group("自定义", catalog.templates.map(t => [t.name, "saved:" + t.name]));
    for (const [engine, label] of Object.entries(engines)) {
      group(label, presets.filter(p => p.engine === engine).map(p => [p.alias, "preset:" + p.preset_id]));
    }
    if (Array.from(el.options).some(o => o.value === previous)) el.value = previous;
    el.dataset.sig = sig;
  }
  async function loadCatalog(path, request) {
    const token = epoch;
    const data = await ctx.api(path, request);
    if (token !== epoch) return;
    catalog = data;
    options();
  }
  function templates(root, s) {
    if (!root) return;
    state = s;
    if (templatesView?.root !== root) {
      const list = select("选择部署模板"), policy = select("本次部署空闲策略");
      option(policy, "跟随账号策略", "account");
      option(policy, "本次空闲释放", "idle");
      option(policy, "本次持续在线", "keep");
      const hint = node("span", "", "wf-note");
      const save = button("保存模板", async () => {
        const token = epoch;
        const raw = await uiPrompt({
          title: "保存部署模板",
          message: "输入模板名称（同名将覆盖）：",
          placeholder: "例如：轻量分类",
          confirmText: "保存模板",
          cancelText: "取消",
        });
        const name = raw?.trim();
        if (!name || token !== epoch) return;
        await loadCatalog(apiPath, { method: "PUT", body: JSON.stringify({ name, config: configuration() }) });
        if (!templatesView || token !== epoch) return;
        list.value = "saved:" + name;
        remove.hidden = false;
        ctx.toast("部署模板已保存");
      });
      const remove = button("删除模板", async () => {
        const name = list.value.slice(6);
        if (!list.value.startsWith("saved:")) return;
        const token = epoch;
        const ok = await uiConfirm({
          title: "删除部署模板？",
          message: `确认删除模板「${name}」？此操作不可撤销。`,
          confirmText: "删除",
          cancelText: "取消",
          danger: true,
        });
        if (!ok || token !== epoch) return;
        await loadCatalog(apiPath + "?name=" + encodeURIComponent(name), { method: "DELETE" });
        if (token === epoch) remove.hidden = true;
      });
      remove.hidden = true;
      list.addEventListener("change", () => {
        remove.hidden = !list.value.startsWith("saved:");
        applyTemplate(list.value);
      });
      const suggest = button("采用推荐并发", () => {
        $("maxConcInput").value = recommend(state, state.selectedGpu, $("launchModelSelect").value);
        updateHint();
      });
      const abort = new AbortController();
      $("launchModelSelect")?.addEventListener("change", updateHint, { signal: abort.signal });
      $("gpuPills")?.addEventListener("click", updateHint, { signal: abort.signal });
      const row = node("div", "", "wf-row wf-templates");
      row.append(list, policy, hint, suggest, save, remove);
      root.replaceChildren(row);
      templatesView = { root, list, policy, hint, abort, account: state.selectedAccountId };
      const token = epoch;
      loadCatalog(apiPath).catch(e => { if (token === epoch) ctx.toast(e.message); });
    }
    if (templatesView.account !== state.selectedAccountId) {
      templatesView.account = state.selectedAccountId;
      templatesView.policy.value = "account";
      templatesView.list.value = "";
    }
    options();
    updateHint();
  }
  async function confirmLaunch(hunt, s, payload) {
    if (pending) return null;
    state = s;
    const account = s.accounts.find(a => a.id === s.selectedAccountId);
    if (!account) { ctx.toast("请先选择要部署的账号"); return null; }
    payload.keep_alive = keepPolicy(payload.keep_alive);
    const key = JSON.stringify([s.selectedAccountId, hunt, payload]);
    if (lastLaunch?.key === key && Date.now() - lastLaunch.at < 1800) return null;
    const model = profile(s, payload.model_preset);
    const title = hunt ? "确认开始抢卡？" : "确认启动 GPU？";
    const lines = [
      "账号　" + (account.display_name || account.label || account.id),
      "配置　" + payload.gpu + (payload.high_mem ? " · 高内存" : "") + " · " + (model.alias || payload.model_preset),
      "并发　" + payload.max_concurrency + " 槽位 · " + (payload.in_pool ? "加入公共池" : "保留在池外"),
      "释放　" + (payload.keep_alive ? "持续在线，需手动释放" : "空闲 " + payload.idle_minutes + " 分钟后释放"),
    ];
    if (hunt) lines.push("重试　每 " + payload.interval_seconds + " 秒，" + (payload.max_attempts ? "最多 " + payload.max_attempts + " 次" : "不限次数"));
    lines.push("分配成功后可能消耗 CU。");
    const token = epoch;
    pending = true;
    try {
      const ok = await uiConfirm({
        title,
        message: lines.join("\n"),
        confirmText: hunt ? "开始抢卡" : "启动 GPU",
        cancelText: "取消",
        danger: false,
      });
      if (!ok || epoch !== token || s.selectedAccountId !== account.id) return null;
      const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), n => n.toString(16).padStart(2, "0")).join("");
      const base = configuration();
      const config = {
        ...base,
        ...payload,
        idle_minutes: boundedInt(payload.idle_minutes, base.idle_minutes, 1, 1440),
        max_concurrency: boundedInt(payload.max_concurrency, base.max_concurrency, 1, 32),
        max_attempts: boundedInt(payload.max_attempts, base.max_attempts, 0, 10000),
        interval_seconds: boundedInt(payload.interval_seconds, base.interval_seconds, 10, 600),
      };
      await ctx.api(apiPath + "/last", { method: "PUT", body: JSON.stringify(config) });
      if (epoch !== token || s.selectedAccountId !== account.id) return null;
      catalog.last = config;
      options();
      lastLaunch = { key, at: Date.now() };
      return id;
    } finally {
      if (epoch === token) pending = false;
    }
  }

  function ensureClock() {
    if (!clock && view?.root?.isConnected && !view.root.hidden && view.root.querySelector("[data-next-at]")) {
      clock = setInterval(tick, 1000);
    }
  }

  function tick() {
    if (document.hidden) return;
    if (!view || !view.root.isConnected || view.root.hidden) {
      clearInterval(clock);
      clock = null;
      return;
    }
    const nodes = view.root.querySelectorAll("[data-next-at]");
    if (!nodes.length) {
      clearInterval(clock);
      clock = null;
      return;
    }
    for (const el of nodes) {
      const remain = Math.max(0, Math.ceil(Number(el.dataset.nextAt) - Date.now() / 1000));
      el.textContent = remain ? remain + " 秒后重试" : "申请中";
    }
  }
  async function modify(workerId, suffix, label, data) {
    const token = epoch;
    const base = "/api/workers/" + encodeURIComponent(workerId) + "/";
    await ctx.api(base + suffix, data ? { method: "PATCH", body: JSON.stringify(data) } : { method: "POST" });
    if (token !== epoch) return;
    ctx.toast(label);
    await ctx.refresh();
  }
  function workerActions() {
    const picker = select("选择要改名或置顶的实例");
    const name = node("input", "", "input-sm");
    name.maxLength = 60;
    name.placeholder = "自定义名称，留空清除";
    name.setAttribute("aria-label", "实例名称");
    const current = () => state.workers.find(w => w.id === picker.value);
    const rename = button("保存名称", async () => {
      const w = current();
      if (!w) return;
      await modify(w.id, "details", "名称已保存", { name: name.value.trim() });
    });
    const pin = button("置顶", async () => {
      const w = current();
      if (w) await modify(w.id, "details", w.pinned ? "已取消置顶" : "已置顶", { pinned: !w.pinned });
    });
    function sync(force = false) {
      const w = current();
      if (force || name.dataset.id !== picker.value) {
        name.dataset.id = picker.value;
        name.value = w?.name || "";
      }
      pin.textContent = w?.pinned ? "取消置顶" : "置顶";
      pin.setAttribute("aria-pressed", String(!!w?.pinned));
    }
    picker.addEventListener("change", () => sync(true));
    const row = node("div", "", "wf-row");
    row.append(picker, name, rename, pin);
    const details = node("details", "", "wf-manage");
    details.append(node("summary", "实例名称与置顶"), row);
    return { details, picker, sync };
  }
  function createHunt(id) {
    const el = node("article", "", "wf-hunt");
    const head = node("div", "", "wf-info");
    const title = node("strong");
    const meta = node("div", "", "wf-note");
    const result = node("div", "", "wf-note");
    const actions = node("div", "", "wf-row");
    const status = node("strong", "", "wf-status");
    const task = () => state.workers.find(w => w.id === id);
    const pause = button("暂停", async () => {
      const w = task();
      if (!w) return;
      const token = epoch;
      const resume = w.paused;
      const ok = await uiConfirm({
        title: resume ? "恢复抢卡任务？" : "暂停抢卡任务？",
        message: resume
          ? `恢复 ${id} 的抢卡任务？成功分配后可能产生 CU 消耗。`
          : `暂停 ${id} 的抢卡任务？正在申请的 GPU 若在暂停后分配成功，将立即请求释放。`,
        confirmText: resume ? "继续抢卡" : "暂停任务",
        cancelText: "取消",
        danger: false,
      });
      if (!ok || token !== epoch) return;
      await modify(id, resume ? "resume-hunt" : "pause-hunt", resume ? "已请求继续抢卡" : "已请求暂停，请核对最终状态");
    });
    const cancel = button("取消任务", async () => {
      const token = epoch;
      const note = state.cluster?.enabled ? "集群补位已开启，取消后集群可能发起新任务。暂停可保留当前名额。" : "";
      const ok = await uiConfirm({
        title: "取消抢卡任务？",
        message: `确认取消 ${id} 的抢卡任务？${note}`,
        confirmText: "取消任务",
        cancelText: "返回",
        danger: true,
      });
      if (!ok || token !== epoch) return;
      await modify(id, "cancel-hunt", "已提交取消请求");
    });
    const history = node("details", "", "wf-history");
    const list = node("ol");
    history.append(node("summary", "最近尝试"), list);
    head.append(title, meta, result);
    actions.append(status, pause, cancel);
    el.append(head, actions, history);
    return { el, title, meta, result, status, pause, cancel, history, list };
  }
  function showHunt(row, w) {
    row.title.textContent = (w.pinned ? "★ " : "") + (w.name || w.id) + " · " + w.requested_gpu + " · " + (w.model_alias || w.engine);
    row.meta.textContent = (w.account_label || w.account_id) + " · 已尝试 " + w.hunt_attempt +
      (w.hunt_max_attempts ? " / " + w.hunt_max_attempts : "") + " 次 · 间隔 " + w.hunt_interval_seconds + " 秒";
    row.result.textContent = w.paused || w.phase !== "hunting" ? w.message || "" :
      "上次申请 " + stamp(w.last_attempt_at) + (w.failure_category ? " · " + (failures[w.failure_category] || w.failure_category) : "");
    row.pause.hidden = !(w.hunting || (w.phase === "paused" && !w.busy));
    row.pause.textContent = w.paused ? "继续" : "暂停";
    row.cancel.hidden = row.pause.hidden;
    if (w.phase === "hunting" && w.next_attempt_at) row.status.dataset.nextAt = w.next_attempt_at;
    else {
      delete row.status.dataset.nextAt;
      row.status.textContent = w.paused ? (w.phase === "offline" ? "需核对释放" : w.busy ? "暂停中" : "已暂停") :
        w.phase === "hunting" ? "申请中" : w.phase === "ready" ? "已就绪" : "已结束";
    }
    const history = w.hunt_history || [];
    row.history.hidden = !history.length;
    const sig = JSON.stringify(history);
    if (sig !== row.history.dataset.sig) {
      row.history.dataset.sig = sig;
      row.list.replaceChildren(...history.slice().reverse().map(item => {
        const result = failures[item.failure_category] || "已分配";
        return node("li", "#" + item.attempt + " · " + stamp(item.at) + " · " + result + (item.interrupted ? " · 已中断" : ""));
      }));
    }
  }
  function render(root, s) {
    if (!root) return;
    state = s;
    if (!view || view.root !== root) {
      const manage = workerActions();
      const rows = node("div", "", "wf-list");
      const note = node("p", "", "wf-note");
      const past = node("details", "", "wf-past");
      const old = node("div", "", "wf-list");
      const summary = node("summary");
      past.append(summary, old);
      root.replaceChildren(note, rows, past, manage.details);
      root.classList.add("wf-root");
      view = { root, manage, rows, old, summary, note, past, items: new Map() };
    }
    const workers = [...s.workers].sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned) || b.created_at - a.created_at);
    const { manage, rows, old, summary, note, past, items } = view;
    manage.details.hidden = !workers.length;
    changeOptions(manage.picker, workers.map(w => [(w.name || w.id) + " · " + w.requested_gpu + " · " + (w.account_label || w.account_id), w.id]));
    manage.sync();
    const active = workers.filter(w => w.phase === "hunting" || w.paused);
    const previous = workers.filter(w => w.phase !== "hunting" && !w.paused && (w.hunt_attempt || w.hunt_history?.length));
    note.textContent = active.length ? "进行中 " + active.filter(w => !w.paused).length + " · 暂停 " +
      active.filter(w => w.paused).length + " · 暂停保留集群名额" : "暂无抢卡任务，可在启动区选择自动抢卡。";
    summary.textContent = "历史任务 · " + previous.length;
    past.hidden = previous.length === 0;
    const kept = new Set();
    for (const [target, group] of [[rows, active], [old, previous]]) {
      group.forEach((w, i) => {
        kept.add(w.id);
        if (!items.has(w.id)) items.set(w.id, createHunt(w.id));
        const row = items.get(w.id);
        showHunt(row, w);
        if (target.children[i] !== row.el) target.insertBefore(row.el, target.children[i] || null);
      });
    }
    for (const [id, row] of items) {
      if (!kept.has(id)) { row.el.remove(); items.delete(id); }
    }
    tick();
    ensureClock();
  }
  function reset() {
    epoch++;
    clearInterval(clock);
    clock = null;
    templatesView?.abort.abort();
    templatesView?.root.replaceChildren();
    view?.root.replaceChildren();
    templatesView = view = state = pending = lastLaunch = null;
    catalog = { templates: [], last: null };
  }
  window.Workflows = { init(options) { reset(); ctx = options; }, reset, templates, render, recommend, confirmLaunch };
})();
