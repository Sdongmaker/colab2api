(() => {
  "use strict";
  const stopPath = "/api/workers/stop-all";
  const selected = new Set();
  const phases = {
    hunting: "抢卡", paused: "已暂停", ready: "就绪", offline: "离线", failed: "失败", allocating: "申请中",
    preparing: "准备中", loading: "加载中", stopping: "停止中", reconnecting: "重连中", idle: "空闲", stopped: "已停止",
  };
  const statuses = { requested: "已请求", completed: "已完成", skipped: "已跳过", failed: "未确认" };
  const revoking = new Set();
  let api, refresh, toast, root, dialog, timer;
  let epoch = 0;
  let workers = [];
  let results = [];
  let history = null;

  async function uiConfirm(opts) {
    if (window.PanelUI?.confirm) return Boolean(await window.PanelUI.confirm(opts));
    const text = opts.title ? `${opts.title}\n${opts.message || ""}` : (opts.message || "");
    return window.confirm(text);
  }

  function ensureTimer() {
    if (timer) return;
    const hasDialog = Boolean(dialog?.isConnected && dialog.querySelector("[data-deadline]"));
    const hasVisibleExpiry = Boolean(root?.isConnected && !root.hidden && root.querySelector("[data-expiry]"));
    if (hasDialog || hasVisibleExpiry) {
      timer = setInterval(tick, 1000);
    }
  }

  function node(tag, cls = "", text = "") {
    const el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    return el;
  }

  function button(text, action, kind = "ghost") {
    const btn = node("button", "btn btn-" + kind, text);
    btn.type = "button";
    btn.addEventListener("click", action);
    return btn;
  }

  function close() {
    if (dialog) {
      dialog.close();
      dialog.remove();
      dialog = null;
    }
    if (timer && !(root?.isConnected && !root.hidden && root.querySelector("[data-expiry]"))) {
      clearInterval(timer);
      timer = null;
    }
  }

  function modal(title) {
    close();
    const box = node("dialog", "ops-dialog");
    const header = node("header", "ops-row");
    const heading = node("h2", "", title);
    heading.id = "ops-title";
    box.setAttribute("aria-labelledby", heading.id);
    const dismiss = button("关闭", close);
    dismiss.autofocus = true;
    header.append(heading, dismiss);
    const body = node("div", "ops-body");
    box.append(header, body);
    box.addEventListener("cancel", (event) => { event.preventDefault(); close(); });
    document.body.append(box);
    dialog = box;
    box.showModal();
    ensureTimer();
    return body;
  }

  function post(path, payload) {
    return api(path, { method: "POST", body: JSON.stringify(payload) });
  }

  function workerName(w) {
    const label = w.name && w.name !== w.id ? w.name + "（" + w.id + "）" : w.id;
    return [label, w.gpu || w.actual_gpu || w.requested_gpu, w.model_alias || w.engine].filter(Boolean).join(" · ");
  }

  function renderItems(target, items, renderRow) {
    const archived = node("details", "ops-history");
    const summary = node("summary");
    archived.open = !!target.querySelector("details[open]");
    archived.append(summary);
    target.replaceChildren();
    let count = 0;
    for (const item of items) {
      const idle = item.action === "skip" && ["idle", "stopped"].includes(item.phase)
        && !item.leases.length && !item.in_flight && !item.busy && !item.draining;
      if (idle) count++;
      renderRow(idle ? archived : target, item);
    }
    if (count) {
      summary.textContent = `已跳过的历史记录（${count}）`;
      target.append(archived);
    }
  }

  function resultList(target) {
    const signature = JSON.stringify(results);
    if (target.signature === signature) return;
    target.signature = signature;
    renderItems(target, results, (list, item) => {
      const row = node("div", "ops-row");
      const main = node("div", "ops-main");
      main.append(node("strong", "", item.account_label + " · " + workerName(item)),
        node("small", "", item.reason));
      row.append(main, node("b", "ops-" + item.status, statuses[item.status]));
      if (item.status === "failed" || (item.action === "drain" && item.status === "skipped")) {
        row.append(button("重新预览", () => preview([item.id], item.action === "drain")));
      }
      list.append(row);
    });
  }

  function updateResults() {
    if (!results.length) return;
    for (const item of results) {
      if (item.status !== "requested") continue;
      const w = workers.find((worker) => worker.id === item.id);
      if (w?.phase === "stopped") {
        item.status = "completed";
        item.reason = "已确认停止";
      } else if (item.action === "stop" && item.paused && w?.phase === "paused" && !w.busy) {
        item.status = "completed";
        item.reason = "已确认释放，抢卡保持暂停";
      } else if (!w || (["failed", "offline"].includes(w.phase) && !w.busy)) {
        item.status = "failed";
        item.reason = "释放未确认，请检查日志并核对 CU";
      }
    }
    dialog?.querySelectorAll(".ops-results").forEach(resultList);
    const section = root?.querySelector(".ops-recent");
    if (section) {
      section.hidden = false;
      resultList(section.querySelector(".ops-results"));
    }
  }

  async function preview(ids = null, drain = false) {
    const body = modal(ids ? "停止选中实例" : "停止全部账号的实例");
    const payload = ids ? { worker_ids: ids, drain } : { drain };
    const message = node("p", "ops-note", "正在核对实例、租约和网关请求…");
    message.setAttribute("role", "status");
    body.append(message);
    const fail = (err) => {
      if (!body.isConnected) return;
      const changes = err.detail?.changes || [];
      message.textContent = [err.message, ...changes].join(" · ");
      message.classList.add("ops-failed");
      body.replaceChildren(message, button("重新预览", () => preview(ids, drain)));
    };
    try {
      const plan = await post(stopPath + "/preview", payload);
      if (!body.isConnected) return;
      const candidates = plan.items.filter((w) => w.action !== "skip");
      const cancels = candidates.filter((w) => w.action === "cancel").length;
      const cluster = plan.disable_cluster ? "将关闭集群自动补位。" :
        plan.cluster_enabled ? "集群补位仍开启，可能自动启动替代实例。" : "集群补位未开启。";
      message.textContent = (ids ? "仅处理选中实例。" : "跨全部账号操作，不受页面筛选影响。") + cluster +
        " 停止将清空实例本地数据，已跳过的实例可能继续消耗 CU。";
      const summary = node("strong", "", `停止 ${candidates.length - cancels} 台 · 取消抢卡 ${cancels} 个 · 跳过 ${plan.items.length - candidates.length} 台`);
      body.append(summary);
      const listing = node("div", "ops-list");
      renderItems(listing, plan.items, (list, item) => {
        if (list.dataset.account !== item.account_id) list.append(node("h3", "", item.account_label));
        list.dataset.account = item.account_id;
        const row = node("div", "ops-row");
        const main = node("div", "ops-main");
        const leases = item.leases.map((l) => l.assignee + (l.exclusive ? "（独占）" : "（共享）")).join("、");
        main.append(node("strong", "", workerName(item)), node("small", "",
          [phases[item.phase] || item.phase, `在途 ${item.in_flight}`, leases && "租约 " + leases].filter(Boolean).join(" · ")));
        row.append(main, node("span", item.action === "skip" ? "ops-skipped" : "ops-failed",
          (item.action === "skip" ? "跳过 · " : "") + item.reason));
        list.append(row);
      });
      body.append(listing);
      if (plan.items.some((w) => w.in_flight && !w.leases.length && w.phase === "ready")) {
        const toggle = button(drain ? "改为跳过在途请求" : "改为排空后停止", () => preview(ids, !drain));
        body.append(toggle, node("small", "", `排空会暂停新请求，整批最多等 ${plan.drain_timeout_seconds} 秒。超时将恢复路由并保留实例。`));
      }
      const footer = node("footer", "ops-row");
      const counter = node("span", "ops-skipped");
      const deadline = Date.now() + plan.expires_in * 1000;
      counter.dataset.deadline = String(deadline);
      const confirm = button("确认执行", async () => {
        if (confirm.disabled) return;
        if (Date.now() >= deadline) return preview(ids, drain);
        const version = epoch;
        confirm.disabled = true;
        body.replaceChildren(node("p", "ops-note", "执行中，正在复核实例状态。请勿重复提交。"));
        try {
          const data = await post(stopPath, { confirmation_token: plan.confirmation_token });
          if (epoch !== version) return;
          results = data.results;
          workers = data.workers;
          selected.clear();
          if (body.isConnected) {
            body.replaceChildren(node("p", "ops-note", "请核对逐项结果与 CU 消耗。标记为「已请求」的操作仍在后台执行。"),
              node("div", "ops-results"));
          } else {
            toast("请到「租约与批量操作」查看逐项结果");
          }
          updateResults();
          void refresh();
        } catch (err) {
          if (epoch !== version) return;
          if (body.isConnected) fail(err);
          else toast(err.message);
        }
      }, "danger");
      confirm.disabled = !candidates.length && !plan.disable_cluster;
      footer.append(counter, confirm);
      body.append(footer);
      tick();
      ensureTimer();
    } catch (err) {
      fail(err);
    }
  }

  function tick() {
    if (document.hidden) return;
    const counter = dialog?.isConnected ? dialog.querySelector("[data-deadline]") : null;
    if (counter) {
      const seconds = Math.ceil((Number(counter.dataset.deadline) - Date.now()) / 1000);
      counter.textContent = seconds > 0 ? `确认有效期还剩 ${seconds} 秒` : "确认已过期";
      if (seconds <= 0 && counter.nextElementSibling) counter.nextElementSibling.textContent = "重新预览";
    }
    const rootVisible = Boolean(root?.isConnected && !root.hidden);
    const expiryNodes = rootVisible ? root.querySelectorAll("[data-expiry]") : [];
    expiryNodes.forEach((el) => {
      const seconds = Math.ceil(Number(el.dataset.expiry) - Date.now() / 1000);
      el.textContent = seconds > 0 ? `还剩 ${Math.floor(seconds / 3600)} 小时 ${Math.floor(seconds / 60) % 60} 分 ${seconds % 60} 秒` : "等待回收";
    });
    if (!counter && !expiryNodes.length && timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  function renew(item) {
    const body = modal("延长租约");
    const hours = node("input");
    Object.assign(hours, { type: "number", min: 1, max: 720, step: 1, value: 3, required: true });
    const label = node("label", "ops-row", "续期小时数（1–720）");
    label.append(hours);
    const date = node("p", "ops-note");
    const update = () => {
      date.textContent = hours.validity.valid ? "续期后到期时间 " +
        new Date((item.expires_at + hours.valueAsNumber * 3600) * 1000).toLocaleString() : "请输入 1–720 的整数";
    };
    update();
    hours.addEventListener("input", update);
    const save = button("确认续期", async () => {
      if (!hours.reportValidity()) return;
      const version = epoch;
      save.disabled = true;
      try {
        const result = await post(`/api/leases/${encodeURIComponent(item.id)}/renew`, {
          hours: hours.valueAsNumber, expected_expires_at: item.expires_at,
        });
        if (version !== epoch) return;
        if (body.isConnected) close();
        toast("已续期至 " + new Date(result.expires_at * 1000).toLocaleString());
        void refresh();
      } catch (err) {
        if (!body.isConnected) return;
        date.textContent = err.message;
        save.disabled = false;
      }
    }, "primary");
    body.append(node("strong", "", item.assignee_name + " · " + item.worker_id), label, date, save);
  }

  async function revoke(item, triggerBtn = null) {
    if (revoking.has(item.id)) return;
    const pool = item.lease_type === "api" && item.exclusive;
    const version = epoch;
    const ok = await uiConfirm({
      title: "确认收回租约？",
      message: `确定收回「${item.assignee_name}」的租约？${pool ? "无其他有效租约时将归还公共池。" : ""}`,
      confirmText: "收回租约",
      cancelText: "取消",
      danger: true,
    });
    if (!ok || version !== epoch) return;
    revoking.add(item.id);
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      const data = await api(`/api/leases/${encodeURIComponent(item.id)}?return_to_pool=${pool}`, { method: "DELETE" });
      if (version !== epoch) return;
      toast(data.message || "已收回租约");
      void refresh();
    } catch (err) {
      if (epoch === version) toast(err.message);
    } finally {
      revoking.delete(item.id);
      if (triggerBtn?.isConnected) triggerBtn.disabled = false;
    }
  }

  function drawLeases() {
    const target = root.querySelector(".ops-leases");
    const rows = history ?? workers.flatMap((w) => (w.active_leases || []).map((l) => ({ ...l, worker_id: w.id })));
    const signature = JSON.stringify([history !== null, rows.map((l) => [l.id, l.expires_at, l.revoked_at])]);
    if (signature === target.signature) return;
    target.signature = signature;
    target.replaceChildren();
    if (!rows.length) target.append(node("p", "ops-skipped", history ? "暂无历史租约" : "暂无有效租约，可选择就绪实例分配成员。"));
    for (const item of rows) {
      const row = node("div", "ops-row");
      const main = node("div", "ops-main");
      const title = [item.assignee_name, item.worker_id, item.lease_type.toUpperCase(), item.exclusive ? "独占" : "共享"];
      const time = node("small", "", "长期有效");
      if (history) {
        const revoked = item.revoked_at && item.expires_at && item.revoked_at >= item.expires_at;
        const expired = revoked || !item.revoked_at;
        time.textContent = (expired ? "到期 " : "收回 ") +
          new Date((expired ? item.expires_at : item.revoked_at) * 1000).toLocaleString();
      } else if (item.expires_at) {
        time.dataset.expiry = String(item.expires_at);
        time.title = new Date(item.expires_at * 1000).toLocaleString();
      }
      main.append(node("strong", "", title.join(" · ")), time);
      row.append(main);
      if (!history) {
        if (item.expires_at) row.append(button("续期", () => renew(item)));
        const revokeBtn = button("收回", () => revoke(item, revokeBtn));
        row.append(revokeBtn);
      }
      target.append(row);
    }
  }

  function mount(container) {
    root = container;
    const batch = node("section", "ops-card");
    const actions = node("div", "ops-row");
    const submit = button("预览所选", () => preview([...selected]), "primary");
    submit.classList.add("ops-submit");
    actions.append(node("h2", "ops-main", "批量操作"), submit, button("停止全部账号的实例", () => preview(), "danger"));
    batch.append(actions, node("p", "ops-skipped", "勾选实例即可预览停止与排空范围。有效租约受保护。"), node("div", "ops-workers"));
    const recent = node("section", "ops-card ops-recent");
    recent.hidden = true;
    recent.append(node("h2", "", "最近一次操作"), node("div", "ops-results"));
    const center = node("section", "ops-card");
    const header = node("div", "ops-row");
    const filter = button("查看历史", async () => {
      const version = epoch;
      filter.disabled = true;
      try {
        if (history === null) {
          const data = await api("/api/leases?active_only=false");
          if (epoch !== version || !filter.isConnected) return;
          history = data.leases.filter((item) => !item.active);
        } else history = null;
        filter.textContent = history ? "返回有效租约" : "查看历史";
        drawLeases();
        tick();
      } catch (err) {
        if (version === epoch) toast(err.message);
      } finally {
        filter.disabled = false;
      }
    });
    header.append(node("h2", "ops-main", "租约中心"), filter);
    center.append(header, node("div", "ops-leases"));
    root.replaceChildren(batch, recent, center);
  }

  function count() {
    const submit = root.querySelector(".ops-submit");
    submit.disabled = !selected.size;
    submit.textContent = `预览所选（${selected.size}）`;
  }

  function sync(state) {
    if (!results.length || state.stale) return;
    workers = state.workers || [];
    updateResults();
  }

  function render(container, state) {
    if (!container) return;
    if (container !== root || !root.querySelector(".ops-workers")) mount(container);
    workers = state.workers || [];
    const active = workers.filter((w) => !["stopped", "idle"].includes(w.phase));
    const list = root.querySelector(".ops-workers");
    const signature = JSON.stringify(active.map((w) =>
      [w.id, w.account_label, workerName(w), w.phase, w.active_leases?.map((l) => [l.id, l.exclusive])]));
    if (list.signature !== signature) {
      list.signature = signature;
      list.replaceChildren();
      for (const id of selected) if (!active.some((w) => w.id === id)) selected.delete(id);
      if (!active.length) list.append(node("p", "ops-skipped", "当前没有活动实例。"));
      for (const w of active) {
        const row = node("div", "ops-row");
        const label = node("label", "ops-main");
        const box = node("input");
        box.type = "checkbox";
        box.checked = selected.has(w.id);
        box.addEventListener("change", () => {
          if (box.checked) selected.add(w.id);
          else selected.delete(w.id);
          count();
        });
        label.append(box, node("span", "", w.account_label + " · " + workerName(w)));
        row.append(label, node("span", "ops-skipped", phases[w.phase] || w.phase));
        if (w.phase === "ready" && !w.active_leases?.some((l) => l.exclusive) && window.openLeaseModal) {
          row.append(button("分配成员", () => window.openLeaseModal(w)));
        }
        list.append(row);
      }
    }
    count();
    drawLeases();
    if (!state.stale) updateResults();
    tick();
    ensureTimer();
  }

  function reset() {
    epoch++;
    close();
    selected.clear();
    revoking.clear();
    history = null;
    workers = [];
    results = [];
    root?.replaceChildren();
    root = null;
    clearInterval(timer);
    timer = null;
  }

  window.Operations = {
    init(options) { ({ api, refresh, toast } = options); },
    stopAll: () => preview(), stopOne: (id) => preview([id]), render, sync, reset,
  };
})();
