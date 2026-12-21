(() => {
  "use strict";
  let root, api, loaded, version = 0;
  let lastUnread = 0;
  const fields = {
    interval: ["自动采样间隔（分钟）", 1440],
    retain_days: ["保留天数", 3650],
    low_balance: ["余额低于（CU）", 10000000],
    high_rate: ["消耗达到（CU/h）", 10000000],
    hunt_minutes: ["抢卡等待（分钟）", 10080],
    quiet_minutes: ["重复告警静默（分钟）", 10080],
  };
  const fmt = t => new Date(t * 1000).toLocaleString("zh-CN", { hour12: false });
  const $ = id => document.getElementById(id);

  async function uiConfirm(opts) {
    if (window.PanelUI?.confirm) return Boolean(await window.PanelUI.confirm(opts));
    const text = opts.title ? `${opts.title}\n${opts.message || ""}` : (opts.message || "");
    return window.confirm(text);
  }

  function niceCeiling(value) {
    if (value <= 1) return 1;
    const exp = Math.pow(10, Math.floor(Math.log10(value)));
    const frac = value / exp;
    const nice = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 5 ? 5 : 10;
    return nice * exp;
  }

  function formatPointSummary(p) {
    const tags = [];
    if (p.refill) tags.push("余额增加");
    if (p.gap) tags.push("前段缺测");
    const extra = tags.length ? ` · ${tags.join(" · ")}` : "";
    return `${fmt(p.at)} · 余额 ${Number(p.balance).toFixed(2)} CU · 消耗 ${Number(p.rate || 0).toFixed(2)} CU/h${extra}`;
  }

  function renderChart(data) {
    const points = data.points || [];
    const chart = $("cuChart");
    chart.replaceChildren();
    if (!points.length) {
      const empty = document.createElement("p");
      empty.className = "empty-state";
      empty.textContent = "暂无采样记录。可从总览点击「刷新采样」或在下方开启自动采样。";
      chart.append(empty);
      return;
    }

    const latest = points.at(-1);
    const peak = niceCeiling(Math.max(1, ...points.map(p => Number(p.balance) || 0)));
    const padL = 62, padR = 18, padT = 18, padB = 24;
    const width = 800, height = points.length === 1 ? 136 : 180;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const yFor = bal => padT + plotH * (1 - Math.max(0, Number(bal) || 0) / peak);

    const gridTicks = [0, peak / 2, peak];
    const gridSvg = gridTicks.map(tick => {
      const y = yFor(tick).toFixed(1);
      const label = tick >= 100 ? Math.round(tick) : Number(tick.toFixed(1));
      return `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3"/>` +
        `<text x="${padL - 8}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="var(--muted)">${label}</text>`;
    }).join("");

    if (points.length === 1) {
      const p = points[0];
      const cx = (padL + plotW / 2).toFixed(1);
      const cyNum = yFor(p.balance);
      const cy = cyNum.toFixed(1);
      const labelY = (cyNum - 14 < padT + 6 ? cyNum + 22 : cyNum - 14).toFixed(1);
      chart.innerHTML = `<div class="cu-line"><strong>最近余额 ${Number(p.balance).toFixed(2)} CU</strong>
        <span>消耗 ${Number(p.rate || 0).toFixed(2)} CU/h · 已观测下降 ${data.spent} CU · 余额增加 ${data.refills} 次 · 缺测 ${data.gaps} 段</span></div>
        <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="单次采样余额快照">
          ${gridSvg}
          <circle cx="${cx}" cy="${cy}" r="11" fill="var(--accent)" opacity="0.18"/>
          <circle cx="${cx}" cy="${cy}" r="5" fill="var(--accent)"/>
          <text x="${cx}" y="${labelY}" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text)">${Number(p.balance).toFixed(2)} CU</text>
        </svg>
        <div class="cu-line muted small"><span>采样于 ${fmt(p.at)}</span><span>当前仅有 1 次采样，再次采样后将绘制余额变化趋势</span></div>`;
      return;
    }

    const span = points.at(-1).at - points[0].at;
    const coords = points.map((p, i) => ({
      x: padL + (span > 0 ? plotW * (p.at - points[0].at) / span : (plotW * i) / (points.length - 1)),
      y: yFor(p.balance),
      p,
    }));

    let solidPath = "";
    let gapPath = "";
    coords.forEach((c, i) => {
      const prev = coords[i - 1];
      if (!prev) {
        solidPath += `M${c.x.toFixed(1)} ${c.y.toFixed(1)} `;
      } else if (c.p.gap || c.p.refill) {
        gapPath += `M${prev.x.toFixed(1)} ${prev.y.toFixed(1)} L${c.x.toFixed(1)} ${c.y.toFixed(1)} `;
        solidPath += `M${c.x.toFixed(1)} ${c.y.toFixed(1)} `;
      } else {
        solidPath += `L${c.x.toFixed(1)} ${c.y.toFixed(1)} `;
      }
    });

    const escAttr = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    const markers = coords.map((c, i) => {
      const r = c.p.refill ? 5 : 3.2;
      const fill = c.p.refill ? "var(--keepalive)" : "var(--accent)";
      const desc = escAttr(formatPointSummary(c.p));
      return `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="${r}" fill="${fill}" data-idx="${i}" tabindex="0" role="button" aria-label="${desc}" style="cursor:pointer"><title>${desc}</title></circle>`;
    }).join("");

    const lastCoord = coords.at(-1);
    chart.innerHTML = `<div class="cu-line"><strong>最近余额 ${Number(latest.balance).toFixed(2)} CU</strong>
      <span>已观测下降 ${data.spent} CU · 余额增加 ${data.refills} 次 · 缺测 ${data.gaps} 段</span></div>
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="采样余额变化趋势">
        ${gridSvg}
        ${gapPath ? `<path d="${gapPath}" fill="none" stroke="var(--muted)" stroke-width="1.4" stroke-dasharray="4 4" opacity="0.5"/>` : ""}
        <path d="${solidPath}" fill="none" stroke="var(--accent)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
        <circle id="cuActiveRing" cx="${lastCoord.x.toFixed(1)}" cy="${lastCoord.y.toFixed(1)}" r="8" fill="none" stroke="var(--accent)" stroke-width="2" opacity="0.55"/>
        ${markers}
      </svg>
      <div class="cu-line muted small"><span>${fmt(points[0].at)}</span><span>${fmt(latest.at)}</span></div>
      <div id="cuReadout" class="cu-line muted small" role="status">最新：${formatPointSummary(latest)}</div>
      <p class="muted small">最近 ${points.length} 次采样 · 本地时间。断点不计入下降量，橙点表示充值或余额增加。悬停或聚焦数据点可查看详情。</p>`;

    const svg = chart.querySelector("svg");
    const ring = chart.querySelector("#cuActiveRing");
    const readout = chart.querySelector("#cuReadout");
    const activate = target => {
      const circle = target?.closest?.("circle[data-idx]");
      if (!circle) return;
      const idx = Number(circle.dataset.idx);
      const c = coords[idx];
      if (!c) return;
      ring.setAttribute("cx", c.x.toFixed(1));
      ring.setAttribute("cy", c.y.toFixed(1));
      ring.setAttribute("stroke", c.p.refill ? "var(--keepalive)" : "var(--accent)");
      readout.textContent = `采样 #${idx + 1}：${formatPointSummary(c.p)}`;
    };
    svg.addEventListener("mouseover", ev => activate(ev.target));
    svg.addEventListener("focusin", ev => activate(ev.target));
    svg.addEventListener("click", ev => activate(ev.target));
    svg.addEventListener("keydown", ev => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        activate(ev.target);
      }
    });
  }

  function renderInbox(items) {
    const list = $("inbox");
    const unreadCount = items.filter(note => !note.read).length;
    lastUnread = unreadCount;
    window.PanelUI?.setUsageUnread?.(unreadCount);
    const readBtn = $("usageRead");
    if (readBtn) {
      readBtn.disabled = unreadCount === 0;
      readBtn.textContent = unreadCount > 0 ? `全部已读（${unreadCount}）` : "全部已读";
    }
    if (!items.length) {
      const li = document.createElement("li");
      li.className = "muted small";
      li.textContent = "暂无提醒";
      list.replaceChildren(li);
      return;
    }
    list.replaceChildren(...items.map(note => {
      const li = document.createElement("li");
      const badge = document.createElement("span");
      badge.className = note.read ? "pill pill-muted" : "pill pill-warn";
      badge.textContent = note.read ? "已读" : "未读";
      const meta = document.createElement("span");
      meta.className = "muted small";
      meta.textContent = " " + fmt(note.at) + " · ";
      const text = document.createElement("span");
      text.textContent = note.text;
      li.append(badge, meta, text);
      return li;
    }));
  }

  async function load(settings = false, { keepStatus = false } = {}) {
    const token = ++version;
    const reloadBtn = $("usageReload");
    if (reloadBtn) {
      reloadBtn.disabled = true;
      reloadBtn.textContent = "刷新中…";
    }
    if (!keepStatus && $("usageResult")) $("usageResult").textContent = "";
    try {
      const data = await api("/api/usage?account_id=" + encodeURIComponent($("cuAccount").value));
      if (token !== version || !root) return;
      if (settings) {
        for (const field of Object.keys(fields)) $("usage-" + field).value = data.preferences[field];
        $("usageBark").checked = data.preferences.bark;
        loaded = data.preferences;
        $("usageSave").disabled = false;
      }
      renderChart(data);
      renderInbox(data.inbox || []);
    } catch (e) {
      if (token === version && root && $("usageResult")) $("usageResult").textContent = e.message;
    } finally {
      if (token === version && root && reloadBtn) {
        reloadBtn.disabled = false;
        reloadBtn.textContent = "刷新记录";
      }
    }
  }

  function render(container, state, request) {
    api = request;
    if (root !== container) {
      root = container;
      root.innerHTML = `<div class="card-head"><h2>计算单元余额</h2>
          <div class="card-head-btns">
            <select id="cuAccount" aria-label="用量账号" class="select-sm"></select>
            <button id="usageReload" type="button" class="btn btn-secondary btn-sm">刷新记录</button>
          </div>
        </div>
        <div id="cuChart"></div>
        <div class="card-head"><h2>站内通知</h2>
          <button type="button" class="btn btn-ghost btn-sm" id="usageRead" disabled>全部已读</button>
        </div>
        <ul id="inbox" class="usage-inbox"></ul>
        <div class="card-head"><h2>采样与提醒设置</h2></div>
        <p class="muted small">0 表示关闭相应规则或不清理记录。静默期至少 5 分钟。每个账号单独判断，告警不会自动停卡。</p>
        <form id="usageForm"><div class="adv-panel">${Object.entries(fields).map(([id, [name, max]]) =>
          `<label class="adv-item">${name}<input id="usage-${id}" type="number" class="input-sm" min="${id === "quiet_minutes" ? 5 : 0}" max="${max}" required step="${max === 10000000 ? "any" : 1}"></label>`).join("")}</div>
        <label class="adv-check"><input type="checkbox" id="usageBark"><span>同时发送 Bark 摘要</span></label>
        <button id="usageSave" type="submit" class="btn btn-primary btn-sm" disabled>保存设置</button></form>
        <p id="usageResult" class="muted small" role="status"></p>`;
      $("cuAccount").onchange = () => load();
      $("usageReload").onclick = () => load(!loaded);
      $("usageRead").onclick = async () => {
        const readBtn = $("usageRead");
        if (readBtn.disabled) return;
        const token = version;
        readBtn.disabled = true;
        readBtn.textContent = "处理中…";
        try {
          await api("/api/usage/read", { method: "POST" });
          if (token !== version || !root) return;
          await load();
        } catch (e) {
          if (root && $("usageResult")) $("usageResult").textContent = e.message;
          if (root && readBtn) {
            readBtn.disabled = lastUnread === 0;
            readBtn.textContent = lastUnread > 0 ? `全部已读（${lastUnread}）` : "全部已读";
          }
        }
      };
      $("usageForm").onsubmit = async e => {
        e.preventDefault();
        const saveBtn = $("usageSave");
        if (saveBtn.disabled) return;
        const prefs = Object.fromEntries(Object.keys(fields).map(k => [k, Number($("usage-" + k).value)]));
        prefs.bark = $("usageBark").checked;
        if (prefs.retain_days && prefs.retain_days !== loaded?.retain_days) {
          const ok = await uiConfirm({
            title: "确认开启历史清理？",
            message: `将定期永久删除超过 ${prefs.retain_days} 天的采样记录，此操作不可撤销。确认继续？`,
            confirmText: "确认保存",
            cancelText: "取消",
            danger: true,
          });
          if (!ok || !root) return;
        }
        const token = version;
        saveBtn.disabled = true;
        saveBtn.textContent = "保存中…";
        try {
          loaded = await api("/api/usage", { method: "PUT", body: JSON.stringify(prefs) });
          if (token !== version || !root) return;
          $("usageResult").textContent = "设置已保存";
          await load(false, { keepStatus: true });
        } catch (err) {
          if (root && $("usageResult")) $("usageResult").textContent = err.message;
        } finally {
          if (root && saveBtn) {
            saveBtn.disabled = false;
            saveBtn.textContent = "保存设置";
          }
        }
      };
    }
    const accounts = state.accounts.map(a => [a.id, a.display_name || a.label]);
    const sel = $("cuAccount");
    if (sel.dataset.key !== JSON.stringify(accounts)) {
      const previous = sel.value || state.selectedAccountId;
      sel.replaceChildren(...accounts.map(([id, label]) => new Option(label, id)));
      if (accounts.some(([id]) => id === previous)) sel.value = previous;
      sel.dataset.key = JSON.stringify(accounts);
      void load(!loaded);
    }
  }

  window.Usage = {
    render,
    reset() {
      version++;
      lastUnread = 0;
      root = null;
      loaded = null;
      window.PanelUI?.setUsageUnread?.(0);
    },
  };
})();
