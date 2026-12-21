(() => {
  "use strict";

  // Never persist inputs, results or credentials in localStorage, URLs or usage data.
  let view = null;
  let requested = "";
  const TTS_MAX_CHARS = 1000;
  const modes = {
    chat: [["stream", "聊天 · SSE"], ["json", "聊天 · JSON"]],
    laya: [["laya", "Laya · 原生 JSON"], ["stream", "聊天 · SSE"], ["json", "聊天 · JSON"]],
    tts: [["tts", "语音试听 · WAV"]],
    avatar: [["avatar", "数字人预览 · MP4"]],
  };
  const engineLabels = {
    llama_cpp: "聊天 (llama.cpp)",
    laya: "Laya 分类",
    tts: "语音合成 (TTS)",
    flashhead: "数字人 (FlashHead)",
    joyai: "实时换装 (JoyAI)",
    ssh: "SSH 开发机",
  };
  const classification = JSON.stringify({
    state: { text: "你好，请介绍一下这个功能。" },
    questions: { intent: {
      type: "choice", instructions: "判断意图",
      criteria: { greeting: "问候", question: "问题", task: "请求执行任务" },
    }},
  }, null, 2);

  function extractError(text, status) {
    const trimmed = String(text || "").trim();
    if (trimmed) {
      try {
        const parsed = JSON.parse(trimmed);
        const detail = parsed?.detail ?? parsed?.error ?? parsed?.message;
        if (typeof detail === "string" && detail.trim()) {
          return `请求失败（HTTP ${status}）：${detail.trim()}`;
        }
        if (detail && typeof detail === "object") {
          const msg = detail.message || detail.detail || JSON.stringify(detail);
          return `请求失败（HTTP ${status}）：${msg}`;
        }
      } catch { /* non-JSON error body */ }
      return `请求失败（HTTP ${status}）：${trimmed.slice(0, 400)}`;
    }
    return `请求失败（HTTP ${status}）`;
  }

  function reset() {
    requested = "";
    if (!view) return;
    view.run?.abort();
    view.stats?.abort();
    if (view.url) URL.revokeObjectURL(view.url);
    view.root.replaceChildren();
    view = null;
  }

  function mount(root) {
    reset();
    root.innerHTML = `
    <section class="pg-panel">
      <p>发送后会使用公共池的算力。输入与结果仅在当前页面展示，上传的素材会在远端实例处理和缓存。</p>
      <div class="pg-grid">
        <div>
          <div class="pg-row">
            <label>模型<select data-pg="model"></select></label>
            <label>调用方式<select data-pg="mode"></select></label>
          </div>
          <p data-pg="availability"></p>
          <label class="pg-separate" data-pg="plain">输入文本<textarea rows="5" maxlength="16000" placeholder="输入一条测试消息…" data-pg="text" autocomplete="off"></textarea></label>
          <p data-pg="modeHint" aria-live="polite"></p>
          <label class="pg-separate" data-pg="native" hidden>分类请求 JSON<textarea rows="14" style="min-height:240px" maxlength="60000" data-pg="laya" spellcheck="false" autocomplete="off"></textarea></label>
          <div data-pg="uploads" hidden>
            <label class="pg-separate">头像 · PNG 或 JPG<input type="file" accept="image/jpeg,image/png" data-pg="image"></label>
            <label class="pg-separate">音频 · 短 WAV<input type="file" accept="audio/wav,.wav" data-pg="audio"></label>
            <p>每个文件最多 4 MB。请使用有权处理的素材。预览会先准备头像，再渲染视频。</p>
          </div>
          <div class="pg-row">
            <button type="button" data-pg="send">发送测试</button>
            <button type="button" data-pg="cancel" hidden>停止接收</button>
          </div>
        </div>
        <div style="min-width:0">
          <h3>响应</h3>
          <p data-pg="timing" role="status">尚未发送请求</p>
          <pre data-pg="result" tabindex="0" aria-label="调试响应">响应内容会显示在这里。</pre>
          <div data-pg="player"></div>
        </div>
      </div>
    </section>
    <section class="pg-panel">
      <div class="pg-row">
        <h2>服务质量</h2>
        <div class="pg-row">
          <select data-pg="period" aria-label="统计时段">
            <option value="15">近 15 分钟</option>
            <option value="60" selected>近 1 小时</option>
            <option value="1440">近 24 小时</option>
          </select>
          <button type="button" data-pg="refresh">刷新统计</button>
        </div>
      </div>
      <p>仅统计本次启动以来进入调度的请求，包含在线调试。每个请求只计一次，重试单列。首条事件仅统计 SSE，Laya 返回整段分类结果。</p>
      <p data-pg="coverage" role="status"></p>
      <div data-pg="quality"></div>
    </section>`;
    const $ = name => root.querySelector('[data-pg="' + name + '"]');
    const v = { root, $, rows: [], stale: false, run: null, stats: null, url: "", signature: "" };
    view = v;
    $("laya").value = classification;
    $("model").addEventListener("change", () => update(v));
    $("mode").addEventListener("change", () => update(v));
    $("text").addEventListener("input", () => updateModeHint(v));
    $("refresh").addEventListener("click", () => stats(v));
    $("period").addEventListener("change", () => stats(v));
    $("send").addEventListener("click", () => run(v));
    $("cancel").addEventListener("click", () => v.run?.abort());
    stats(v);
  }

  function updateModeHint(v) {
    const { $ } = v;
    const item = v.rows.find(m => m.name === $("model").value);
    const service = item?.service;
    const mode = $("mode").value;
    const hint = $("modeHint");
    let overTts = false;
    if (mode === "tts") {
      const len = $("text").value.trim().length;
      overTts = len > TTS_MAX_CHARS;
      hint.hidden = false;
      hint.textContent = overTts
        ? `已输入 ${len} / ${TTS_MAX_CHARS} 字符（超出上限，请精简后再发送）`
        : `语音合成文本长度：${len} / ${TTS_MAX_CHARS} 字符`;
      hint.style.color = overTts ? "var(--err-text)" : "";
    } else if (mode === "stream" || mode === "json") {
      hint.hidden = false;
      hint.style.color = "";
      const layaNote = mode === "stream" && service === "laya" ? " · Laya 按整条分类结果封装为 SSE 返回" : "";
      hint.textContent = `单次聊天调试上限 max_tokens = 512${layaNote}`;
    } else {
      hint.hidden = true;
      hint.textContent = "";
      hint.style.color = "";
    }
    $("send").disabled = !!v.run || v.stale || !item?.can_test || !mode || overTts;
  }

  function update(v) {
    const { $ } = v;
    const item = v.rows.find(m => m.name === $("model").value);
    const service = item?.service;
    if ($("mode").dataset.service !== (service || "")) {
      $("mode").dataset.service = service || "";
      const opts = modes[service] || [];
      $("mode").replaceChildren(...(opts.length
        ? opts.map(([key, label]) => new Option(label, key))
        : [new Option("暂不支持在线调试", "")]));
    }
    const mode = $("mode").value;
    $("native").hidden = mode !== "laya";
    $("plain").hidden = !["stream", "json", "tts"].includes(mode);
    $("uploads").hidden = mode !== "avatar";
    $("text").placeholder = mode === "tts"
      ? `输入要合成为语音的文本（1–${TTS_MAX_CHARS} 字符）…`
      : "输入一条测试消息…";
    $("availability").textContent = v.stale ? "状态已过期，请等待重新连接。" :
      (item?.reason || "未找到可调试的模型。");
    $("cancel").hidden = !v.run;
    $("model").disabled = $("mode").disabled = !!v.run;
    updateModeHint(v);
  }

  function render(root, state) {
    if (!root) return;
    const pending = requested;
    if (view?.root !== root || !root.querySelector("[data-pg=model]")) mount(root);
    const v = view;
    const rows = [...(state.model_availability || state.modelAvailability || [])];
    const host = rows.find(m => m.supports_tts && m.can_test);
    if (host && !rows.some(m => m.name === "voxcpm2")) {
      rows.push({ name: "voxcpm2", service: "tts", can_test: true, reason: "H100 伴随语音服务" });
    }
    v.stale = Boolean(state.stale);
    v.rows = rows;
    const sig = JSON.stringify(rows.map(m => [m.name, m.service]));
    const model = v.$("model");
    if (sig !== v.signature) {
      const prev = model.value;
      v.signature = sig;
      model.replaceChildren(...rows.map(m => new Option(m.name, m.name)));
      model.value = rows.find(m => m.name === prev)?.name || rows.find(m => m.can_test)?.name || rows[0]?.name || "";
    }
    if (pending && rows.some(m => m.name === pending)) {
      model.value = pending;
      requested = "";
    }
    update(v);
  }

  function select(name) {
    requested = name;
    if (view && !view.run && view.rows.some(m => m.name === name)) {
      view.$("model").value = name;
      requested = "";
      update(view);
    }
  }

  async function stats(v) {
    const { $ } = v;
    v.stats?.abort();
    const ctl = v.stats = new AbortController();
    const refreshBtn = $("refresh");
    refreshBtn.disabled = true;
    $("coverage").textContent = "正在读取统计…";
    try {
      const resp = await fetch("/api/quality?minutes=" + encodeURIComponent($("period").value), { signal: ctl.signal });
      if (resp.status === 401) {
        window.PanelUI?.handleUnauthorized?.("访问已过期，请重新登录");
        return;
      }
      if (!resp.ok) throw new Error(extractError(await resp.text(), resp.status));
      const data = await resp.json();
      if (ctl.signal.aborted || view !== v) return;
      const stamp = t => new Date(t * 1000).toLocaleString("zh-CN", { hour12: false });
      $("coverage").textContent = stamp(data.since) + " 至 " + stamp(data.until) + (data.rows.length ? "" : " · 暂无请求");
      $("quality").replaceChildren();
      for (const row of data.rows) {
        const block = document.createElement("div");
        block.className = "pg-metric";
        const title = document.createElement("b");
        title.textContent = row.model + " · " + (engineLabels[row.engine] || row.engine);
        const count = document.createElement("p");
        count.textContent = "请求 " + row.requests + " · 成功 " + row.succeeded + " · 失败 " + row.failed +
          " · 节点尝试 " + row.attempts + " · 重试 " + row.retries;
        const times = document.createElement("div");
        times.className = "pg-time";
        for (const [label, ms] of [["平均排队", row.queue_ms], ["平均首条事件", row.first_event_ms], ["平均总耗时", row.elapsed_ms]]) {
          const cell = document.createElement("span"), value = document.createElement("b");
          value.textContent = ms == null ? "—" : ms + " ms";
          cell.append(label, value);
          times.append(cell);
        }
        block.append(title, count, times);
        $("quality").append(block);
      }
    } catch (error) {
      if (!ctl.signal.aborted && view === v) $("coverage").textContent = error.message;
    } finally {
      if (view === v && v.stats === ctl) refreshBtn.disabled = false;
    }
  }

  function asBase64(file, kindLabel) {
    if (!file) throw new Error(`请先选择${kindLabel}文件。`);
    if (file.size < 1 || file.size > 4000000) throw new Error(`${kindLabel}文件大小须在 1 字节至 4 MB 之间。`);
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || "").split(",")[1] || "");
      reader.onerror = () => reject(new Error(`无法读取${kindLabel}文件。`));
      reader.readAsDataURL(file);
    });
  }

  async function run(v) {
    const { $ } = v;
    if (v.run || $("send").disabled) return;
    const controller = v.run = new AbortController();
    const model = $("model").value, mode = $("mode").value;
    const start = performance.now();
    let first = null;
    let sent = false;
    let unauthorized = false;
    const timing = message => {
      const total = Math.round(performance.now() - start);
      $("timing").textContent = message + (first !== null ? " · 首条事件 " + first + " ms" : "") + " · 耗时 " + total + " ms";
    };
    const call = async (operation, body) => {
      sent = true;
      const resp = await fetch("/api/playground", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, operation, body }),
        signal: controller.signal,
      });
      if (resp.status === 401) {
        unauthorized = true;
        window.PanelUI?.handleUnauthorized?.("访问已过期，请重新登录");
        throw Object.assign(new Error("访问已过期，请重新登录"), { unauthorized: true });
      }
      if (!resp.ok) {
        const text = await resp.text();
        throw new Error(extractError(text, resp.status));
      }
      return resp;
    };
    update(v);
    if (v.url) URL.revokeObjectURL(v.url);
    v.url = "";
    $("player").replaceChildren();
    $("result").textContent = "";
    $("timing").textContent = "正在发送…";
    try {
      const text = $("text").value.trim();
      let resp;
      if (mode === "avatar") {
        const avatar_id = "preview-" + Array.from(crypto.getRandomValues(new Uint8Array(12)), n => n.toString(16).padStart(2, "0")).join("");
        const [image_b64, audio_b64] = await Promise.all([
          asBase64($("image").files[0], "头像图片"),
          asBase64($("audio").files[0], "WAV 音频"),
        ]);
        $("timing").textContent = "正在准备头像…";
        await (await call("prepare", { avatar_id, image_b64 })).json();
        $("timing").textContent = "正在渲染视频…";
        resp = await call("render", { avatar_id, audio_b64 });
      } else if (mode === "laya") {
        let layaBody;
        try {
          layaBody = JSON.parse($("laya").value);
        } catch {
          throw new Error("分类请求 JSON 格式无效，请检查引号、逗号与括号是否匹配。");
        }
        if (!layaBody || typeof layaBody !== "object" || Array.isArray(layaBody)) {
          throw new Error("分类请求必须是 JSON 对象，且包含 state 与 questions 字段。");
        }
        resp = await call("laya", layaBody);
      } else {
        if (!text) throw new Error("请输入测试文本。");
        if (mode === "tts" && text.length > TTS_MAX_CHARS) {
          throw new Error(`语音合成文本不能超过 ${TTS_MAX_CHARS} 字符（当前 ${text.length} 字符）。`);
        }
        resp = mode === "tts" ? await call("tts", { input: text }) :
          await call("chat", { messages: [{ role: "user", content: text }], stream: mode === "stream" });
      }
      if (resp.headers.get("content-type")?.startsWith("text/event-stream")) {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const { value, done } = await reader.read();
          if (controller.signal.aborted || view !== v) return;
          buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
          if (first === null && /\r?\n\r?\n/.test(buffer)) {
            first = Math.round(performance.now() - start);
            timing("正在接收");
          }
          $("result").textContent = buffer;
          if (done) break;
        }
        if (!buffer.includes("data: [DONE]")) throw new Error("事件流未收到结束标记，已保留收到的片段。");
      } else if (["avatar", "tts"].includes(mode)) {
        const blob = await resp.blob();
        if (view !== v || controller.signal.aborted) return;
        v.url = URL.createObjectURL(blob);
        const player = document.createElement(mode === "tts" ? "audio" : "video");
        player.controls = true;
        player.src = v.url;
        $("player").append(player);
        $("result").textContent = blob.type + " · " + blob.size.toLocaleString() + " 字节";
      } else {
        $("result").textContent = JSON.stringify(await resp.json(), null, 2);
      }
      timing("HTTP " + resp.status);
    } catch (error) {
      if (view !== v || error?.unauthorized) return;
      const cancelled = controller.signal.aborted;
      const suffix = cancelled ? "已停止接收，远端任务可能仍在执行。" : error.message;
      const prev = $("result").textContent;
      $("result").textContent = prev ? `${prev.replace(/\n+$/, "")}\n\n${suffix}` : suffix;
      timing(cancelled ? "已取消" : "请求未完成");
    } finally {
      if (view === v) {
        v.run = null;
        update(v);
        if (sent && !unauthorized) stats(v);
      }
    }
  }

  window.Playground = { render, select, reset };
})();
