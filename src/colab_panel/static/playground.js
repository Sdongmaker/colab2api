(() => {
  "use strict";

  // Never persist inputs, results or credentials in localStorage, URLs or usage data.
  let view = null;
  let requested = "";
  const modes = {
    chat: [["stream", "聊天 · SSE"], ["json", "聊天 · JSON"]],
    laya: [["laya", "Laya · 原生 JSON"], ["stream", "聊天 · SSE"], ["json", "聊天 · JSON"]],
    tts: [["tts", "语音试听 · WAV"]],
    avatar: [["avatar", "数字人预览 · MP4"]],
  };
  const classification = JSON.stringify({
    state: { text: "你好，请介绍一下这个功能。" },
    questions: { intent: {
      type: "choice", instructions: "判断意图",
      criteria: { greeting: "问候", question: "问题", task: "请求执行任务" },
    }},
  }, null, 2);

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
    <style>
      .pg-panel { background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:14px;padding:clamp(12px,2vw,22px);margin:0 0 16px;min-width:0 }
      .pg-panel h2 { margin:0;font-size:1.1rem;letter-spacing:.01em }
      .pg-panel h3 { margin:0;font-size:.95rem }
      .pg-panel [hidden] { display:none!important }
      .pg-panel .pg-row { display:flex;gap:12px;align-items:center;flex-wrap:wrap;justify-content:space-between;min-width:0 }
      .pg-panel .pg-grid { display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px;align-items:start;margin-top:14px }
      .pg-panel :is(button,input,select,textarea) { font:inherit;max-width:100%;min-width:0;min-height:44px;padding:8px 12px;border-radius:8px;border:1px solid var(--border);background:var(--card);color:var(--text) }
      .pg-panel button { font-weight:600;cursor:pointer }
      .pg-panel button[data-pg=send] { background:var(--accent);color:var(--card);border-color:var(--accent) }
      .pg-panel button:disabled { opacity:.55;cursor:not-allowed }
      .pg-panel label { display:grid;gap:5px;min-width:0;font-weight:600;flex:1 1 160px }
      .pg-panel label :is(select,input,textarea) { width:100%;font-weight:400 }
      .pg-panel label + .pg-separate,.pg-panel .pg-separate { margin:12px 0 }
      .pg-panel textarea { resize:vertical;min-height:136px }
      .pg-panel :focus-visible { outline:2px solid var(--accent);outline-offset:2px }
      .pg-panel p { font-size:.84rem;line-height:1.6;overflow-wrap:anywhere;margin:8px 0;color:var(--muted) }
      .pg-panel pre { white-space:pre-wrap;overflow-wrap:anywhere;overflow:auto;max-height:420px;min-height:138px;background:var(--bg);color:var(--text);font:13px/1.6 ui-monospace,monospace;padding:14px;border-radius:8px;margin:8px 0 }
      .pg-panel :is(audio,video) { width:100%;max-height:360px }
      .pg-metric { padding:14px 0 6px;border-top:1px solid var(--border);overflow-wrap:anywhere }
      .pg-metric b { font-weight:650;font-variant-numeric:tabular-nums }
      .pg-metric .pg-time { display:grid;grid-template-columns:repeat(auto-fit,minmax(88px,1fr));gap:10px;font-size:.78rem;color:var(--muted);margin-bottom:10px }
      .pg-time b { display:block;font-size:.94rem;color:var(--text);margin-top:3px }
    </style>
    <section class="pg-panel">
      <h2>在线调试</h2>
      <p>发送后会使用公共池的算力。输入与结果仅在当前页面展示，上传的素材会在远端实例处理和缓存。</p>
      <div class="pg-grid">
        <div>
          <div class="pg-row">
            <label>模型<select data-pg="model"></select></label>
            <label>调用方式<select data-pg="mode"></select></label>
          </div>
          <p data-pg="availability"></p>
          <label class="pg-separate" data-pg="plain">输入文本<textarea rows="5" maxlength="16000" placeholder="输入一条测试消息…" data-pg="text" autocomplete="off"></textarea></label>
          <label class="pg-separate" data-pg="native" hidden>分类请求 JSON<textarea rows="10" maxlength="60000" data-pg="laya" spellcheck="false" autocomplete="off"></textarea></label>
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
    $("refresh").addEventListener("click", () => stats(v));
    $("period").addEventListener("change", () => stats(v));
    $("send").addEventListener("click", () => run(v));
    $("cancel").addEventListener("click", () => v.run?.abort());
    stats(v);
  }

  function update(v) {
    const { $ } = v;
    const item = v.rows.find(m => m.name === $("model").value);
    const service = item?.service;
    if ($("mode").dataset.service !== (service || "")) {
      $("mode").dataset.service = service || "";
      $("mode").replaceChildren(...(modes[service] || []).map(([key, label]) => new Option(label, key)));
    }
    const mode = $("mode").value;
    $("native").hidden = mode !== "laya";
    $("plain").hidden = !["stream", "json", "tts"].includes(mode);
    $("uploads").hidden = mode !== "avatar";
    const note = mode === "stream" && service === "laya" ? " · Laya 按整条分类结果返回" : "";
    $("availability").textContent = v.stale ? "状态已过期，请等待重新连接。" :
      (item?.reason || "未找到可调试的模型。") + note;
    $("send").disabled = !!v.run || v.stale || !item?.can_test || !mode;
    $("cancel").hidden = !v.run;
    $("model").disabled = $("mode").disabled = !!v.run;
  }

  function render(root, state) {
    if (!root) return;
    const pending = requested;
    if (view?.root !== root || !root.querySelector("[data-pg=model]")) mount(root);
    const v = view;
    const rows = [...(state.model_availability || state.modelAvailability || [])];
    const host = rows.find(m => m.supports_tts && m.can_test);
    if (host && !rows.some(m => m.name === "voxcpm2")) {
      rows.push({name:"voxcpm2", service:"tts", can_test:true, reason:"H100 伴随语音服务"});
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
    const {$} = v;
    v.stats?.abort();
    const ctl = v.stats = new AbortController();
    $("coverage").textContent = "正在读取统计…";
    try {
      const resp = await fetch("/api/quality?minutes=" + $("period").value, {signal:ctl.signal});
      if (!resp.ok) throw new Error("读取统计失败 · HTTP " + resp.status);
      const data = await resp.json();
      if (ctl.signal.aborted || view !== v) return;
      const stamp = t => new Date(t * 1000).toLocaleString();
      $("coverage").textContent = stamp(data.since) + " 至 " + stamp(data.until) + (data.rows.length ? "" : " · 暂无请求");
      $("quality").replaceChildren();
      for (const row of data.rows) {
        const block = document.createElement("div");
        block.className = "pg-metric";
        const title = document.createElement("b");
        title.textContent = row.model + " · " + row.engine;
        const count = document.createElement("p");
        count.textContent = "请求 " + row.requests + " · 成功 " + row.succeeded + " · 失败 " + row.failed +
          " · 节点尝试 " + row.attempts + " · 重试 " + row.retries;
        const times = document.createElement("div");
        times.className = "pg-time";
        for (const [label, ms] of [["平均排队",row.queue_ms],["平均首条事件",row.first_event_ms],["平均总耗时",row.elapsed_ms]]) {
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
    }
  }

  function asBase64(file) {
    if (!file || file.size < 1 || file.size > 4000000) throw new Error("请选择不超过 4 MB 的头像和 WAV 音频。");
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = () => reject(new Error("无法读取文件。"));
      reader.readAsDataURL(file);
    });
  }

  async function run(v) {
    const {$} = v;
    if (v.run || $("send").disabled) return;
    const controller = v.run = new AbortController();
    const model = $("model").value, mode = $("mode").value;
    const start = performance.now();
    let first = null;
    let sent = false;
    const timing = message => {
      const total = Math.round(performance.now() - start);
      $("timing").textContent = message + (first !== null ? " · 首条事件 " + first + " ms" : "") + " · 耗时 " + total + " ms";
    };
    const call = async (operation, body) => {
      sent = true;
      const resp = await fetch("/api/playground", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({model, operation, body}), signal:controller.signal,
      });
      if (!resp.ok) {
        const text = await resp.text();
        throw new Error("HTTP " + resp.status + "\n" + text);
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
        const avatar_id = "preview-" + Array.from(crypto.getRandomValues(new Uint8Array(12)), n => n.toString(16).padStart(2,"0")).join("");
        const [image_b64, audio_b64] = await Promise.all([asBase64($("image").files[0]), asBase64($("audio").files[0])]);
        $("timing").textContent = "正在准备头像…";
        await (await call("prepare", {avatar_id, image_b64})).json();
        $("timing").textContent = "正在渲染视频…";
        resp = await call("render", {avatar_id, audio_b64});
      } else if (mode === "laya") {
        resp = await call("laya", JSON.parse($("laya").value));
      } else {
        if (!text) throw new Error("请输入测试文本。");
        resp = mode === "tts" ? await call("tts", {input:text}) :
          await call("chat", {messages:[{role:"user",content:text}], stream:mode === "stream"});
      }
      if (resp.headers.get("content-type")?.startsWith("text/event-stream")) {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const {value, done} = await reader.read();
          if (controller.signal.aborted || view !== v) return;
          buffer += decoder.decode(value || new Uint8Array(), {stream:!done});
          if (first === null && /\r?\n\r?\n/.test(buffer)) {
            first = Math.round(performance.now() - start);
            timing("正在接收");
          }
          $("result").textContent = buffer;
          if (done) break;
        }
        if (!buffer.includes("data: [DONE]")) throw new Error("事件流未收到结束标记，已保留收到的片段。");
      } else if (["avatar","tts"].includes(mode)) {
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
      if (view !== v) return;
      const cancelled = controller.signal.aborted;
      $("result").textContent += cancelled ? "已停止接收，远端任务可能仍在执行。" : error.message;
      timing(cancelled ? "已取消" : "请求未完成");
    } finally {
      if (view === v) {
        v.run = null;
        update(v);
        if (sent) stats(v);
      }
    }
  }

  window.Playground = { render, select, reset };
})();
