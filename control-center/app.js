// Session-only API key held purely in JS memory — NEVER stored in bundles or localStorage.
let sessionKey = "";
let baseUrl = "http://127.0.0.1:8080";
let timer = null;

const fmtMiB = (b) => `${(Number(b || 0) / (1024 * 1024)).toFixed(1)} MiB`;

async function refresh() {
  const banner = document.getElementById("status-banner");
  const headers = sessionKey ? { Authorization: `Bearer ${sessionKey}` } : {};
  try {
    const [hResp, aResp] = await Promise.all([
      fetch(`${baseUrl}/health`),
      fetch(`${baseUrl}/v1/admin/status`, { headers }),
    ]);
    const health = await hResp.json();
    if (!aResp.ok) {
      banner.className = "banner err";
      banner.textContent = `Admin API returned HTTP ${aResp.status} (verify API key). Server health: ${health.status}`;
      return;
    }
    const d = await aResp.json();
    banner.className = "banner ok";
    banner.textContent = `Connected to ${baseUrl} · version ${d.version} · updated ${new Date().toLocaleTimeString()}`;

    document.getElementById("ov-health").textContent = health.status.toUpperCase();
    document.getElementById("ov-model").textContent = `${d.model_id} (${d.arch})`;
    document.getElementById("ov-active").textContent = `${d.scheduler.active} / ${d.scheduler.queued}`;
    document.getElementById("ov-completed").textContent = `${d.scheduler.completed} completed · ${d.scheduler.rejected} rejected`;
    document.getElementById("ov-reqs").textContent = `${d.usage.requests} / ${d.usage.errors}`;
    document.getElementById("ov-tokens").textContent = `${d.usage.prompt_tokens} in · ${d.usage.completion_tokens} out`;
    document.getElementById("ov-rss").textContent = `${fmtMiB(d.memory.rss_bytes)} / ${fmtMiB(d.memory.os_avail_bytes)}`;
    document.getElementById("ov-kv").textContent = `KV ${fmtMiB(d.memory.kv_alloc_bytes)} / ${fmtMiB(d.memory.kv_reserved_bytes)} · blocks ${d.scheduler.kv_used_blocks}/${d.scheduler.kv_total_blocks}`;
    document.getElementById("hw-info").textContent = `Arch: ${d.cpu.arch} · CPUs: ${d.cpu.n_cpus} · Backend: ${d.backend} · SIMD: ${d.cpu.simd}`;

    const kt = document.querySelector("#keys-table tbody");
    kt.replaceChildren(...(d.keys || []).map((k) => {
      const tr = document.createElement("tr");
      [k.label, k.requests, k.prompt_tokens, k.completion_tokens, k.rate_limited].forEach((v) => {
        const td = document.createElement("td"); td.textContent = String(v); tr.appendChild(td);
      });
      return tr;
    }));

    const rt = document.querySelector("#req-table tbody");
    rt.replaceChildren(...(d.recent_requests || []).map((r) => {
      const tr = document.createElement("tr");
      [r.id, r.path, r.status, r.dur_ms, r.prompt_tok, r.gen_tok].forEach((v) => {
        const td = document.createElement("td"); td.textContent = String(v); tr.appendChild(td);
      });
      return tr;
    }));
  } catch (err) {
    banner.className = "banner err";
    banner.textContent = `Connection error: ${err.message}`;
  }
}

document.getElementById("auth-form").addEventListener("submit", (e) => {
  e.preventDefault();
  baseUrl = document.getElementById("server-url").value.replace(/\/+$/, "");
  sessionKey = document.getElementById("api-key").value;
  refresh();
  if (timer) clearInterval(timer);
  timer = setInterval(refresh, 3000);
});
