const $ = (s) => document.querySelector(s);
const STAGES = [
  { key: "classify", name: "분류", c: "--s1" },
  { key: "extract", name: "추출", c: "--s2" },
  { key: "score", name: "점수", c: "--s3" },
  { key: "answer", name: "응답", c: "--s4" },
];
let token = sessionStorage.getItem("token");
let busy = false;

async function api(path, opts = {}) {
  const r = await fetch(path, {
    ...opts,
    headers: { "Content-Type": "application/json", ...(token ? { "X-Session-Token": token } : {}), ...(opts.headers || {}) },
  });
  if (r.status === 401) { logoutLocal(); throw new Error("로그인이 필요합니다."); }
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "요청에 실패했습니다.");
  return r;
}

/* ---------- 화면 전환 ---------- */
function showLogin() { $("#chat-view").hidden = true; $("#login-view").hidden = false; $("#uid").focus(); }
function showChat() { $("#login-view").hidden = true; $("#chat-view").hidden = false; $("#input").focus(); }
function logoutLocal() { token = null; sessionStorage.removeItem("token"); $("#msgs").innerHTML = ""; showLogin(); }

$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#login-err").textContent = "";
  try {
    const r = await api("/api/login", { method: "POST", body: JSON.stringify({ user_id: $("#uid").value }) });
    const data = await r.json();
    token = data.token; sessionStorage.setItem("token", token);
    $("#msgs").innerHTML = "";
    applyState(data); showChat();
    addBot("안녕하세요, " + data.user.name + "님. 어떤 IT 문의가 있으신가요?").bubble.classList.remove("wait");
  } catch (err) { $("#login-err").textContent = err.message; }
});
$("#logout").addEventListener("click", async () => { try { await api("/api/logout", { method: "POST" }); } catch {} logoutLocal(); });
$("#reset").addEventListener("click", async () => {
  if (busy) return;
  const r = await api("/api/reset", { method: "POST" });
  $("#msgs").innerHTML = ""; applyState(await r.json());
  addBot("새 대화를 시작합니다. 어떤 문의가 있으신가요?");
});

/* ---------- 상태 패널 ---------- */
function applyState(s) {
  $("#who").textContent = `${s.user.name} · ${s.user.team} (ID ${s.user.id})`;
  const names = [["asset_id", "자산번호"], ["os", "OS"], ["symptom", "증상"], ["category", "분류"], ["score", "점수"]];
  $("#slots").innerHTML = names.map(([k, l]) => {
    const v = s.slots[k];
    const has = v !== undefined && v !== null && v !== "";
    return `<dt>${l}</dt><dd class="${has ? "" : "none"}">${has ? esc(k === "score" ? v + " / 2" : v) : "—"}</dd>`;
  }).join("");
  $("#assets").innerHTML = s.assets.map((a) =>
    `<li><span><span class="id">${esc(a.asset_id)}</span><span class="pill ${a.status === "정상" ? "ok" : "warn"}">${esc(a.status)}</span></span><span class="muted">${esc(a.type)} · ${esc(a.model)} · 알려진 장애 ${a.issues}건</span></li>`).join("");
  $("#samples").innerHTML = s.samples.map((q, i) => `<button type="button" class="sample" data-i="${i}">${esc(q)}</button>`).join("");
  $("#samples").dataset.q = JSON.stringify(s.samples);
  renderCache(s.usage || {});
}
function renderCache(u) {
  const read = u.cache_read || 0, create = u.cache_creation || 0, plain = u.input || 0;
  const total = read + create + plain;
  if (!total) { $("#cache").innerHTML = '<p class="muted sm" style="margin:0">첫 요청 뒤에 집계된다.</p>'; return; }
  const pct = (n) => (n / total) * 100;
  $("#cache").innerHTML = `<div class="rate">${Math.round(pct(read))}%<span class="muted sm"> 캐시에서 읽음</span></div>
    <div class="bar"><i style="width:${pct(read)}%;background:var(--s2)"></i><i style="width:${pct(create)}%;background:var(--s3)"></i><i style="width:${pct(plain)}%;background:var(--s1)"></i></div>
    <div class="legend">
      <div style="--c:var(--s2)"><span>캐시 읽기 (정적 프리픽스)</span><b>${read.toLocaleString()}</b></div>
      <div style="--c:var(--s3)"><span>캐시 쓰기</span><b>${create.toLocaleString()}</b></div>
      <div style="--c:var(--s1)"><span>일반 입력 (동적 서픽스)</span><b>${plain.toLocaleString()}</b></div>
    </div>`;
}
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

/* ---------- 대화 ---------- */
function scrollDown() { const m = $("#msgs"); m.scrollTop = m.scrollHeight; }
function addUser(text) {
  const el = document.createElement("div"); el.className = "msg user";
  el.innerHTML = '<div class="bubble"></div>'; el.firstChild.textContent = text;
  $("#msgs").append(el); scrollDown();
}
function addBot(text) {
  const el = document.createElement("div"); el.className = "msg bot";
  el.innerHTML = `<div class="bubble wait"></div><div class="meta"><div class="stages"></div><div class="rid"></div><div class="detail" hidden></div></div>`;
  const bubble = el.querySelector(".bubble"); bubble.textContent = text || "처리 중…";
  if (text) bubble.classList.remove("wait");
  $("#msgs").append(el); scrollDown();
  return { el, bubble, stages: el.querySelector(".stages"), rid: el.querySelector(".rid"), detail: el.querySelector(".detail") };
}
function renderStages(ui, st) {
  const parts = STAGES.map((s) => {
    const x = st[s.key];
    const cls = x ? x.status : "";
    return `<span class="chip ${cls}" style="--c:var(${s.c})">${s.name}${x && x.ms ? " " + (x.ms / 1000).toFixed(1) + "초" : ""}</span>`;
  });
  let html = parts.join('<span class="arrow">›</span>');
  if (st.tool) html += `<span class="chip tool">${esc(st.tool)}</span>`;
  ui.stages.innerHTML = html;
}

async function send(text) {
  if (busy || !text.trim()) return;
  busy = true; $("#send").disabled = true;
  addUser(text); $("#input").value = "";
  const ui = addBot(); const st = {};
  let started = false;
  try {
    const r = await api("/api/chat", { method: "POST", body: JSON.stringify({ message: text }) });
    const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!line.startsWith("data: ")) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === "request") { ui.rid.innerHTML = `<code>${ev.request_id}</code>`; ui.requestId = ev.request_id; }
        else if (ev.type === "stage") {
          st[ev.name] = { status: ev.status === "start" ? "run" : "done", ms: ev.ms };
          renderStages(ui, st);
        }
        else if (ev.type === "delta") { if (!started) { ui.bubble.textContent = ""; ui.bubble.classList.remove("wait"); started = true; } ui.bubble.textContent += ev.text; scrollDown(); }
        else if (ev.type === "reset") { ui.bubble.textContent = "조회 중…"; ui.bubble.classList.add("wait"); started = false; }
        else if (ev.type === "tool_call") { st.tool = `${ev.name}("${ev.input.asset_id ?? ""}")`; renderStages(ui, st); }
        else if (ev.type === "tool_result") { st.tool += " → " + ev.summary; renderStages(ui, st); }
        else if (ev.type === "final") {
          ui.bubble.textContent = ev.text; ui.bubble.classList.remove("wait");
          ui.rid.innerHTML = `<code>${ui.requestId}</code><button class="linkbtn" type="button">처리 기록 보기</button>`;
          ui.rid.querySelector("button").addEventListener("click", () => toggleDetail(ui));
          applyState(ev.state);
        }
        else if (ev.type === "error") { ui.bubble.textContent = ev.message; ui.bubble.classList.remove("wait"); }
      }
    }
  } catch (err) { ui.bubble.textContent = err.message; ui.bubble.classList.remove("wait"); }
  finally { busy = false; $("#send").disabled = false; $("#input").focus(); scrollDown(); }
}

async function toggleDetail(ui) {
  if (!ui.detail.hidden) { ui.detail.hidden = true; return; }
  if (!ui.detail.innerHTML) {
    const t = await (await api("/api/requests/" + ui.requestId)).json();
    const name = { classify: "분류", extract: "추출", score: "점수", answer: "응답" };
    const rows = t.stages.map((s) => `<tr><td>${name[s.name]}</td><td>${s.ms}ms</td><td>${s.usage.input}</td><td>${s.usage.output}</td><td>${s.usage.cache_read}</td><td>${s.usage.cache_creation}</td></tr>`).join("");
    const u = t.usage_total;
    ui.detail.innerHTML = `<table><thead><tr><th>단계</th><th>시간</th><th>입력</th><th>출력</th><th>캐시 읽기</th><th>캐시 쓰기</th></tr></thead><tbody>${rows}
      <tr><td><b>합계</b></td><td>${t.stages.reduce((a, s) => a + s.ms, 0)}ms</td><td>${u.input}</td><td>${u.output}</td><td>${u.cache_read}</td><td>${u.cache_creation}</td></tr></tbody></table>
      ${t.tool_calls.map((c) => `<div class="tc">${esc(c.name)}(${esc(JSON.stringify(c.input))}) → ${esc(c.result)}</div>`).join("")}
      <div class="tc">서버 로그: itdesk/logs/requests.jsonl (${t.request_id})</div>`;
  }
  ui.detail.hidden = false;
}

$("#composer").addEventListener("submit", (e) => { e.preventDefault(); send($("#input").value); });
$("#input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($("#input").value); } });
$("#samples").addEventListener("click", (e) => {
  const b = e.target.closest(".sample"); if (!b) return;
  $("#input").value = JSON.parse($("#samples").dataset.q)[+b.dataset.i]; $("#input").focus();
});

/* 새로고침 후에도 세션이 살아 있으면 이어서 쓴다 */
(async () => {
  if (!token) return showLogin();
  try {
    const s = await (await api("/api/me")).json();
    applyState(s); showChat();
    addBot("다시 오신 것을 환영합니다. 이전 대화 내용은 서버에 보관되어 있고, 새로 문의를 이어가실 수 있습니다.");
  } catch { showLogin(); }
})();
