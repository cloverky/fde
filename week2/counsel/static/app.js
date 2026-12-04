const $ = (s) => document.querySelector(s);
const STAGES = [["analyze", "재작성·분류"], ["search", "약관 검색"], ["judge", "근거 판정"], ["answer", "답변"]];
const STATE_NAMES = [["topic", "주제"], ["rider", "특약"], ["treatment", "치료"], ["event_date", "시점"]];
let token = sessionStorage.getItem("token");
let busy = false;
let current = null;   // 지금 화면의 상태(고객 목록 등)

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { "Content-Type": "application/json", ...(token ? { "X-Session-Token": token } : {}) } });
  if (r.status === 401) { logoutLocal(); throw new Error("로그인이 필요합니다."); }
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "요청에 실패했습니다.");
  return r;
}
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

/* 답변 마크다운(굵게, 목록, 줄바꿈)만 처리하는 작은 렌더러. 먼저 이스케이프한다. */
function md(text) {
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  for (const raw of lines) {
    const l = raw.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    if (/^\s*[-•]\s+/.test(l)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += "<li>" + l.replace(/^\s*[-•]\s+/, "") + "</li>";
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (l.trim()) html += "<p>" + l + "</p>";
    }
  }
  return html + (inList ? "</ul>" : "");
}

/* ---------- 화면 전환 ---------- */
function showLogin() { $("#app-view").hidden = true; $("#login-view").hidden = false; $("#cid").focus(); }
function showApp() { $("#login-view").hidden = true; $("#app-view").hidden = false; $("#input").focus(); }
function logoutLocal() { token = null; sessionStorage.removeItem("token"); $("#msgs").innerHTML = ""; showLogin(); }
function greet() {
  const c = current.customer;
  addInfo(c ? `${c.contractor} 고객(피보험자 ${c.insured.name}, ${c.insured.age}세) 상담을 시작합니다. 고객 문의를 그대로 입력하세요.`
            : "왼쪽에서 상담 고객을 선택하세요. 고객 없이도 약관 질문은 할 수 있습니다.");
}

$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#login-err").textContent = "";
  try {
    const data = await (await api("/api/login", { method: "POST", body: JSON.stringify({ counselor_id: $("#cid").value }) })).json();
    token = data.token; sessionStorage.setItem("token", token);
    $("#msgs").innerHTML = ""; applyState(data); showApp(); greet();
  } catch (err) { $("#login-err").textContent = err.message; }
});
$("#logout").addEventListener("click", async () => { try { await api("/api/logout", { method: "POST" }); } catch {} logoutLocal(); });
$("#reset").addEventListener("click", async () => {
  if (busy) return;
  applyState(await (await api("/api/reset", { method: "POST" })).json());
  $("#msgs").innerHTML = ""; clearEvidence(); greet();
});
$("#customer").addEventListener("change", async (e) => {
  if (busy) { e.target.value = current.customer?.customer_id || ""; return; }
  applyState(await (await api("/api/customer", { method: "POST", body: JSON.stringify({ customer_id: e.target.value }) })).json());
  $("#msgs").innerHTML = ""; clearEvidence(); greet();
});

/* ---------- 왼쪽 패널 ---------- */
function applyState(s) {
  current = s;
  $("#who").textContent = `${s.counselor.name} · ${s.counselor.team}`;
  const sel = s.customer?.customer_id || "";
  $("#customer").innerHTML = '<option value="" disabled' + (sel ? "" : " selected") + '>고객 선택</option>' +
    s.customers.map((c) => `<option value="${esc(c.id)}"${c.id === sel ? " selected" : ""}>${esc(c.id)} · ${esc(c.contractor)} (피보험자 ${esc(c.insured)}, ${c.age}세)</option>`).join("");
  const c = s.customer;
  $("#contract").innerHTML = !c ? "" : `
    <div>계약일 <b>${esc(c.contract_date)}</b> · ${esc(c.renewal)}</div>
    <div>납입 ${esc(c.payment_status)}</div>
    <div>인수 ${esc(c.underwriting)}</div>
    <div>${c.riders.map((r) => `<span class="rider" title="${esc(r.condition || "")}">${esc(r.name)}</span>`).join("")}</div>
    ${c.riders.some((r) => r.condition) ? `<div class="muted">${c.riders.filter((r) => r.condition).map((r) => esc(r.condition)).join(", ")}</div>` : ""}`;
  $("#state").innerHTML = STATE_NAMES.map(([k, l]) => {
    const v = s.state?.[k];
    return `<dt>${l}</dt><dd class="${v ? "" : "none"}">${v ? esc(v) : "—"}</dd>`;
  }).join("");
  $("#samples").innerHTML = (s.samples || []).map((q) => `<button type="button" class="sample">${esc(q)}</button>`).join("");
  renderCache(s.usage || {});
}
function renderCache(u) {
  const read = u.cache_read || 0, create = u.cache_creation || 0, plain = u.input || 0, total = read + create + plain;
  if (!total) { $("#cache").innerHTML = '<p class="muted sm" style="margin:0">첫 질문 뒤에 집계됩니다.</p>'; return; }
  const pct = (n) => (n / total) * 100;
  $("#cache").innerHTML = `<div class="rate">${Math.round(pct(read))}%<span class="muted sm"> 입력 중 캐시 읽기</span></div>
    <div class="bar"><i style="width:${pct(read)}%;background:var(--ok)"></i><i style="width:${pct(create)}%;background:var(--warn)"></i><i style="width:${pct(plain)}%;background:var(--info)"></i></div>
    <div class="legend">
      <div style="--c:var(--ok)"><span>캐시 읽기 (system+tools)</span><b>${read.toLocaleString()}</b></div>
      <div style="--c:var(--warn)"><span>캐시 쓰기</span><b>${create.toLocaleString()}</b></div>
      <div style="--c:var(--info)"><span>일반 입력 (대화·근거)</span><b>${plain.toLocaleString()}</b></div>
    </div>`;
}

/* ---------- 근거 패널 ---------- */
function clearEvidence() { $("#evidence").innerHTML = '<p class="muted sm">답변을 받으면 이번 턴에 찾은 약관 원문이 여기에 표시됩니다.</p>'; $("#ev-count").textContent = ""; }
function renderEvidence(evs, cites) {
  const order = [...evs].sort((a, b) => b.cited - a.cited);
  $("#ev-count").textContent = `${evs.length}건 · 인용 ${cites.length}`;
  $("#evidence").innerHTML = order.length ? order.map((e) => {
    let body = esc(e["원문"]);
    for (const c of cites.filter((c) => c.chunk_id === e.chunk_id)) {
      const q = esc(c.quote);
      if (body.includes(q)) body = body.replace(q, `<mark>${q}</mark>`);
    }
    return `<article class="ev${e.cited ? " cited" : ""}" id="ev-${esc(e.chunk_id.replace("*", "F"))}">
      <h3>${esc(e["조항"] || "(조항 없음)")}<span class="pg">p.${esc(e["쪽"])}</span></h3>
      <div class="src">${esc(e["소속"])}${e.cited ? " · <b>인용됨</b>" : ""}</div>
      <pre>${body}</pre></article>`;
  }).join("") : '<p class="muted sm">이번 턴에는 검색하지 않았습니다.</p>';
}
function focusEvidence(id) {
  const el = document.getElementById("ev-" + id.replace("*", "F"));
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
}

/* ---------- 대화 ---------- */
function scrollDown() { const m = $("#msgs"); m.scrollTop = m.scrollHeight; }
function addUser(text) {
  const el = document.createElement("div"); el.className = "msg user";
  el.innerHTML = '<div class="bubble"></div>'; el.firstChild.textContent = text;
  $("#msgs").appendChild(el); scrollDown();
}
function addInfo(text) {
  const el = document.createElement("div"); el.className = "msg";
  el.innerHTML = `<div class="bubble">${esc(text)}</div>`; $("#msgs").appendChild(el); scrollDown();
}
function addBot() {
  const el = document.createElement("div"); el.className = "msg bot";
  el.innerHTML = `<div class="stages">${STAGES.map(([k, n]) => `<span class="stage" data-k="${k}">${n}</span>`).join("")}</div>
    <div class="rewrite" hidden></div><div class="tools"></div>
    <div class="bubble wait"></div><div class="cites"></div><div class="judge-box"></div>`;
  $("#msgs").appendChild(el); scrollDown();
  return el;
}

async function send(text) {
  if (busy || !text.trim()) return;
  busy = true; $("#send").disabled = true;
  addUser(text); $("#input").value = "";
  const el = addBot(), bubble = el.querySelector(".bubble");
  let answer = "";
  try {
    const r = await api("/api/chat", { method: "POST", body: JSON.stringify({ message: text }) });
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!line.startsWith("data: ")) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === "stage") {
          const s = el.querySelector(`.stage[data-k="${ev.name}"]`);
          if (s) {
            s.className = "stage " + (ev.status === "start" ? "run" : "done");
            if (ev.status === "done") s.textContent = `${STAGES.find(([k]) => k === ev.name)[1]} ${(ev.ms / 1000).toFixed(1)}s` +
              (ev.name === "judge" ? ` · ${ev.result.score}점` : "");
          }
          if (ev.name === "analyze" && ev.status === "done") {
            const rw = el.querySelector(".rewrite"); rw.hidden = false;
            rw.textContent = `재작성: ${ev.result.standalone_question} · 의도: ${ev.result.intent}`;
          }
        } else if (ev.type === "tool_call") {
          const t = document.createElement("div"); t.className = "tool";
          t.textContent = `→ ${ev.name}(${Object.values(ev.input).filter((v) => v !== null && v !== undefined).join(", ")})`;
          el.querySelector(".tools").appendChild(t);
        } else if (ev.type === "tool_result") {
          const ts = el.querySelectorAll(".tool"); if (ts.length) ts[ts.length - 1].textContent += `  ← ${ev.summary}`;
        } else if (ev.type === "delta") {
          answer += ev.text; bubble.innerHTML = md(answer);
        } else if (ev.type === "replace") {
          answer = ev.text; bubble.innerHTML = md(answer);
        } else if (ev.type === "final") {
          bubble.classList.remove("wait"); bubble.innerHTML = md(ev.answer);
          el.querySelector(".stages").insertAdjacentHTML("afterbegin", `<span class="badge ${esc(ev.status)}">${esc(ev.status)}</span>`);
          el.querySelector(".cites").innerHTML = ev.citations.map((c) =>
            `<button type="button" class="cite" data-id="${esc(c.chunk_id)}" title="${esc(c.quote)}">${esc(c.label.split("(")[0])} ${esc(c.clause.split(" ")[0])} · p.${esc(c.page)}</button>`).join("");
          if (ev.judge) el.querySelector(".judge-box").innerHTML = `<details class="judge"><summary>근거 판정 ${ev.judge.score}점: ${esc(ev.judge.reason)}</summary>
            <ul>${ev.judge.checks.map((c) => `<li>[${esc(c.status)}] ${esc(c.condition)}</li>`).join("")}</ul></details>`;
          renderEvidence(ev.evidence, ev.citations);
          applyState(ev.session);
        } else if (ev.type === "error") {
          bubble.classList.remove("wait"); bubble.textContent = ev.message;
        }
        scrollDown();
      }
    }
  } catch (err) {
    bubble.classList.remove("wait"); bubble.textContent = err.message;
  } finally {
    busy = false; $("#send").disabled = false; $("#input").focus();
  }
}

$("#msgs").addEventListener("click", (e) => { const b = e.target.closest(".cite"); if (b) focusEvidence(b.dataset.id); });
$("#samples").addEventListener("click", (e) => { const b = e.target.closest(".sample"); if (b) send(b.textContent); });
$("#composer").addEventListener("submit", (e) => { e.preventDefault(); send($("#input").value); });
$("#input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($("#input").value); }
});

(async () => {
  if (!token) return showLogin();
  try { applyState(await (await api("/api/me")).json()); showApp(); greet(); } catch { showLogin(); }
})();
