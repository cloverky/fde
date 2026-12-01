"""Vector / Hybrid / Hybrid+Rerank 세 전략을 test_questions.json 질문으로 비교해 rerank_compare.html로 저장.

실행: .\\venv\\Scripts\\python.exe rerank_compare.py
 - 검색 시간: 질문마다 전략별로 REPEAT번 재서 평균. 각 전략은 처음부터 끝까지 따로 실행한 시간이다.
   (Hybrid+Rerank = 벡터 + BM25 + RRF + 리랭커 전체). 모델 로딩은 예열로 시간에서 뺀다.
 - 순위 변화: Hybrid 열은 Vector 순위(Top-20) 대비, Hybrid+Rerank 열은 Hybrid 순위(후보 20개) 대비.
"""
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from search import CANDIDATES, hybrid_search, retrieve, vector_search

ROOT = Path(__file__).resolve().parent
K, REPEAT = 5, 3
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def timed(fn, q):
    ms = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        out = fn(q, K)
        ms.append((time.perf_counter() - t0) * 1000)
    return out, st.mean(ms)


def main():
    questions = json.load(open(ROOT / "test_questions.json", encoding="utf-8"))
    for fn in (vector_search, hybrid_search, retrieve):  # 예열(모델 로딩 제외)
        fn(questions[0]["question"], K)

    strategies = {"Vector": vector_search, "Hybrid": hybrid_search, "Hybrid+Rerank": retrieve}
    data, times = [], {n: [] for n in strategies}
    for q in questions:
        text = q["question"]
        vec_rank = {r["chunk_id"]: i for i, r in enumerate(vector_search(text, CANDIDATES), 1)}
        hyb_rank = {r["chunk_id"]: i for i, r in enumerate(hybrid_search(text, CANDIDATES), 1)}
        cols = {}
        for name, fn in strategies.items():
            rs, ms = timed(fn, text)
            times[name].append(ms)
            ref = {"Vector": None, "Hybrid": vec_rank, "Hybrid+Rerank": hyb_rank}[name]
            for i, r in enumerate(rs, 1):
                r["rank"] = i
                r["prev"] = ref.get(r["chunk_id"]) if ref is not None else None  # None=이전 단계 20위 밖
                r["has_prev"] = ref is not None
            cols[name] = rs
        data.append({**q, "cols": cols, "top1": cols["Hybrid+Rerank"][0]["score"]})
        print(q["id"], "rerank top1", data[-1]["top1"], [r["chunk_id"][-8:] for r in cols["Hybrid+Rerank"]])

    summary = {n: {"avg_ms": round(st.mean(v), 1), "max_ms": round(max(v), 1)} for n, v in times.items()}
    print(json.dumps(summary, ensure_ascii=False))
    payload = json.dumps({"questions": data, "summary": summary, "repeat": REPEAT, "k": K},
                         ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "rerank_compare.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print("저장: rerank_compare.html")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>리랭킹 비교</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2430;--mut:#667085;--card:#fff;--line:#d9dee7;--acc:#2a6df4;--in:#2a6df4;--out:#d9480f;--up:#12805c;--down:#c0392b}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--mut:#98a2b3;--card:#1c2027;--line:#2e3540;--acc:#6ea0ff;--in:#6ea0ff;--out:#ff9a62;--up:#4cc79a;--down:#ff7a6b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif;padding:16px max(16px,env(safe-area-inset-right)) 32px max(16px,env(safe-area-inset-left))}
h1{font-size:18px;margin:0 0 4px}h2.s{font-size:15px;margin:18px 0 8px}
.sub{color:var(--mut);font-size:13px;margin:0 0 12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:14px}
table{border-collapse:collapse}th,td{padding:5px 14px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-size:12px;font-weight:600}
.bars{display:flex;align-items:center;gap:8px}.bar{height:12px;border-radius:3px;background:var(--acc)}
svg{max-width:100%;height:auto;display:block}svg text{fill:var(--fg);font:11px "Noto Sans KR",system-ui,sans-serif}svg .m{fill:var(--mut)}
.q{background:var(--card);border:1px solid var(--line);border-radius:8px;margin-bottom:14px}
.q>h3{font-size:14.5px;margin:0;padding:10px 12px;border-bottom:1px solid var(--line)}
.pill{font-size:11px;padding:1px 8px;border-radius:99px;border:1px solid var(--line);margin-left:6px;font-weight:400}.pill.out{color:var(--out);border-color:var(--out)}
.wrap{overflow-x:auto}.cols{display:grid;grid-template-columns:repeat(3,minmax(260px,1fr));gap:10px;padding:10px}
.col h4{font-size:13px;margin:0 0 6px}
.item{border:1px solid var(--line);border-radius:6px;padding:6px 8px;margin-bottom:6px;font-size:12.5px}
.top{display:flex;flex-wrap:wrap;gap:3px 8px;align-items:center;color:var(--mut);font-size:11.5px;margin-bottom:2px}.top b{color:var(--fg)}
.up{color:var(--up);font-weight:700}.down{color:var(--down);font-weight:700}.same,.new{color:var(--mut)}
.cl{font-weight:600;font-size:12px}
details summary{cursor:pointer;list-style:none}details summary::-webkit-details-marker{display:none}
.txt{white-space:pre-wrap;word-break:break-word;margin-top:3px}
.leg{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mut);margin-top:6px}.sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:4px;vertical-align:-1px}
</style></head><body>
<h1>리랭킹 비교 (Vector / Hybrid / Hybrid+Rerank)</h1>
<p class="sub" id="sub"></p>
<h2 class="s">질문당 평균 검색 시간</h2><div class="card" id="time"></div>
<h2 class="s">리랭커 1위 점수 분포</h2><div class="card" id="chart"></div>
<h2 class="s">질문별 Top-5</h2><div id="root"></div>
<script id="d" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('d').textContent);
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
$('sub').textContent = `질문 ${D.questions.length}개 · Top-${D.k} · 시간은 질문마다 ${D.repeat}회 측정한 평균 (모델 로딩 제외, CPU) · 리랭커 cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, 후보 20개`;

// 평균 검색 시간
const names = Object.keys(D.summary), mx = Math.max(...names.map(n => D.summary[n].avg_ms));
$('time').innerHTML = '<table><tr><th>전략</th><th>평균(ms)</th><th>최대(ms)</th><th></th></tr>' + names.map(n =>
  `<tr><td>${n}</td><td>${D.summary[n].avg_ms.toLocaleString()}</td><td>${D.summary[n].max_ms.toLocaleString()}</td><td style="text-align:left;min-width:200px"><div class="bar" style="width:${Math.max(2, D.summary[n].avg_ms / mx * 100)}%"></div></td></tr>`).join('') + '</table>';

// 리랭커 1위 점수 (막대, 0 기준선)
(function () {
  const qs = D.questions, W = 640, H = 270, L = 44, R = 12, T = 18, B = 62;
  const vals = qs.map(q => q.top1), lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  const pad = (hi - lo) * 0.1 || 1, y0 = lo - (lo < 0 ? pad : 0), y1 = hi + (hi > 0 ? pad : 0);
  const sy = v => T + (y1 - v) / (y1 - y0) * (H - T - B), bw = (W - L - R) / qs.length;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="질문별 리랭커 1위 점수">`;
  const raw = (y1 - y0) / 4, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
  const step = mag * (f > 5 ? 10 : f > 2 ? 5 : f > 1 ? 2 : 1);
  for (let v = Math.ceil(y0 / step) * step, n = 0; v <= y1 && n < 20; v += step, n++) s += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="var(--line)"/><text class="m" x="${L - 6}" y="${sy(v) + 4}" text-anchor="end">${+v.toFixed(2)}</text>`;
  s += `<line x1="${L}" x2="${W - R}" y1="${sy(0)}" y2="${sy(0)}" stroke="var(--mut)"/>`;
  qs.forEach((q, i) => {
    const x = L + i * bw + bw * 0.18, w = bw * 0.64, y = Math.min(sy(q.top1), sy(0)), h = Math.abs(sy(q.top1) - sy(0));
    s += `<rect x="${x}" y="${y}" width="${w}" height="${Math.max(h, 1)}" rx="3" fill="${q.in_policy ? 'var(--in)' : 'var(--out)'}"><title>${q.id} ${esc(q.question)} : ${q.top1}</title></rect>`;
    s += `<text x="${x + w / 2}" y="${q.top1 >= 0 ? y - 4 : y + h + 12}" text-anchor="middle">${q.top1}</text>`;
    s += `<text x="${x + w / 2}" y="${H - B + 16}" text-anchor="middle">${q.id}</text><text class="m" x="${x + w / 2}" y="${H - B + 30}" text-anchor="middle">${q.in_policy ? '안' : '밖'}</text>`;
  });
  s += `<text class="m" x="${L}" y="12">리랭커 점수(로짓)</text></svg>`;
  $('chart').innerHTML = s + '<div class="leg"><span><span class="sw" style="background:var(--in)"></span>약관 안 질문(안)</span><span><span class="sw" style="background:var(--out)"></span>약관 밖 질문(밖)</span><span>막대 위 숫자 = 1위 청크의 리랭커 점수</span></div>';
})();

// 질문별 Top-5
function change(r) {
  if (!r.has_prev) return '';
  if (r.prev == null) return '<span class="new">신규(이전 20위 밖)</span>';
  const d = r.prev - r.rank;
  return d > 0 ? `<span class="up">↑${d}</span><span class="new">(${r.prev}위→)</span>` : d < 0 ? `<span class="down">↓${-d}</span><span class="new">(${r.prev}위→)</span>` : '<span class="same">–</span>';
}
$('root').innerHTML = D.questions.map(q => {
  const cols = Object.entries(q.cols).map(([n, rs]) => `<div class="col"><h4>${n}</h4>` + rs.map(r =>
    `<div class="item"><div class="top"><b>#${r.rank}</b>${change(r)}<span>점수 ${r.score}</span><span>${r.page}쪽</span><span>${r.chunk_id}</span></div><div class="cl">${r.clause ? esc(r.clause) : '(조항 없음)'}</div>` +
    `<details><summary class="txt">${esc(r.text.slice(0, 90))}${r.text.length > 90 ? '… (펼치기)' : ''}</summary><div class="txt">${esc(r.text)}</div></details></div>`).join('') + '</div>').join('');
  return `<section class="q"><h3>${q.id} · ${esc(q.question)}<span class="pill ${q.in_policy ? '' : 'out'}">${q.in_policy ? '약관 안' : '약관 밖'}</span></h3><div class="wrap"><div class="cols">${cols}</div></div></section>`;
}).join('');
</script></body></html>
"""

if __name__ == "__main__":
    main()
