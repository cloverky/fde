"""eval_results_before.json / eval_results_after.json / eval_set.json -> eval_report.html

실행: .\\venv\\Scripts\\python.exe eval_report.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
load = lambda n: json.load(open(ROOT / n, encoding="utf-8"))

# 평가 후 손으로 돌려 본 추가 실험 (같은 질문을 여러 번 반복). 점수 자체는 위 JSON 두 개에서 온다.
EXTRA = {
    "q04 반복 (수정 후 파이프라인 그대로 5회)": "답변 3 / 보류 2",
    "q04 모델에 청크 2개만 전달, 6회": "6 / 6 답변",
    "q04 모델에 청크 5개 전달, 6회": "5 / 6 답변",
    "q01 · q05 청크 2개 vs 5개, 각 6회": "전부 6 / 6 답변 (차이 없음)",
    "q08 수정 후 파이프라인 5회": "5 / 5 답변",
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data = {"set": load("eval_set.json"), "before": load("eval_results_before.json"),
            "after": load("eval_results_after.json"), "extra": EXTRA}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "eval_report.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print("저장: eval_report.html")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>검색·답변 평가 리포트</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2430;--mut:#667085;--card:#fff;--line:#d9dee7;--acc:#2a6df4;--ok:#12805c;--bad:#c0392b;--warn:#b54708;--s0:#c0392b;--s1:#d9a010;--s2:#12805c;--hit:#dcfce7}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--mut:#98a2b3;--card:#1c2027;--line:#2e3540;--acc:#6ea0ff;--ok:#4cc79a;--bad:#ff7a6b;--warn:#f5a45b;--s0:#ff7a6b;--s1:#f0c14b;--s2:#4cc79a;--hit:#14532d}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif;padding:16px max(16px,env(safe-area-inset-right)) 40px max(16px,env(safe-area-inset-left));max-width:1100px;margin-inline:auto}
h1{font-size:19px;margin:0 0 4px}h2{font-size:15.5px;margin:26px 0 8px}
.sub{color:var(--mut);font-size:13px;margin:0 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.tile .v{font-size:22px;font-weight:700;font-variant-numeric:tabular-nums}.tile .l{font-size:12px;color:var(--mut)}
.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}th{color:var(--mut);font-size:12px;font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.chip{display:inline-block;padding:0 7px;border-radius:4px;border:1px solid var(--line);margin:1px 2px 1px 0;font-size:12px}.chip.hit{background:var(--hit);border-color:var(--ok);font-weight:700}
.gold{color:var(--ok);font-weight:700}
.sc{display:inline-block;min-width:22px;text-align:center;border-radius:4px;color:#fff;font-weight:700;padding:0 6px}.sc0{background:var(--s0)}.sc1{background:var(--s1);color:#222}.sc2{background:var(--s2);color:#10261c}
.tag{font-size:11.5px;border-radius:99px;border:1px solid var(--line);padding:0 8px;margin-left:4px}.tag.bad{color:var(--bad);border-color:var(--bad)}.tag.ok{color:var(--ok);border-color:var(--ok)}.tag.w{color:var(--warn);border-color:var(--warn)}
.bar{display:flex;height:16px;border-radius:4px;overflow:hidden;background:var(--line);min-width:160px}.bar i{display:block}
.ans{white-space:pre-wrap;font-size:12.5px}
details summary{cursor:pointer;color:var(--acc);font-size:12.5px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}.two>div{min-width:0}
@media(max-width:800px){.two{grid-template-columns:1fr}}
.note{color:var(--mut);font-size:12.5px}ul{margin:6px 0;padding-left:20px}li{margin:3px 0}
</style></head><body>
<h1>검색·답변 평가 리포트</h1>
<p class="sub" id="sub"></p>

<h2>1. 한눈에 보기</h2>
<div class="tiles" id="tiles"></div>

<h2>2. 검색 품질 (정답 쪽 기준)</h2>
<div class="card wrap"><table id="rt"></table>
<p class="note">Recall@5 = 정답 쪽이 Top-5 청크 쪽 번호에 하나라도 있는 질문 비율, MRR = 정답 쪽이 처음 나온 순위의 역수 평균. 정답 쪽이 있는 질문 8개 기준. 검색은 수정 전후가 같다(바꾼 건 답변기의 보류 기준).</p></div>
<div class="card wrap"><table id="rq"></table></div>

<h2>3. 답변 품질 — 수정 전 vs 후</h2>
<div class="card wrap"><table id="at"></table>
<p class="note">근거 충실도는 보류하지 않은 답변만 채점한다(0 근거와 어긋남 · 1 일부만 근거 있음 · 2 모두 근거로 뒷받침). 채점 입력은 모델에 실제 전달된 청크.</p></div>
<div class="card wrap"><table id="aq"></table></div>

<h2>4. 평가에서 찾은 문제와 조치</h2>
<div class="card" id="findings"></div>

<h2>5. 주의</h2>
<div class="card"><ul>
<li><b>표본이 작다</b>: 질문 10개(약관 안 8, 밖 2). 한 건이 지표를 12~13%p 움직인다. 검색 Recall@5가 100%로 포화돼 Vector·Hybrid·Rerank 차이는 MRR 소수점 정도만 보인다.</li>
<li><b>수정 전후를 같은 10문제로 보고 고쳤다</b>: 수정이 이 10문제에 맞춰졌을 수 있다. 새 질문으로 다시 재야 한다.</li>
<li><b>모델 출력이 매번 다르다</b>: 질문당 1회 실행이다. q04는 반복하면 답변·보류가 갈린다(아래 표).</li>
<li><b>채점관이 답변 모델과 같은 계열(Haiku 5.5)</b>: 자기 답을 후하게 볼 수 있다. 6개가 2점인 것은 그만큼 믿기 어렵다.</li>
<li>정답 쪽은 같은 문구가 특약 쪽에도 반복되는 경우가 있어(예: q05는 11개 쪽) 검색 대상인 36~45쪽 안의 쪽만 정답으로 했다. 전체 발견 쪽은 eval_set.json의 pdf_pages_found.</li>
</ul>
<table id="ex" style="margin-top:8px"></table></div>
<script id="d" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('d').textContent), $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const B = D.before, A = D.after, S = A.summary, SB = B.summary, pct = x => (x * 100).toFixed(0) + '%', f2 = x => x == null ? '-' : x.toFixed(2);
$('sub').textContent = `질문 ${S.n}개(약관 안 ${S.n_in} · 밖 ${S.n_out}) · 답변·채점 모델 ${A.model} · 검색 retrieve(query, 5) · 보류 기준 threshold ${A.threshold}`;

$('tiles').innerHTML = [
  [pct(S.retrieve.recall_at_5), 'Recall@5'], [f2(S.retrieve.mrr), 'MRR'],
  [`${f2(SB.faithfulness.mean)} → ${f2(S.faithfulness.mean)}`, `근거 충실도 평균 (0~2) 전 → 후`],
  [`${SB.out_withheld_ok}/${SB.n_out} → ${S.out_withheld_ok}/${S.n_out}`, '약관 밖 질문 보류 성공'],
  [`${SB.over_withheld} → ${S.over_withheld}`, '과잉 보류 (약관 안인데 보류)'],
].map(([v, l]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join('');

// 검색 표
$('rt').innerHTML = '<tr><th>방식</th><th class="n">Recall@5</th><th class="n">MRR</th></tr>' +
  [['Vector', 'vector'], ['Hybrid (Vector+BM25, RRF)', 'hybrid'], ['Hybrid + Rerank (retrieve)', 'retrieve']].map(([n, k]) =>
  `<tr><td>${n}</td><td class="n">${pct(S[k].recall_at_5)}</td><td class="n">${f2(S[k].mrr)}</td></tr>`).join('');
const pg = (pages, gold) => pages.map(p => `<span class="chip ${gold.includes(p) ? 'hit' : ''}">${p}</span>`).join('');
$('rq').innerHTML = '<tr><th>질문</th><th>정답 쪽</th><th>retrieve Top-5 쪽</th><th class="n">첫 정답 순위</th><th>Vector 순위</th><th>Hybrid 순위</th></tr>' +
  A.rows.filter(r => r.in_policy).map(r => { const x = r.retrieval;
    return `<tr><td>${r.id} ${esc(r.question)}</td><td class="gold">${r.gold_pages.join(', ')}</td><td>${pg(x.retrieve.pages, r.gold_pages)}</td><td class="n">${x.retrieve.first_hit_rank ?? '없음'}</td><td class="n">${x.vector.first_hit_rank ?? '없음'}</td><td class="n">${x.hybrid.first_hit_rank ?? '없음'}</td></tr>`; }).join('');

// 답변 요약 표
const bar = d => { const t = d[0] + d[1] + d[2] || 1; return `<div class="bar" title="0점 ${d[0]} · 1점 ${d[1]} · 2점 ${d[2]}">` + [0, 1, 2].map(i => d[i] ? `<i style="width:${d[i] / t * 100}%;background:var(--s${i})"></i>` : '').join('') + '</div>'; };
const row = (l, b, a) => `<tr><td>${l}</td><td class="n">${b}</td><td class="n">${a}</td></tr>`;
const dist = s => [s.faithfulness.dist[0], s.faithfulness.dist[1], s.faithfulness.dist[2]];
$('at').innerHTML = '<tr><th>지표</th><th class="n">수정 전</th><th class="n">수정 후</th></tr>' +
  row('채점한 답변 수', SB.faithfulness.scored, S.faithfulness.scored) + row('근거 충실도 평균', f2(SB.faithfulness.mean), f2(S.faithfulness.mean)) +
  row('점수 분포 (0 / 1 / 2점 개수)', dist(SB).join(' / '), dist(S).join(' / ')) +
  `<tr><td>분포 막대</td><td>${bar(dist(SB))}</td><td>${bar(dist(S))}</td></tr>` +
  row('약관 밖 질문을 보류함 (정답)', `${SB.out_withheld_ok} / ${SB.n_out}`, `${S.out_withheld_ok} / ${S.n_out}`) +
  row('과잉 보류 (약관 안인데 보류)', `${SB.over_withheld} / ${SB.n_in}`, `${S.over_withheld} / ${S.n_in}`) +
  row('보류 판정 정확도 (전체)', `${SB.withhold_correct} / ${SB.n}`, `${S.withhold_correct} / ${S.n}`);

// 질문별
const cell = r => { const j = r.judge;
  const head = r.withheld ? `<span class="tag w">보류</span>` : `<span class="sc sc${j.score}">${j.score}</span>`;
  const verdict = r.withhold_correct ? '<span class="tag ok">보류 판정 맞음</span>' : `<span class="tag bad">${r.in_policy ? '과잉 보류' : '보류 실패'}</span>`;
  const body = r.withheld ? `<div class="ans">${esc(r.answer)}</div>` : `<div class="ans">${esc(r.answer)}</div><details><summary>채점 이유</summary><div class="note">${esc(j.reason)}</div>${j.unsupported.length ? '<div class="note">근거 없는 주장: ' + j.unsupported.map(esc).join(' / ') + '</div>' : ''}</details>`;
  return `<div>${head} ${verdict}</div>${body}`; };
$('aq').innerHTML = '<tr><th>질문</th><th>수정 전</th><th>수정 후</th></tr>' + A.rows.map((r, i) => {
  const b = B.rows[i];
  return `<tr><td style="min-width:150px"><b>${r.id}</b> ${esc(r.question)}<br><span class="tag ${r.in_policy ? '' : 'bad'}">${r.in_policy ? '약관 안' : '약관 밖'}</span></td><td>${cell(b)}</td><td>${cell(r)}</td></tr>`; }).join('');

// 문제와 조치
const ov = B.rows.filter(r => r.over_withheld).map(r => r.id).join(', ');
$('findings').innerHTML = `
<p><b>문제 1. 보류 기준이 청크마다 적용돼 필요한 청크가 빠졌다 → 과잉 보류 ${SB.over_withheld}건(${ov})</b></p>
<ul>
<li>q03(사랑니): 결론 "…제외합니다"가 다음 청크(p037-007, 점수 −4.39)에 있는데 threshold(−3) 미만이라 빠졌다. 모델은 문장이 끊긴 근거만 보고 보류했다.</li>
<li>q08(미용 목적): 정답 청크(p044-001, −3.36)가 빠지고 정답이 아닌 높은 점수 청크만 남았다.</li>
<li><b>조치(answer.py)</b>: threshold를 <b>1위 청크 점수</b>에만 적용한다. 1위가 −3 미만이면 모델을 부르지 않고 보류, 아니면 Top-5를 전부 전달한다. 시스템 프롬프트에 "문장이 끊기면 다음 번호 발췌에 이어질 수 있다"를 추가했다.</li>
<li><b>결과</b>: q03, q08이 답변으로 바뀌었다(과잉 보류 ${SB.over_withheld} → ${S.over_withheld}). 약관 밖 질문(q09 · q10) 보류는 그대로 성공.</li>
</ul>
<p><b>문제 2. 부작용: 청크를 많이 넘기면 q04가 불안정하다</b></p>
<ul><li>수정 후 q04가 이번 평가에서 보류로 바뀌었다. 반복 실험(아래 표)에서 청크 2개일 때 6/6, 5개일 때 5/6 답변이고 파이프라인 그대로 5회 중 2회 보류였다. 단일 실행 오차와 구분되지 않는 수준이지만, 불필요한 청크가 판단을 흔들 가능성이 있다. 아직 고치지 않았다.</li></ul>
<p><b>문제 3. 채점관이 잡은 답변 결함 (q08 1점)</b></p>
<ul><li>인용 번호 [2]가 해당 내용이 없는 발췌를 가리켰고, "이 제외 조항은 치아치료 보험금 지급 제외 사유에 속한다"는 발췌에 없는 설명이 붙었다. 코드의 quote 검사는 "[번호]가 달린 문장"만 보기 때문에 이런 결함은 못 잡는다. "특약 이름을 말한다"는 규칙 때문에 존재하지 않는 특약명을 언급하는 문장도 생긴다.</li></ul>
<p><b>남은 과제</b>: ① 이어지는 청크(앞뒤 chunk_id)를 함께 넘기는 방식으로 q03를 더 근본적으로 해결 ② 인용 번호와 quote가 가리키는 청크가 문장과 맞는지 검사 ③ 질문 수를 늘려 다시 측정.</p>`;
$('ex').innerHTML = '<tr><th>추가 반복 실험</th><th>결과</th></tr>' + Object.entries(D.extra).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join('');
</script></body></html>
"""

if __name__ == "__main__":
    main()
