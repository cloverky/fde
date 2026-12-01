"""test_questions.json 질문에 모두 답하고 answer_review.html로 저장한다.

실행: .\\venv\\Scripts\\python.exe answer_review.py   (질문 수만큼 API 호출)
표시: 질문 · 답변 · 인용한 쪽/조항 · 근거 문장(quote) · quote 검사 결과 (+ 검색 청크, 근거 문장은 본문에서 형광펜)
"""
import json
import re
import sys
from pathlib import Path

from answer import THRESHOLD, answer_question

ROOT = Path(__file__).resolve().parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def locate(text, quote):
    """공백 차이를 무시하고 quote가 text에서 차지하는 (시작, 끝) 위치. 없으면 None."""
    idx = [i for i, ch in enumerate(text) if not ch.isspace()]
    flat = "".join(text[i] for i in idx)
    q = re.sub(r"\s+", "", quote)
    pos = flat.find(q) if q else -1
    return None if pos < 0 else (idx[pos], idx[pos + len(q) - 1] + 1)


def main():
    questions = json.load(open(ROOT / "test_questions.json", encoding="utf-8"))
    rows = []
    for q in questions:
        r = answer_question(q["question"])
        kept = [c for c in r["retrieved"] if c["kept"]]
        for c in r["retrieved"]:
            c["marks"] = []
        for cit in r["citations"]:
            ch = kept[cit["n"] - 1]
            span = locate(ch["text"], cit["quote"])
            cit["check"] = "교정" if cit.get("corrected") else "통과"  # quote는 본문에 있음(통과한 것만 남음)
            if span:
                ch["marks"].append(list(span))
            ch["n"] = cit["n"]
        for c in kept:
            c.setdefault("n", kept.index(c) + 1)
        rows.append({**q, "answer": r["answer"], "citations": r["citations"], "withheld": r["withheld"],
                     "reason": r["reason"], "problems": r["problems"], "retrieved": r["retrieved"],
                     })
        print(q["id"], "보류" if r["withheld"] else f"답변, citation {len(r['citations'])}개", r["problems"])

    payload = json.dumps({"rows": rows, "threshold": THRESHOLD}, ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "answer_review.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print("저장: answer_review.html")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>답변 검토</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2430;--mut:#667085;--card:#fff;--line:#d9dee7;--acc:#2a6df4;--ok:#12805c;--bad:#c0392b;--warn:#b54708;--hl:#fff1a8}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--mut:#98a2b3;--card:#1c2027;--line:#2e3540;--acc:#6ea0ff;--ok:#4cc79a;--bad:#ff7a6b;--warn:#f5a45b;--hl:#5c4d12}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif;padding:16px max(16px,env(safe-area-inset-right)) 32px max(16px,env(safe-area-inset-left));max-width:1000px;margin-inline:auto}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mut);font-size:13px;margin:0 0 14px}
.sum{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}.sum span{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:3px 10px;font-size:13px}
.q{background:var(--card);border:1px solid var(--line);border-radius:8px;margin-bottom:14px}
.q>h2{font-size:15px;margin:0;padding:10px 12px;border-bottom:1px solid var(--line)}
.pill{font-size:11px;padding:1px 8px;border-radius:99px;border:1px solid var(--line);margin-left:6px;font-weight:400}
.pill.w{color:var(--warn);border-color:var(--warn)}.pill.out{color:var(--bad);border-color:var(--bad)}
.sec{padding:10px 12px;border-bottom:1px solid var(--line)}.sec:last-child{border:0}
.lab{font-size:12px;color:var(--mut);font-weight:600;margin-bottom:4px}
.ans{white-space:pre-wrap}.ref{background:var(--hl);border-radius:3px;padding:0 3px;font-weight:600}
.withheld{color:var(--warn);font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}th{color:var(--mut);font-size:12px}
.wrap{overflow-x:auto}
.ok{color:var(--ok);font-weight:700}.fix{color:var(--warn);font-weight:700}.bad{color:var(--bad)}
.prob{color:var(--bad);font-size:12.5px;margin-top:4px}
.ck{border:1px solid var(--line);border-radius:6px;padding:6px 8px;margin-bottom:6px;font-size:12.5px}.ck.drop{opacity:.5}
.top{display:flex;flex-wrap:wrap;gap:4px 10px;color:var(--mut);font-size:11.5px}.top b{color:var(--fg)}
mark{background:var(--hl);color:inherit;border-radius:2px}
pre{margin:4px 0 0;white-space:pre-wrap;word-break:break-word;font:12px/1.6 ui-monospace,Consolas,monospace}
details summary{cursor:pointer;color:var(--acc);font-size:13px}
</style></head><body>
<h1>답변 검토</h1>
<p class="sub" id="sub"></p><div class="sum" id="sum"></div><div id="root"></div>
<script id="d" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('d').textContent), $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const R = D.rows, ans = R.filter(r => !r.withheld).length, cits = R.reduce((a, r) => a + r.citations.length, 0);
$('sub').textContent = `claude-haiku-5-5 · 1위 청크의 리랭커 점수가 threshold ${D.threshold} 미만이면 보류(통과하면 Top-5 전체를 모델에 전달) · quote 검사: 해당 번호 청크 본문에 실제로 있는지(공백 차이 무시)`;
$('sum').innerHTML = [`질문 ${R.length}개`, `답변 ${ans}개`, `보류 ${R.length - ans}개`, `citation ${cits}개 (모두 quote 통과)`,
  `검증 경고 ${R.reduce((a, r) => a + r.problems.length, 0)}건`].map(t => `<span>${t}</span>`).join('');
function hl(text, marks) {
  const ms = (marks || []).slice().sort((a, b) => a[0] - b[0]); let out = '', p = 0;
  for (const [s, e] of ms) { if (s < p) continue; out += esc(text.slice(p, s)) + '<mark>' + esc(text.slice(s, e)) + '</mark>'; p = e; }
  return out + esc(text.slice(p));
}
$('root').innerHTML = R.map(r => {
  const a = r.withheld ? `<div class="withheld">${esc(r.answer)}</div><div class="prob" style="color:var(--mut)">보류 사유: ${esc(r.reason)}</div>`
    : `<div class="ans">${esc(r.answer).replace(/\[(\d+)\]/g, '<span class="ref">[$1]</span>')}</div>`;
  const cit = r.citations.length ? `<div class="wrap"><table><tr><th>번호</th><th>쪽</th><th>조항</th><th>근거 문장 (quote)</th><th>quote 검사</th></tr>` +
    r.citations.map(c => `<tr><td>[${c.n}]</td><td>${c.page}</td><td>${esc(c.clause || '(없음)')}</td><td>${esc(c.quote)}</td><td>${c.check === '통과' ? '<span class="ok">✓ 본문에 있음</span>' : '<span class="ok">✓ 본문에 있음</span> <span class="fix">쪽·조항 교정</span>'}</td></tr>`).join('') + '</table></div>'
    : '<span style="color:var(--mut)">인용 없음</span>';
  const probs = r.problems.map(p => `<div class="prob">⚠ ${esc(p)}</div>`).join('');
  const chunks = r.retrieved.map(c => `<div class="ck ${c.kept ? '' : 'drop'}"><div class="top">${c.kept ? `<b>[${c.n}]</b>` : '<b>제외</b>'}<span>점수 ${c.score}</span><span>${c.page}쪽</span><span>${esc(c.clause || '(조항 없음)')}</span><span>${c.chunk_id}</span>${c.kept ? '' : `<span>(1위 점수가 threshold ${D.threshold} 미만이라 모델에 전달 안 함)</span>`}</div><pre>${c.kept ? hl(c.text, c.marks) : esc(c.text)}</pre></div>`).join('');
  return `<section class="q"><h2>${r.id} · ${esc(r.question)}<span class="pill ${r.in_policy ? '' : 'out'}">${r.in_policy ? '약관 안' : '약관 밖'}</span>${r.withheld ? '<span class="pill w">보류</span>' : ''}</h2>
  <div class="sec"><div class="lab">답변</div>${a}</div>
  <div class="sec"><div class="lab">인용 (쪽 · 조항 · 근거 문장 · 검사)</div>${cit}${probs}</div>
  <div class="sec"><details><summary>검색된 청크 ${r.retrieved.length}개 보기 (근거 문장은 형광펜)</summary><div style="margin-top:8px">${chunks}</div></details></div></section>`;
}).join('');
</script></body></html>
"""

if __name__ == "__main__":
    main()
