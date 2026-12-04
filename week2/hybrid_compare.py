"""test_questions.json 질문마다 Vector / BM25 / Hybrid(RRF) Top-5를 3열로 비교해 hybrid_compare.html로 저장.

실행: .\\venv\\Scripts\\python.exe hybrid_compare.py
표시 규칙
  - 같은 질문 안에서 2개 이상 방식의 Top-5에 함께 나온 청크: 같은 색(질문 안에서 청크마다 색 지정)
  - BM25 Top-5에만 나온 청크(Vector·Hybrid Top-5에는 없음): 강조(굵은 테두리 + 'BM25 단독')
  - BM25 Top-5에는 있고 Vector Top-5에는 없는 청크: 'Vector 놓침' 표시
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from search import bm25_search, hybrid_search, tokenize, vector_search

ROOT = Path(__file__).resolve().parent
K = 5
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    questions = json.load(open(ROOT / "test_questions.json", encoding="utf-8"))
    data = []
    for q in questions:
        cols = {"Vector": vector_search(q["question"], K),
                "BM25": bm25_search(q["question"], K),
                "Hybrid": hybrid_search(q["question"], K)}
        ids = {n: [r["chunk_id"] for r in rs] for n, rs in cols.items()}
        for n, rs in cols.items():
            for rank, r in enumerate(rs, 1):
                r["rank"] = rank
                r["in"] = [m for m in cols if r["chunk_id"] in ids[m]]
                r["bm25_only"] = r["in"] == ["BM25"]
                r["vec_miss"] = n == "BM25" and "Vector" not in r["in"]
        data.append({**q, "tokens": tokenize(q["question"]), "cols": cols})
        print(q["id"], {n: [i[-8:] for i in v] for n, v in ids.items()})
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "hybrid_compare.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print("저장: hybrid_compare.html")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>하이브리드 검색 비교</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2430;--mut:#667085;--card:#fff;--line:#d9dee7;--acc:#2a6df4;--hot:#d92d20;
--c0:#dbeafe;--c1:#dcfce7;--c2:#fef3c7;--c3:#fce7f3;--c4:#ede9fe;--c5:#ccfbf1;--c6:#ffedd5;--c7:#e5e7eb}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--mut:#98a2b3;--card:#1c2027;--line:#2e3540;--acc:#6ea0ff;--hot:#ff7a6b;
--c0:#1e3a5f;--c1:#14532d;--c2:#5a4410;--c3:#5b1e44;--c4:#3b2a6b;--c5:#0f4d49;--c6:#5c2f12;--c7:#3a4150}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif;padding:16px max(16px,env(safe-area-inset-right)) 32px max(16px,env(safe-area-inset-left))}
h1{font-size:18px;margin:0 0 6px}
.legend{color:var(--mut);font-size:13px;margin-bottom:14px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
.sw{display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:-2px;margin-right:4px;border:1px solid var(--line)}
.q{background:var(--card);border:1px solid var(--line);border-radius:8px;margin-bottom:16px}
.q>h2{font-size:15px;margin:0;padding:10px 12px;border-bottom:1px solid var(--line)}
.q>h2 small{display:block;font-weight:400;color:var(--mut);font-size:12px;margin-top:2px}
.pill{font-size:11px;padding:1px 8px;border-radius:99px;border:1px solid var(--line);margin-left:6px;font-weight:400}
.pill.out{color:var(--hot);border-color:var(--hot)}
.wrap{overflow-x:auto}
.cols{display:grid;grid-template-columns:repeat(3,minmax(260px,1fr));gap:10px;padding:10px}
.col h3{font-size:13px;margin:0 0 6px}
.item{border:1px solid var(--line);border-left:6px solid var(--line);border-radius:6px;padding:6px 8px;margin-bottom:6px;font-size:12.5px}
.item.shared{border-left-color:var(--fg)}
.item.hot{border:2px solid var(--hot);border-left:6px solid var(--hot)}
.top{display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center;color:var(--mut);font-size:11.5px;margin-bottom:3px}
.top b{color:var(--fg)}
.badge{padding:0 6px;border-radius:4px;border:1px solid var(--hot);color:var(--hot);font-weight:600}
.cl{font-weight:600;font-size:12px}
details summary{cursor:pointer;list-style:none}details summary::-webkit-details-marker{display:none}
.txt{white-space:pre-wrap;word-break:break-word;margin-top:3px}
.empty{color:var(--mut);padding:8px}
</style></head><body>
<h1>하이브리드 검색 비교 (Vector / BM25 / Hybrid)</h1>
<div class="legend" id="legend"></div>
<div id="root"></div>
<script id="d" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('d').textContent);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
document.getElementById('legend').innerHTML =
  '<span><span class="sw" style="background:var(--c0)"></span><span class="sw" style="background:var(--c1)"></span><span class="sw" style="background:var(--c2)"></span> 같은 색 = 같은 질문에서 2개 이상 방식에 함께 나온 청크</span>' +
  '<span><span class="sw" style="background:var(--card);border:2px solid var(--hot)"></span> 빨간 테두리 = BM25에만 나온 청크</span>' +
  '<span>"Vector 놓침" = BM25 Top-5에는 있고 Vector Top-5에는 없는 청크</span>' +
  '<span>점수: Vector=코사인 유사도, BM25=BM25 점수, Hybrid=RRF(k=60)</span>';
document.getElementById('root').innerHTML = D.map(q => {
  const color = {}; let n = 0;
  Object.values(q.cols).flat().forEach(r => { if (r.in.length > 1 && !(r.chunk_id in color)) color[r.chunk_id] = n++ % 8; });
  const cols = Object.entries(q.cols).map(([name, rs]) => `<div class="col"><h3>${name}</h3>` +
    (rs.length ? rs.map(r => {
      const c = r.chunk_id in color;
      const cls = 'item' + (c ? ' shared' : '') + (r.bm25_only ? ' hot' : '');
      const bg = c ? `style="background:var(--c${color[r.chunk_id]})"` : '';
      return `<div class="${cls}" ${bg}><div class="top"><b>#${r.rank}</b><span>점수 ${r.score}</span><span>${r.page}쪽</span><span>${r.chunk_id}</span>` +
        (r.bm25_only ? '<span class="badge">BM25 단독</span>' : '') + (r.vec_miss ? '<span class="badge">Vector 놓침</span>' : '') +
        `</div><div class="cl">${r.clause ? esc(r.clause) : '(조항 없음)'}</div>` +
        `<details><summary class="txt">${esc(r.text.slice(0, 90))}${r.text.length > 90 ? '… (펼치기)' : ''}</summary><div class="txt">${esc(r.text)}</div></details></div>`;
    }).join('') : '<div class="empty">결과 없음 (질문의 내용어가 어느 청크에도 없음)</div>') + '</div>').join('');
  return `<section class="q"><h2>${q.id} · ${esc(q.question)}<span class="pill ${q.in_policy ? '' : 'out'}">${q.in_policy ? '약관 안' : '약관 밖'}</span><small>BM25 토큰: ${q.tokens.map(esc).join(' · ')}</small></h2><div class="wrap"><div class="cols">${cols}</div></div></section>`;
}).join('');
</script></body></html>
"""

if __name__ == "__main__":
    main()
