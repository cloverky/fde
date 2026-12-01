"""devteam/results 를 읽어서 devteam/report.html 을 만든다. (실험이 늘 때마다 다시 실행)
사용: .\\venv\\Scripts\\python.exe devteam\\make_report.py
"""
import csv
import html
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
LABELS = ["버그", "문의", "개선 요청", "판단 불가"]
e = html.escape


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


exps = read(RES / "experiments.csv")
latest = exps[-1]
run_dir = RES / latest["run_id"]
preds = read(run_dir / "predictions.csv")
cm = read(run_dir / "confusion_matrix.csv")

# 실험 이력 표
hist = "".join(
    f"<tr><td>{e(r['version'])}</td><td>{e(r['note'])}</td><td>{float(r['accuracy']):.3f}</td>"
    f"<td>{float(r['macro_f1']):.3f}</td><td>{float(r['hard_accuracy']):.3f}</td><td>{r['parse_fail']}</td>"
    f"<td>{r['avg_latency_ms']}</td><td>${r['cost_usd']}</td></tr>" for r in exps)

# 혼동행렬 (대각선=초록, 그 외 값>0=빨강)
cols = [k for k in cm[0].keys() if k != "정답\\예측"]
head = "".join(f"<th>{e(c)}</th>" for c in cols)
body = ""
for row in cm:
    g = row["정답\\예측"]
    cells = ""
    for c in cols:
        v = int(row[c])
        cls = "ok" if c == g and v else ("bad" if v else "zero")
        cells += f"<td class='{cls}'>{v}</td>"
    body += f"<tr><th>{e(g)}</th>{cells}</tr>"

# 틀린 문장
wrong = [p for p in preds if p["correct"] != "true"]
wrong_html = "".join(
    f"<div class='card'><div class='q'>{e(p['question'])}</div>"
    f"<div>정답 <b>{e(p['label'])}</b> → 예측 <b class='red'>{e(p['pred'])}</b> "
    f"<span class='tag'>{e(p['id'][-3:])}번 · {e(p['difficulty'])} · 규칙 {e(p['rule'])}</span></div></div>"
    for p in wrong) or "<p>틀린 항목 없음</p>"

# 전체 40개
allrows = "".join(
    f"<tr class='{'' if p['correct']=='true' else 'wrongrow'}'><td>{e(p['id'][-3:])}</td><td>{e(p['difficulty'])}</td>"
    f"<td>{e(p['question'])}</td><td>{e(p['label'])}</td><td>{e(p['pred'])}</td>"
    f"<td>{'O' if p['correct']=='true' else 'X'}</td></tr>" for p in preds)

doc = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>개발팀 분류 평가</title>
<style>
body{{font-family:'Malgun Gothic',system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222;background:#fafafa}}
h1{{margin-bottom:4px}} h2{{margin-top:32px;border-bottom:2px solid #ddd;padding-bottom:4px}}
.sub{{color:#666}} .kpis{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}}
.kpi{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 18px;min-width:130px}}
.kpi b{{display:block;font-size:26px}} .kpi span{{color:#666;font-size:13px}}
table{{border-collapse:collapse;background:#fff;width:100%}} th,td{{border:1px solid #ddd;padding:6px 10px;text-align:left;font-size:14px}}
th{{background:#f0f0f0}} .cmt td,.cmt th{{text-align:center}}
td.ok{{background:#c8e6c9;font-weight:bold}} td.bad{{background:#ffcdd2;font-weight:bold}} td.zero{{color:#bbb}}
.card{{background:#fff;border:1px solid #ddd;border-left:5px solid #e53935;border-radius:6px;padding:10px 14px;margin:8px 0}}
.q{{font-size:16px;margin-bottom:4px}} .red{{color:#c62828}} .tag{{color:#666;font-size:12px;margin-left:8px}}
tr.wrongrow td{{background:#fff3f3}} .scroll{{overflow-x:auto}}
</style></head><body>
<h1>개발팀 버그 제보 분류 평가</h1>
<div class="sub">최신 실행: {e(latest['run_id'])} · 버전 {e(latest['version'])} · {e(latest['note'])} · 모델 {e(latest['model'])}</div>
<div class="kpis">
<div class="kpi"><b>{float(latest['accuracy']):.1%}</b><span>정확도 (n={latest['n']})</span></div>
<div class="kpi"><b>{float(latest['macro_f1']):.3f}</b><span>macro F1</span></div>
<div class="kpi"><b>{float(latest['hard_accuracy']):.1%}</b><span>hard 정확도</span></div>
<div class="kpi"><b>{latest['parse_fail']}</b><span>파싱 실패</span></div>
<div class="kpi"><b>{latest['avg_latency_ms']}ms</b><span>평균 지연</span></div>
<div class="kpi"><b>${latest['cost_usd']}</b><span>총 비용</span></div>
</div>
<h2>실험 이력</h2><div class="scroll"><table><tr><th>버전</th><th>변경</th><th>accuracy</th><th>macro F1</th><th>hard acc</th><th>파싱실패</th><th>지연(ms)</th><th>비용</th></tr>{hist}</table></div>
<h2>혼동행렬 (행=정답, 열=예측)</h2><table class="cmt"><tr><th></th>{head}</tr>{body}</table>
<h2>틀린 문장 ({len(wrong)}개)</h2>{wrong_html}
<h2>전체 {len(preds)}개 결과</h2><div class="scroll"><table><tr><th>번호</th><th>난이도</th><th>제보</th><th>정답</th><th>예측</th><th></th></tr>{allrows}</table></div>
</body></html>"""

out = HERE / "report.html"
out.write_text(doc, encoding="utf-8")
print("저장:", out)
