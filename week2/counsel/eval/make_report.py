"""평가 기록(experiments.csv + 최신 results.jsonl)으로 리포트 HTML(eval/report.html)을 만든다.

실행: .\\venv\\Scripts\\python.exe counsel\\eval\\make_report.py
"""
import csv
import html
import json
from pathlib import Path

HERE = Path(__file__).parent
runs = list(csv.DictReader(open(HERE / "experiments.csv", encoding="utf-8-sig")))
latest = sorted((HERE / "results").glob("*/results.jsonl"))[-1]
rows = [json.loads(l) for l in open(latest, encoding="utf-8")]
scen = {s["id"]: s for s in json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]}
e = html.escape

LABELS = ["v1", "v2", "v3", "v4"]
CHANGES = [
    "기준선. 4단계(분석·검색·판정·답변), effort low, thinking off",
    "결론 미루지 않기 · 근거 최대 5줄(숫자·감액·예외 우선) · 날짜 계산 금지 · 인사 의도 추가 · 인용 검증을 2-gram 90%로 완화. 채점기 쪽 번호 버그 수정",
    "일상어→약관 용어 매핑(레진→충전치료 등) · 고객이 선택돼 있으면 계약 항상 조회 · 판정에서 계약으로 알 수 있는 조건은 충족/불충족으로 판단",
    "v3 + effort medium (thinking은 off 유지). 현재 기본값",
]
METRICS = [("status_acc", "상태 정확도", "답변/부분답변/되묻기/보류/약관외 판단이 허용 목록에 맞은 비율", 1),
           ("cite_hit", "정답 조항 인용", "정답 조항이 인용에 들어간 비율 (정답 조항이 있는 31턴)", 1),
           ("answer_score", "답변 점수", "정답 조항 원문 대비 Haiku 채점 0~2점 평균", 2),
           ("answer_2pt", "2점 비율", "결론·숫자·조건이 모두 맞은 답변 비율", 1),
           ("rewrite_acc", "재작성", "앞 턴 맥락 단어가 재작성 질문에 들어간 비율 (20턴)", 1),
           ("cite_valid", "인용 검증 통과", "모델이 낸 인용 중 원문 대조를 통과한 비율", 1),
           ("sec_mean", "평균 시간(초)", "한 턴 처리 시간", None),
           ("cache_read_ratio", "캐시 읽기", "입력 토큰 중 prefix cache에서 읽은 비율", 1)]

FIXES = [
    ("결론을 계속 미룸", "v1 36턴 중 31턴이 '부분답변'. 고객 계약으로 판단할 수 있는 것도 '확정할 수 없다'고 함",
     "부담보 부위가 하악 좌측 어금니인데 '다른 치아는 괜찮나'에 판단 보류", "답변 규칙: 계약으로 알 수 있는 조건은 판단해서 결론에 씀 (v2), 판정 단계에도 같은 규칙 (v3)"),
    ("핵심 숫자·예외 누락", "근거를 3줄·600자로 제한해 연간 한도·감액·재해 예외가 빠짐",
     "임플란트 '2년 미만 연간 3개 한도' 누락", "근거 최대 5줄·900자, 우선순위(지급사유→숫자→감액→예외→면책) 명시 (v2)"),
    ("날짜 계산 실수", "'계약일부터 90일이 지난 날의 다음날'을 직접 계산하다 하루 틀림",
     "보장개시일 2024-08-08을 08-09로 안내", "날짜 직접 계산 금지, 원문 규칙과 기준일만 안내 (v2). v4에도 1건 남음"),
    ("인사에 보류", "'감사합니다'에 인용이 없어 서버가 '보류'로 강등",
     "S07-3", "의도에 '인사' 추가, 검색 없이 짧게 답함 (v2)"),
    ("맞는 인용이 탈락", "모델이 떨어진 두 문장을 이어 붙이거나 괄호를 생략해 글자 일치 검증에서 탈락 → 답변 전체가 보류",
     "해약환급금 질문(S09-3)이 보류", "인용 검증을 '2-gram 90% 이상'으로 완화 (v2). 인용 검증 통과율 0.89→0.98"),
    ("일상어를 못 알아들음", "'레진으로 치료'를 충전치료로 바꾸지 못해 '레진은 약관에 없다'고 답함",
     "S08-2 답변 0점", "분석 단계에 일상어→약관 용어 표 추가 (v3). 재작성 0.95→1.00"),
    ("계약을 안 보고 답함", "'절차' 의도에서는 계약을 조회하지 않아 가입된 특약을 '확인 불가'라고 함",
     "대리청구 특약 가입 고객에게 '가입 여부 확인 필요'", "고객이 선택돼 있으면 서버가 계약을 항상 조회 (v3)"),
    ("채점기 버그", "채점기가 쪽 번호를 메타데이터로 모르고 '원문에 없는 페이지'라며 감점",
     "1점 답변 다수의 감점 사유", "채점 프롬프트에 쪽 번호가 머리말 메타데이터라고 명시 (v2). v1→v2 상승분에 섞여 있음"),
]


def fmt(v, kind):
    v = float(v)
    return f"{v:.1f}" if kind is None else (f"{v:.2f}" if kind == 2 else f"{v * 100:.0f}%")


def status_cls(r):
    if not r["status_ok"]:
        return "bad"
    s = r.get("answer_score")
    return "na" if s is None else ("ok" if s == 2 else ("mid" if s == 1 else "bad"))


hist = "".join(
    f"<tr><th scope='row'>{LABELS[i]}</th><td class='chg'>{e(CHANGES[i])}</td>"
    + "".join(f"<td class='num{' best' if i == len(runs) - 1 else ''}'>{fmt(r[k], kind)}</td>" for k, _, _, kind in METRICS) + "</tr>"
    for i, r in enumerate(runs))
head = "".join(f"<th scope='col' title='{e(d)}'>{e(n)}</th>" for _, n, d, _ in METRICS)
defs = "".join(f"<div><dt>{e(n)}</dt><dd>{e(d)}</dd></div>" for _, n, d, _ in METRICS)
fixes = "".join(f"<tr><th scope='row'>{e(a)}</th><td>{e(b)}</td><td>{e(c)}</td><td>{e(d)}</td></tr>" for a, b, c, d in FIXES)

cards = []
for sid in sorted(scen):
    turns = [r for r in rows if r["scenario"] == sid]
    items = []
    for r in turns:
        score = "–" if r.get("answer_score") is None else f"{r['answer_score']}점"
        hit = "" if "cite_hit" not in r else ("정답 조항 인용" if r["cite_hit"] else "정답 조항 미인용")
        why = r.get("answer_reason", "")
        items.append(f"""<li class="turn {status_cls(r)}">
          <div class="q"><span class="tn">T{r['turn']}</span>{e(r['q'])}</div>
          <div class="rw">재작성: {e(r['rewritten'])}</div>
          <div class="tags"><span class="st">{e(r['status'])}</span><span>{score}</span>{f'<span>{hit}</span>' if hit else ''}<span>{r['sec']}s</span></div>
          {f'<details><summary>채점 이유</summary><p>{e(why)}</p></details>' if why else ''}
        </li>""")
    sc = scen[sid]
    cards.append(f"<article class='scen'><h3><span class='sid'>{sid}</span>{e(sc['title'])}</h3><p class='cust'>고객 {sc['customer']}</p><ol>{''.join(items)}</ol></article>")

v1, v4 = runs[0], runs[-1]
page = f"""<title>상담 챗봇 평가 기록</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;700&family=IBM+Plex+Mono:wght@500&display=swap">
<style>
/* 레이아웃: 한 열 문서. 요약 수치 → 개선 히스토리 표 → 실패 패턴과 수정 → 시나리오별 턴 결과 */
:root {{
  --bg: #f5f6f3; --surface: #ffffff; --fg: #1c2420; --muted: #5d6a63; --line: #d8ded9;
  --accent: #1f6f5c; --ok: #1f7a4d; --mid: #9a6a05; --bad: #b3382c; --chip: #eef2ef;
  --body: "IBM Plex Sans KR", "Malgun Gothic", system-ui, sans-serif; --mono: "IBM Plex Mono", ui-monospace, Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #111613; --surface: #19201c; --fg: #e3ebe6; --muted: #98a69f; --line: #2c3631;
  --accent: #63c3a8; --ok: #5fcf92; --mid: #e6b04f; --bad: #ff8b7d; --chip: #222b26; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #111613; --surface: #19201c; --fg: #e3ebe6; --muted: #98a69f; --line: #2c3631;
  --accent: #63c3a8; --ok: #5fcf92; --mid: #e6b04f; --bad: #ff8b7d; --chip: #222b26; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--fg); font-family: var(--body); font-size: 15px; line-height: 1.65; word-break: keep-all;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 32px 64px; }}
main {{ max-width: 1080px; margin: 0 auto; display: flex; flex-direction: column; gap: 40px; }}
h1 {{ font-size: 28px; margin: 0; text-wrap: balance; }} h2 {{ font-size: 19px; margin: 0 0 12px; }} h3 {{ font-size: 15px; margin: 0; }}
.lede {{ color: var(--muted); max-width: 68ch; margin: 8px 0 0; }}
.meta {{ font-family: var(--mono); font-size: 12px; color: var(--muted); letter-spacing: .02em; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }}
.kpi {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
.kpi .n {{ font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; }}
.kpi .from {{ color: var(--muted); font-size: 13px; }} .kpi .l {{ font-size: 13px; font-weight: 500; }}
.tbl {{ overflow-x: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
thead th {{ font-size: 12px; color: var(--muted); font-weight: 500; white-space: nowrap; }}
tbody tr:last-child th, tbody tr:last-child td {{ border-bottom: 0; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }} td.best {{ font-weight: 700; color: var(--accent); }}
td.chg {{ min-width: 260px; max-width: 380px; }}
dl.defs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px 20px; margin: 12px 0 0; font-size: 13px; }}
dl.defs dt {{ font-weight: 700; }} dl.defs dd {{ margin: 0; color: var(--muted); }}
.note {{ font-size: 13px; color: var(--muted); margin: 10px 0 0; }}
.scens {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
.scen {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px; min-width: 0; }}
.sid {{ font-family: var(--mono); color: var(--accent); margin-right: 8px; }} .cust {{ margin: 2px 0 8px; font-size: 12px; color: var(--muted); }}
.scen ol {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; }}
.turn {{ border-left: 3px solid var(--line); padding: 2px 0 2px 10px; }}
.turn.ok {{ border-color: var(--ok); }} .turn.mid {{ border-color: var(--mid); }} .turn.bad {{ border-color: var(--bad); }}
.q {{ font-weight: 500; }} .tn {{ font-family: var(--mono); font-size: 11px; color: var(--muted); margin-right: 6px; }}
.rw {{ font-size: 12px; color: var(--muted); }}
.tags {{ display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }}
.tags span {{ background: var(--chip); border-radius: 5px; padding: 0 7px; font-size: 12px; }}
.tags .st {{ font-weight: 700; }}
details {{ font-size: 12.5px; color: var(--muted); margin-top: 4px; }} details p {{ margin: 4px 0 0; }} summary {{ cursor: pointer; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12.5px; color: var(--muted); margin-bottom: 10px; }}
.legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
</style>
<main>
<header>
  <div class="meta">2주차 추가 과제 · 보험 상담 멀티턴 RAG 챗봇 · claude-haiku-5-5</div>
  <h1>상담 챗봇 평가 기록</h1>
  <p class="lede">상담 시나리오 12개 × 3턴(36턴)을 같은 평가셋으로 4번 돌리며 고친 기록이다. 답변 점수는 정답 조항 원문·답변이 인용한 원문·고객 계약을 함께 주고 Haiku 5.5가 0~2점으로 채점했다.</p>
</header>

<section aria-label="v1 대비 v4">
  <div class="kpis">
    <div class="kpi"><div class="l">답변 점수 (0~2)</div><div class="n">{float(v4['answer_score']):.2f}</div><div class="from">v1 {float(v1['answer_score']):.2f}</div></div>
    <div class="kpi"><div class="l">2점(완전 정답) 비율</div><div class="n">{float(v4['answer_2pt']) * 100:.0f}%</div><div class="from">v1 {float(v1['answer_2pt']) * 100:.0f}%</div></div>
    <div class="kpi"><div class="l">정답 조항 인용</div><div class="n">{float(v4['cite_hit']) * 100:.0f}%</div><div class="from">v1 {float(v1['cite_hit']) * 100:.0f}%</div></div>
    <div class="kpi"><div class="l">상태 판단 정확도</div><div class="n">{float(v4['status_acc']) * 100:.0f}%</div><div class="from">v1 {float(v1['status_acc']) * 100:.0f}%</div></div>
    <div class="kpi"><div class="l">한 턴 평균 시간</div><div class="n">{float(v4['sec_mean']):.1f}s</div><div class="from">v1 {float(v1['sec_mean']):.1f}s · 캐시 읽기 {float(v4['cache_read_ratio']) * 100:.0f}%</div></div>
  </div>
</section>

<section>
  <h2>개선 히스토리</h2>
  <div class="tbl"><table>
    <thead><tr><th scope="col">Run</th><th scope="col">바꾼 것</th>{head}</tr></thead>
    <tbody>{hist}</tbody>
  </table></div>
  <dl class="defs">{defs}</dl>
  <p class="note">v2의 답변 점수 상승에는 채점기 수정 효과가 섞여 있다. 같은 설정을 다시 돌리면 답변 점수가 ±0.05쯤 흔들려서, v2와 v3의 차이(1.39 → 1.36)는 차이가 없는 것으로 본다. thinking on/off는 평가셋 이전에 2턴으로 비교했다: 품질은 비슷하고 한 턴 38초 → 16초라 off로 정했다.</p>
</section>

<section>
  <h2>실패 패턴과 수정</h2>
  <div class="tbl"><table>
    <thead><tr><th scope="col">패턴</th><th scope="col">원인</th><th scope="col">예</th><th scope="col">수정 (Run)</th></tr></thead>
    <tbody>{fixes}</tbody>
  </table></div>
</section>

<section>
  <h2>v4 턴별 결과</h2>
  <div class="legend"><span><i style="background:var(--ok)"></i>2점</span><span><i style="background:var(--mid)"></i>1점</span><span><i style="background:var(--bad)"></i>0점 또는 상태 판단 틀림</span><span><i style="background:var(--line)"></i>채점 대상 아님 (되묻기·약관외·인사)</span></div>
  <div class="scens">{''.join(cards)}</div>
  <p class="note">남은 1점 답변은 대부분 한도·예외 조건 일부 누락이다. 그 밖에 청크의 조항 이름이 합쳐진 청크의 첫 조항이라 다른 조 내용을 앞 조 이름으로 인용한 경우, 경계 날짜를 하루 틀리게 계산한 경우(1건)가 있다.</p>
</section>
</main>
"""
(HERE / "report.html").write_text(page, encoding="utf-8")
print("report.html", len(page), "chars,", latest.parent.name)
