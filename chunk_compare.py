"""policy.pdf 36~45쪽: Docling 파싱 -> 청킹 3종 비교(p038) -> 메타데이터 -> chunk_compare.html, chunks.jsonl

실행: .\\venv\\Scripts\\python.exe chunk_compare.py          (md\\pNNN.md가 있으면 파싱 생략)
      .\\venv\\Scripts\\python.exe chunk_compare.py --reparse (Docling 다시 돌림)
"""
import base64
import html
import json
import re
import sys
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "policy.pdf"
MD_DIR = ROOT / "md"
PAGES = list(range(36, 46))
COMPARE_PAGE = 38
SIZE, OVERLAP = 200, 40

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------- 0. Docling 파싱 (CPU, OCR·VLM 없음, 기본 파이프라인) ----------
def parse_pages(force):
    MD_DIR.mkdir(exist_ok=True)
    todo = [p for p in PAGES if force or not (MD_DIR / f"p{p:03d}.md").exists()]
    if not todo:
        print("md\\ 파일이 이미 있어 Docling 파싱을 생략합니다 (--reparse로 다시 실행)")
        return
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    for p in todo:
        md = conv.convert(str(PDF), page_range=(p, p)).document.export_to_markdown()
        (MD_DIR / f"p{p:03d}.md").write_text(md, encoding="utf-8")
        print(f"  p{p:03d}.md 저장 ({len(md)}자)")


def load_clean(p):
    """청킹용 텍스트: Docling이 넣은 이미지 주석 제거, HTML 이스케이프(&lt; 등) 복원."""
    t = (MD_DIR / f"p{p:03d}.md").read_text(encoding="utf-8")
    t = re.sub(r"<!--.*?-->", "", t)
    return html.unescape(t).strip()


# ---------- 메타데이터 (규칙 기반, LLM 없음) ----------
# 줄 맨 앞의 '제n조' / '제n조의m' (Docling이 앞에 붙인 '## ' 표시는 허용)
ARTICLE = re.compile(r"^(?:#{1,6}[ \t]*)?(제[ \t]*\d+[ \t]*조(?:의[ \t]*\d+)?)[ \t]*(.*)$", re.M)
TOC = [(t, pg) for lvl, t, pg in pymupdf.open(PDF).get_toc() if lvl == 2]


def section_of(page):
    """PDF 목차에서 이 쪽이 속한 마지막 항목(관)."""
    cur = ""
    for title, pg in TOC:
        if pg <= page:
            cur = title
    return cur


def headings(text):
    """[(시작 위치, '제2조의4 제목')]"""
    out = []
    for m in ARTICLE.finditer(text):
        no = re.sub(r"\s+", "", m.group(1))
        out.append((m.start(), f"{no} {m.group(2).strip()}".strip()))
    return out


def clause_at(hs, pos):
    cur = ""
    for start, name in hs:
        if start <= pos:
            cur = name
    return cur


def meta(text, start, page, hs, clause=None):
    return {"page": page, "section": section_of(page),
            "clause": clause_at(hs, start) if clause is None else clause, "chars": len(text)}


# ---------- 청킹 ----------
def fixed_windows(text, size=SIZE, overlap=OVERLAP):
    """size자 창을 (size-overlap)자씩 밀며 자른다. [(시작 위치, 조각)]"""
    out, i, step = [], 0, size - overlap
    while text[i:i + size].strip():
        out.append((i, text[i:i + size]))
        if i + size >= len(text):
            break
        i += step
    return out


def chunk_fixed(text):
    return [(s, c) for s, c in fixed_windows(text)]


def chunk_recursive(text):
    sp = RecursiveCharacterTextSplitter(chunk_size=SIZE, chunk_overlap=OVERLAP, add_start_index=True)
    return [(d.metadata["start_index"], d.page_content) for d in sp.create_documents([text])]


def chunk_structure(text):
    hs = headings(text)
    if not hs:
        return [(0, text)] if text else []
    cuts = [0] + [s for s, _ in hs if s > 0] + [len(text)]
    cuts = sorted(set(cuts))
    return [(a, text[a:b].strip()) for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


METHODS = [("고정 길이", f"{SIZE}자 / 겹침 {OVERLAP}자", chunk_fixed),
           ("재귀 분할", f"RecursiveCharacterTextSplitter {SIZE}/{OVERLAP}", chunk_recursive),
           ("문서 구조", "줄 맨 앞 '제n조'에서 자름", chunk_structure)]


# ---------- 4. 36~45쪽 전체: 조 단위 -> 조 안에서 고정 길이 -> chunks.jsonl ----------
def build_jsonl():
    rows = []
    carry = ""  # 앞 쪽의 마지막 조항. 쪽 맨 앞(첫 '제n조' 이전) 본문은 이 조항에서 이어진 것으로 본다.
    for p in PAGES:
        text = load_clean(p)
        hs = headings(text)
        for seg_start, seg in chunk_structure(text):
            clause = clause_at(hs, seg_start) or carry  # 앞 쪽에도 조항이 없으면 빈 값
            for _, c in fixed_windows(seg):
                rows.append({"chunk_id": f"p{p:03d}-{sum(r['page'] == p for r in rows) + 1:03d}",
                             "text": c.strip(), "page": p, "section": section_of(p), "clause": clause})
        carry = hs[-1][1] if hs else carry
    with open(ROOT / "chunks.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


# ---------- 3. HTML ----------
def page_jpg_b64(page):
    pix = pymupdf.open(PDF)[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4))
    return base64.b64encode(pix.tobytes("jpg", jpg_quality=80)).decode()


def build_html():
    text = load_clean(COMPARE_PAGE)
    hs = headings(text)
    methods = []
    for name, desc, fn in METHODS:
        chunks = []
        for i, (start, c) in enumerate(fn(text), 1):
            chunks.append({"n": i, "text": c, "start": start, **meta(c, start, COMPARE_PAGE, hs)})
        lens = [c["chars"] for c in chunks]
        methods.append({"name": name, "desc": desc, "chunks": chunks, "count": len(chunks),
                        "avg": round(sum(lens) / len(lens), 1), "min": min(lens), "max": max(lens)})
    data = {"page": COMPARE_PAGE, "source": text, "image": page_jpg_b64(COMPARE_PAGE), "methods": methods}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "chunk_compare.html").write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    return methods


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>청킹 방식 비교</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2430;--mut:#667085;--card:#fff;--line:#d9dee7;--acc:#2a6df4;--tag:#eef2fb}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--mut:#98a2b3;--card:#1c2027;--line:#2e3540;--acc:#6ea0ff;--tag:#252c38}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif;padding:16px max(16px,env(safe-area-inset-right)) 32px max(16px,env(safe-area-inset-left))}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mut);margin:0 0 14px;font-size:13px}
table{border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;margin-bottom:14px}
th,td{padding:6px 14px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child,td.l,th.l{text-align:left}
th{color:var(--mut);font-weight:600;font-size:12px}
.wrap{overflow-x:auto}
.grid{display:grid;grid-template-columns:repeat(4,minmax(260px,1fr));gap:12px;align-items:start}
.col{background:var(--card);border:1px solid var(--line);border-radius:8px;min-width:0}
.col>h2{font-size:14px;margin:0;padding:8px 10px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--card);border-radius:8px 8px 0 0}
.col>h2 small{display:block;font-weight:400;color:var(--mut);font-size:12px}
.body{padding:8px;display:flex;flex-direction:column;gap:8px;max-height:82vh;overflow:auto}
.body img{width:100%;border:1px solid var(--line)}
pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12px/1.55 ui-monospace,Consolas,monospace}
.chunk{border:1px solid var(--line);border-radius:6px;padding:6px 8px}
.chunk .tags{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:5px}
.tag{background:var(--tag);border-radius:4px;padding:0 6px;font-size:11px;color:var(--mut)}
.tag b{color:var(--acc);font-weight:600}
.empty{color:var(--mut)}
</style></head><body>
<h1>청킹 방식 비교</h1>
<p class="sub" id="sub"></p>
<div class="wrap"><table id="sum"></table></div>
<div class="wrap"><div class="grid" id="grid"></div></div>
<script id="d" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('d').textContent);
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
$('sub').textContent = `policy.pdf ${D.page}쪽 (Docling 파싱 결과 ${D.source.length}자) · 메타데이터는 규칙(정규식·PDF 목차)으로 부여`;
$('sum').innerHTML = '<tr><th class="l">방식</th><th>청크 수</th><th>평균 길이</th><th>최소</th><th>최대</th></tr>' +
  D.methods.map(m => `<tr><td class="l">${m.name}<br><span style="color:var(--mut);font-size:12px">${esc(m.desc)}</span></td><td>${m.count}</td><td>${m.avg}자</td><td>${m.min}자</td><td>${m.max}자</td></tr>`).join('');
const src = `<section class="col"><h2>원문 페이지<small>${D.page}쪽</small></h2><div class="body"><img alt="원본 ${D.page}쪽" src="data:image/jpeg;base64,${D.image}"><pre>${esc(D.source)}</pre></div></section>`;
const cols = D.methods.map(m => `<section class="col"><h2>${m.name}<small>${m.count}개 · 평균 ${m.avg}자</small></h2><div class="body">` +
  m.chunks.map(c => `<div class="chunk"><div class="tags"><span class="tag"><b>#${c.n}</b></span><span class="tag">page <b>${c.page}</b></span><span class="tag">section <b>${esc(c.section)}</b></span><span class="tag">clause <b>${c.clause ? esc(c.clause) : '<span class="empty">(없음)</span>'}</b></span><span class="tag">글자 수 <b>${c.chars}</b></span></div><pre>${esc(c.text)}</pre></div>`).join('') + '</div></section>').join('');
$('grid').innerHTML = src + cols;
</script></body></html>
"""


def main():
    print("[0] Docling 파싱")
    parse_pages("--reparse" in sys.argv)
    print(f"[1~3] {COMPARE_PAGE}쪽 청킹 비교")
    for m in build_html():
        print(f"  {m['name']}: {m['count']}개, 평균 {m['avg']}자 (최소 {m['min']}, 최대 {m['max']})")
    print("[4] 36~45쪽 chunks.jsonl")
    rows = build_jsonl()
    empty = sum(1 for r in rows if not r["clause"])
    print(f"  {len(rows)}개 청크, clause 비어 있음 {empty}개")
    print("저장: chunk_compare.html, chunks.jsonl, md\\p036~p045.md")


if __name__ == "__main__":
    main()
