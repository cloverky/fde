"""policy.pdf에서 랜덤 10페이지(38·78쪽 포함)를 뽑아 3개 파서로 Markdown 변환하고 비교 HTML 하나로 저장한다.

실행: .\\venv\\Scripts\\python.exe pdf_parser_compare.py
파서: pymupdf4llm / Docling / MarkItDown  (CPU만, OCR·VLM 없음)
결과: pdf_parser_compare.html (페이지 이미지는 base64로 내장, 파일 하나로 열림)
"""
import base64
import io
import json
import random
import sys
import time
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "policy.pdf"
OUT = ROOT / "pdf_parser_compare.html"
SEED = 42
MUST = [38, 78]          # 반드시 포함할 쪽 (1부터 시작)
N_PAGES = 10
IMG_ZOOM = 1.6           # 페이지 이미지 해상도 (72dpi x 1.6)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def pick_pages(total):
    rnd = random.Random(SEED)
    pool = [p for p in range(1, total + 1) if p not in MUST]
    return sorted(MUST + rnd.sample(pool, N_PAGES - len(MUST)))


def page_png_b64(doc, pno):
    pix = doc[pno - 1].get_pixmap(matrix=pymupdf.Matrix(IMG_ZOOM, IMG_ZOOM))
    return base64.b64encode(pix.tobytes("jpg", jpg_quality=80)).decode()


def single_page_pdf(doc, pno):
    """MarkItDown은 쪽 단위 호출이 없어서 한 쪽짜리 PDF를 만들어 넘긴다."""
    sub = pymupdf.open()
    sub.insert_pdf(doc, from_page=pno - 1, to_page=pno - 1)
    data = sub.tobytes()
    sub.close()
    return data


def timed(fn):
    t0 = time.perf_counter()
    try:
        text = fn()
        err = ""
    except Exception as e:  # 한 파서가 실패해도 나머지는 계속
        text, err = "", f"{type(e).__name__}: {e}"
    return text, round((time.perf_counter() - t0) * 1000), err


def main():
    doc = pymupdf.open(PDF)
    pages = pick_pages(doc.page_count)
    print(f"전체 {doc.page_count}쪽, 선택: {pages}")

    # --- 파서 준비 (OCR/VLM 전부 끔) ---
    import pymupdf4llm
    from pymupdf4llm.ocr import OCRMode

    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()          # 기본 파이프라인(레이아웃+표 구조), VLM 아님
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    docling = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    from markitdown import MarkItDown
    mid = MarkItDown()

    parsers = {
        "pymupdf4llm": lambda p: pymupdf4llm.to_markdown(doc, pages=[p - 1], use_ocr=OCRMode.NEVER),
        "Docling": lambda p: docling.convert(str(PDF), page_range=(p, p)).document.export_to_markdown(),
        "MarkItDown": lambda p: mid.convert_stream(io.BytesIO(single_page_pdf(doc, p)), file_extension=".pdf").text_content,
    }

    # Docling은 첫 호출에 모델 로딩이 끼므로 한 번 예열하고 시간은 따로 기록한다.
    _, warm_ms, _ = timed(lambda: docling.convert(str(PDF), page_range=(pages[0], pages[0])))
    print(f"Docling 예열(모델 로딩 포함) {warm_ms}ms — 비교 시간에서 제외")

    data = {"pdf": PDF.name, "seed": SEED, "total_pages": doc.page_count,
            "docling_warmup_ms": warm_ms, "parsers": list(parsers), "pages": []}
    for p in pages:
        entry = {"page": p, "image": page_png_b64(doc, p), "results": {}}
        for name, fn in parsers.items():
            text, ms, err = timed(lambda fn=fn, p=p: fn(p))
            entry["results"][name] = {"markdown": text, "ms": ms, "chars": len(text), "error": err}
            print(f"  p{p:>3} {name:<12} {ms:>6}ms {len(text):>6}자 {err}")
        data["pages"].append(entry)

    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    print(f"저장: {OUT} ({OUT.stat().st_size / 1e6:.1f}MB)")

    # 요약
    print("\n파서별 평균 (선택 쪽 기준)")
    for name in parsers:
        rs = [e["results"][name] for e in data["pages"]]
        print(f"  {name:<12} 평균 {sum(r['ms'] for r in rs) / len(rs):.0f}ms, 평균 {sum(r['chars'] for r in rs) / len(rs):.0f}자")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PDF 파서 비교</title>
<style>
:root{--bg:#f6f7f9;--fg:#1d2430;--mut:#667085;--card:#fff;--line:#d9dee7;--acc:#2a6df4;--bad:#c0392b}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--mut:#98a2b3;--card:#1c2027;--line:#2e3540;--acc:#6ea0ff;--bad:#ff7a6b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header h1{font-size:16px;margin:0 8px 0 0}
button,input{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:5px 10px}
button{cursor:pointer}button:hover{border-color:var(--acc)}
input{width:70px;text-align:center}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{padding:2px 8px;font-size:12px;border-radius:99px}
.chip.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.meta{color:var(--mut);font-size:12px;margin-left:auto}
main{display:grid;grid-template-columns:minmax(260px,32%) 1fr;gap:12px;padding:12px 16px;align-items:start}
.pdf{position:sticky;top:64px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;max-height:calc(100vh - 80px);overflow:auto}
.pdf img{width:100%;display:block}
.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.col{background:var(--card);border:1px solid var(--line);border-radius:8px;min-width:0;display:flex;flex-direction:column}
.col h2{font-size:14px;margin:0;padding:8px 10px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.stat{font-weight:400;color:var(--mut);font-size:12px}
.col pre{margin:0;padding:10px;white-space:pre-wrap;word-break:break-word;font:12px/1.55 ui-monospace,Consolas,monospace;max-height:calc(100vh - 150px);overflow:auto}
.err{color:var(--bad)}
@media(max-width:1000px){main{grid-template-columns:1fr}.pdf{position:static;max-height:none}.cols{grid-template-columns:1fr}}
</style></head><body>
<header>
  <h1>PDF 파서 비교</h1>
  <button id="prev">◀ 이전</button>
  <input id="num" type="number" min="1" aria-label="페이지 번호">
  <button id="go">이동</button>
  <button id="next">다음 ▶</button>
  <div class="chips" id="chips"></div>
  <div class="meta" id="meta"></div>
</header>
<main>
  <div class="pdf"><img id="img" alt="원본 PDF 페이지"></div>
  <div class="cols" id="cols"></div>
</main>
<script id="d" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('d').textContent);
const pages = D.pages.map(p => p.page);
let idx = 0;
const $ = id => document.getElementById(id);
$('meta').textContent = `${D.pdf} · 전체 ${D.total_pages}쪽 · seed ${D.seed} · Docling 모델 로딩 ${D.docling_warmup_ms}ms(비교 제외)`;
$('chips').innerHTML = pages.map((p, i) => `<button class="chip" data-i="${i}">${p}</button>`).join('');
$('chips').onclick = e => { const i = e.target.dataset.i; if (i !== undefined) show(+i); };
function show(i) {
  idx = Math.max(0, Math.min(pages.length - 1, i));
  const p = D.pages[idx];
  $('num').value = p.page;
  $('img').src = 'data:image/jpeg;base64,' + p.image;
  document.querySelectorAll('.chip').forEach((c, k) => c.classList.toggle('on', k === idx));
  $('cols').innerHTML = D.parsers.map(n => {
    const r = p.results[n];
    const body = r.error ? `<span class="err"></span>` : '';
    return `<section class="col"><h2>${n}<span class="stat">${r.ms.toLocaleString()} ms · ${r.chars.toLocaleString()}자</span></h2><pre data-n="${n}"></pre></section>`;
  }).join('');
  D.parsers.forEach(n => {
    const r = p.results[n], el = document.querySelector(`pre[data-n="${n}"]`);
    if (r.error) { el.className = 'err'; el.textContent = '변환 실패: ' + r.error; }
    else el.textContent = r.markdown || '(빈 결과)';
  });
  history.replaceState(null, '', '#' + p.page);
}
function goPage() {
  const v = +$('num').value, i = pages.indexOf(v);
  if (i < 0) { alert(`이 파일에는 ${pages.join(', ')}쪽만 들어 있어요.`); return; }
  show(i);
}
$('prev').onclick = () => show(idx - 1);
$('next').onclick = () => show(idx + 1);
$('go').onclick = goPage;
$('num').onkeydown = e => { if (e.key === 'Enter') goPage(); };
document.onkeydown = e => { if (e.target.tagName === 'INPUT') return; if (e.key === 'ArrowLeft') show(idx - 1); if (e.key === 'ArrowRight') show(idx + 1); };
const h = pages.indexOf(+location.hash.slice(1));
show(h >= 0 ? h : 0);
</script></body></html>
"""

if __name__ == "__main__":
    main()
