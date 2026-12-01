"""policy.pdf에서 100쪽을 랜덤(seed 고정)으로 뽑아 Docling으로 파싱 -> eval2/md/pNNN.md

기존 파서 설정 그대로: Docling 기본 파이프라인, CPU, OCR·VLM 없음.
실행: .\\venv\\Scripts\\python.exe eval2\\parse_pages.py
"""
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PDF = ROOT / "policy.pdf"
MD_DIR = HERE / "md"
SEED, N = 2026, 100

sys.stdout.reconfigure(encoding="utf-8")


def main():
    import pymupdf

    total = pymupdf.open(PDF).page_count
    pages = sorted(random.Random(SEED).sample(range(1, total + 1), N))
    (HERE / "pages.json").write_text(json.dumps({"seed": SEED, "total_pages": total, "pages": pages}), encoding="utf-8")
    print(f"전체 {total}쪽 중 {N}쪽 선택 (seed {SEED}): {pages}", flush=True)

    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    MD_DIR.mkdir(exist_ok=True)
    t0, failed = time.time(), []
    for i, p in enumerate(pages, 1):
        out = MD_DIR / f"p{p:03d}.md"
        if out.exists():
            continue
        try:
            out.write_text(conv.convert(str(PDF), page_range=(p, p)).document.export_to_markdown(), encoding="utf-8")
        except Exception as e:
            failed.append((p, f"{type(e).__name__}: {e}"[:120]))
        if i % 10 == 0:
            print(f"  {i}/{N}쪽 완료 ({time.time() - t0:.0f}초)", flush=True)
    print(f"끝: {len(list(MD_DIR.glob('p*.md')))}개 저장, 실패 {len(failed)}건 {failed}", flush=True)


if __name__ == "__main__":
    main()
