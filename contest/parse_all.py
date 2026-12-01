"""policy.pdf 전체 294쪽을 Docling(CPU, OCR/VLM 없음)으로 파싱 -> contest/md/pNNN.md
eval2에서 이미 파싱한 100쪽은 재사용하고(같은 설정), 없는 쪽만 파싱한다. 중단돼도 이어서 실행된다.
실행: .\venv\Scripts\python.exe contest\parse_all.py
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "policy.pdf"
MD = HERE / "md"
sys.stdout.reconfigure(encoding="utf-8")


def main():
    import pymupdf
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    total = pymupdf.open(PDF).page_count
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    MD.mkdir(exist_ok=True)
    todo = [p for p in range(1, total + 1) if not (MD / f"p{p:03d}.md").exists()]
    print(f"전체 {total}쪽, 새로 파싱 {len(todo)}쪽", flush=True)
    t0, failed = time.time(), []
    for i, p in enumerate(todo, 1):
        try:
            (MD / f"p{p:03d}.md").write_text(conv.convert(str(PDF), page_range=(p, p)).document.export_to_markdown(), encoding="utf-8")
        except Exception as e:
            failed.append((p, f"{type(e).__name__}: {e}"[:100]))
        if i % 10 == 0:
            print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}초)", flush=True)
    print(f"끝: md {len(list(MD.glob('p*.md')))}개, 실패 {len(failed)}건 {failed}", flush=True)


if __name__ == "__main__":
    main()
