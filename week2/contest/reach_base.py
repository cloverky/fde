"""가설 검사 (API 없음): 정답 근거가 대회 baseline 방식(pymupdf4llm 쪽 단위 + 500자/100자 겹침) 청크로 만들어졌다면,
우리 passage(Docling 조 단위 + 500자 확장)가 그 청크의 2-gram 70%를 담을 수 있나?

baseline 청크 하나하나를 '정답'이라 치고, 우리 passage 전체 중 최고 coverage를 센다.
실행: .\\venv\\Scripts\\python.exe contest\\reach_base.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from expand_passages import expand  # noqa: E402
from reach import bigrams, coverage  # noqa: E402

BASE = HERE / "chunks_base.jsonl"


def build_base():
    import pymupdf4llm
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    pages = pymupdf4llm.to_markdown(str(HERE.parent / "policy.pdf"), page_chunks=True, use_ocr=False)
    sp = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    out = []
    for no, p in enumerate(pages, 1):
        for piece in sp.split_text(p["text"]):
            if piece.strip():
                out.append({"chunk_id": f"b{len(out):05d}", "page": no, "text": piece})
    with open(BASE, "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out


def main():
    base = [json.loads(l) for l in open(BASE, encoding="utf-8")] if BASE.exists() else build_base()
    chunks = [json.loads(l) for l in open(HERE / "chunks_v3.jsonl", encoding="utf-8")]
    ours = [bigrams(expand(i, chunks)) for i in range(len(chunks))]
    from reach import norm
    rows = []
    for b in base:
        if len(norm(b["text"])) < 30:
            continue
        g = bigrams(b["text"])
        best = max(coverage(g, o) for o in ours)
        rows.append((best, b["page"], b["chunk_id"]))
    n = len(rows)
    print(f"baseline 청크 {len(base)}개 (30자 이상 {n}개)")
    for t in (0.5, 0.7, 0.9):
        k = sum(1 for r in rows if r[0] < t)
        print(f"  우리 passage 최고 coverage < {t}: {k} ({k / n:.1%})")
    json.dump(sorted(rows), open(HERE / "reach_base_miss.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
