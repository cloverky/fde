"""chunks_v2 = chunks_v1 + 표가 있는 쪽의 'PDF 원문 순서' 청크

이유: 표는 Docling(마크다운 표)과 PDF 원문(칸 순서)의 글자 순서가 달라, 원문 기준 정답 근거와 2-gram이 어긋난다.
방법: Docling md에 표('|'로 시작하는 줄)가 있는 쪽마다 PDF 원문(꼬리말 제외)을 500자 창, 150자 겹침으로 잘라 추가한다.
     소속(label)은 PDF 목차, 조항(clause)은 같은 쪽 Docling 청크의 조항을 빌린다. src="raw" 로 구분.

실행: .\\venv\\Scripts\\python.exe contest\\build_chunks_v2.py
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import build_chunks as bc  # noqa: E402

WIN, OVERLAP = 500, 150


def raw_page(p):
    h = p.rect.height
    t = "".join(b[4] for b in p.get_text("blocks") if b[1] < h * 0.95)
    return re.sub(r"[ \t]*\n[ \t]*", "\n", re.sub(r"[ \t]+", " ", t)).strip()


def windows(t):
    out, s = [], 0
    while s < len(t):
        e = min(len(t), s + WIN)
        if e < len(t):   # 줄 경계에서 끊기
            cut = t.rfind("\n", s + WIN // 2, e)
            e = cut if cut > 0 else e
        out.append(t[s:e].strip())
        if e >= len(t):
            break
        s = max(e - OVERLAP, s + 1)
    return [w for w in out if len(w) >= 50]


def main():
    v1 = [json.loads(l) for l in open(HERE / "chunks_v1.jsonl", encoding="utf-8")]
    toc = bc.load_toc()
    clause_of = {}
    for c in v1:
        clause_of.setdefault(c["page"], c["clause"])
    doc = pymupdf.open(HERE.parent / "policy.pdf")
    extra, pages = [], []
    for p in range(11, 295):
        md = bc.clean((bc.MD / f"p{p:03d}.md").read_text(encoding="utf-8"))
        if bc.is_toc_page(md) or not re.search(r"^\|", md, re.M):
            continue
        label = bc.label_of(toc, p)
        if not label:
            continue
        pages.append(p)
        for w in windows(raw_page(doc[p - 1])):
            head = f"{label} | {clause_of.get(p, '')}".strip(" |")
            extra.append({"chunk_id": "", "page": p, "label": label, "clause": clause_of.get(p, ""), "text": w,
                          "embed_text": f"{head}\n{w}", "src": "raw"})
    allc = [{**c, "src": "docling"} for c in v1] + extra
    for i, c in enumerate(allc):
        c["chunk_id"] = f"c{i:05d}"
    with open(HERE / "chunks_v2.jsonl", "w", encoding="utf-8") as fh:
        for c in allc:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"표 있는 쪽 {len(pages)}개 -> 원문 청크 {len(extra)}개 추가, 전체 {len(allc)}개")


if __name__ == "__main__":
    main()
