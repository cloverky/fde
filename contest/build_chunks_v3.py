"""chunks_v3 = chunks_v1 + 3~5쪽 '고객 권리 안내문' 청크

이유: v1은 PDF 목차에 소속이 없는 1~10쪽을 모두 버렸는데, 3~5쪽은 표지·목차가 아니라
     신용정보 열람·정정·삭제, 동의 철회 같은 실제 내용이다 (쪽별 2-gram 대조로 확인한, 청크에 빠진 유일한 내용 쪽).
방법: 3~5쪽 Docling md를 이어 붙여 v1과 같은 규칙(500자 이하, 줄 경계, 150자 미만 병합)으로 자르고,
     기존 청크 번호가 바뀌지 않게 맨 뒤에 붙인다. 조항(clause)은 조각 앞쪽의 가장 가까운 '##' 제목.

실행: .\\venv\\Scripts\\python.exe contest\\build_chunks_v3.py
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import build_chunks as bc  # noqa: E402

PAGES, LABEL = (3, 4, 5), "고객 권리 안내문"


def main():
    v1 = [json.loads(l) for l in open(HERE / "chunks_v1.jsonl", encoding="utf-8")]
    lines = []   # (page, line)
    for p in PAGES:
        for l in bc.clean((bc.MD / f"p{p:03d}.md").read_text(encoding="utf-8")).split("\n"):
            if l.strip() and not l.strip().startswith(f"## {LABEL}"):
                lines.append((p, l))
    text = "\n".join(l for _, l in lines)
    pieces = bc.merge_small(bc.split_long(text))
    extra, cursor = [], 0
    for piece in pieces:
        first = piece.split("\n")[0]
        start = text.find(first, cursor)
        cursor = max(cursor, start)
        before = text[:start + len(first)]
        heads = re.findall(r"^##\s*(.+)$", before, re.M)
        page = lines[before.count("\n")][0] if before.count("\n") < len(lines) else PAGES[-1]
        clause = heads[-1].strip() if heads else ""
        extra.append({"chunk_id": f"c{len(v1) + len(extra):05d}", "page": page, "label": LABEL, "clause": clause,
                      "text": piece, "embed_text": f"{LABEL} | {clause}\n{piece}"})
    with open(HERE / "chunks_v3.jsonl", "w", encoding="utf-8") as fh:
        for c in v1 + extra:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"v1 {len(v1)}개 + 고객 권리 안내문 {len(extra)}개 = {len(v1) + len(extra)}개")
    for c in extra:
        print(f"  {c['chunk_id']} p{c['page']} {len(c['text'])}자 | {c['clause'][:40]}")


if __name__ == "__main__":
    main()
