"""전체 약관 md -> 대회용 청크 (chunks_v1.jsonl)

규칙(체크리스트 PART 1 반영)
  1. 목차 쪽·빈 쪽·간지 제거 (특약 맨 앞 '제n조 제목' 나열만 있는 쪽 포함)
  2. 문서를 쪽 순서대로 이어 붙여 '제n조' 줄에서 조 단위로 자름 (쪽을 넘어가는 조도 한 덩어리)
  3. 조가 500자를 넘으면 문단·줄 경계에서 500자 이하로 나눔 (겹침 없음, 표는 행 단위)
  4. 150자 미만 조각은 같은 조의 앞/뒤 조각과 합침 (대회: 150자 미만 청크는 불리)
  5. 메타데이터: 소속(관/특약/부표/별첨, PDF 목차), 조항, 쪽
제출용 text는 원문 그대로. embed_text(임베딩·BM25용)에만 '소속 | 조항' 머리말을 붙인다.

실행: .\\venv\\Scripts\\python.exe contest\\build_chunks.py
"""
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "md"
OUT = HERE / "chunks_v1.jsonl"
sys.stdout.reconfigure(encoding="utf-8")

MAX_LEN, MIN_LEN = 500, 150
ARTICLE = re.compile(r"^(?:#{1,6}\s*|[-*]\s+)?(제\s?\d+\s?조(?:의\s?\d+)?)\s*(.*)$")
TOC_LINE = re.compile(r"^(?:#{1,6}\s*제\d+관.*|[-*\s]*제\s?\d+\s?조(?:의\s?\d+)?\s.{0,50})$")


def load_toc():
    import pymupdf
    toc = [(p, t) for lv, t, p in pymupdf.open(HERE.parent / "policy.pdf").get_toc() if lv == 2]
    return sorted(toc)


def label_of(toc, page):
    cur = ""
    for p, t in toc:
        if p <= page:
            cur = t
    return cur


def clean(md):
    return html.unescape(re.sub(r"<!--.*?-->", "", md)).strip()


def is_toc_page(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return True
    hit = sum(bool(TOC_LINE.match(l)) for l in lines)
    return hit / len(lines) >= 0.6 and not any(len(l) > 70 for l in lines)


def split_long(text):
    """500자 이하 조각으로. 줄 경계에서 모으고, 한 줄이 500자를 넘으면 문장/공백 경계에서 자른다."""
    pieces, cur = [], ""
    for line in text.split("\n"):
        while len(line) > MAX_LEN:
            cut = max(line.rfind(". ", 0, MAX_LEN), line.rfind(" ", 0, MAX_LEN))
            cut = cut + 1 if cut > MAX_LEN // 3 else MAX_LEN
            head, line = line[:cut].rstrip(), line[cut:].lstrip()
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(head)
        add = line if not cur else cur + "\n" + line
        if len(add) > MAX_LEN:
            pieces.append(cur)
            cur = line
        else:
            cur = add
    if cur.strip():
        pieces.append(cur)
    return [p.strip() for p in pieces if p.strip()]


def merge_small(pieces):
    out = []
    for p in pieces:
        if out and (len(out[-1]) < MIN_LEN or len(p) < MIN_LEN) and len(out[-1]) + 1 + len(p) <= MAX_LEN:
            out[-1] = out[-1] + "\n" + p
        else:
            out.append(p)
    return out


def main():
    toc = load_toc()
    units, dropped = [], []   # unit = 한 조(또는 조 밖 본문) {label, clause, lines:[(page,line)]}
    cur = None
    for p in range(1, 295):
        text = clean((MD / f"p{p:03d}.md").read_text(encoding="utf-8"))
        if is_toc_page(text):
            dropped.append(p)
            continue
        label = label_of(toc, p)
        for line in text.splitlines():
            if not line.strip():
                if cur:
                    cur["lines"].append((p, ""))
                continue
            m = ARTICLE.match(line.strip())
            # 조 제목 줄: 마크다운 제목이거나, 짧고 문장으로 끝나지 않는 줄 (본문 속 '제3조에 따라…'와 구분)
            new_art = bool(m) and (line.lstrip().startswith("#") or (
                len(m.group(2)) <= 40 and not m.group(2).rstrip().endswith((".", "다", ",", "고", "며"))))
            if cur is None or label != cur["label"] or (m and new_art):
                cur = {"label": label, "clause": (m.group(1).replace(" ", "") + " " + m.group(2).strip()).strip() if m else (cur["clause"] if cur and label == cur["label"] else ""), "lines": []}
                units.append(cur)
            cur["lines"].append((p, line.rstrip()))
    units = [u for u in units if u["label"]]   # 1~10쪽(표지·전체 목차)은 PDF 목차 소속이 없음 -> 제외
    chunks = []
    for u in units:
        body = "\n".join(l for _, l in u["lines"]).strip()
        first_page = next((pg for pg, l in u["lines"] if l.strip()), None)
        if not body or first_page is None:
            continue
        for piece in merge_small(split_long(re.sub(r"\n{3,}", "\n\n", body))):
            head = f"{u['label']} | {u['clause']}".strip(" |")
            chunks.append({"chunk_id": f"c{len(chunks):05d}", "page": first_page, "label": u["label"], "clause": u["clause"],
                           "text": piece, "embed_text": f"{head}\n{piece}"})
    # 조를 넘어서도 합치기: 150자 미만 청크(짧은 조, 관 제목만 있는 조각)는 같은 소속의 다음(없으면 앞) 청크와 합친다
    merged = []
    i = 0
    while i < len(chunks):
        c = chunks[i]
        nxt = chunks[i + 1] if i + 1 < len(chunks) else None
        if len(c["text"]) < MIN_LEN and nxt and nxt["label"] == c["label"] and len(c["text"]) + 1 + len(nxt["text"]) <= MAX_LEN:
            nxt["text"] = c["text"] + "\n" + nxt["text"]
            nxt["page"] = c["page"]
            if c["clause"] and c["clause"] != nxt["clause"]:
                nxt["clause"] = f"{c['clause']} / {nxt['clause']}" if nxt["clause"] else c["clause"]
        elif len(c["text"]) < MIN_LEN and merged and merged[-1]["label"] == c["label"] and len(merged[-1]["text"]) + 1 + len(c["text"]) <= MAX_LEN:
            merged[-1]["text"] += "\n" + c["text"]
        else:
            merged.append(c)
        i += 1
    chunks = merged
    for n, c in enumerate(chunks):
        c["chunk_id"] = f"c{n:05d}"
        c["embed_text"] = f"{c['label']} | {c['clause']}".strip(" |") + "\n" + c["text"]
    with open(OUT, "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    lens = sorted(len(c["text"]) for c in chunks)
    print(f"제거한 쪽 {len(dropped)}개: {dropped}")
    print(f"청크 {len(chunks)}개 | 길이 최소 {lens[0]} / 중앙값 {lens[len(lens)//2]} / 최대 {lens[-1]}")
    print(f"150자 미만 {sum(l < MIN_LEN for l in lens)}개, 500자 초과 {sum(l > MAX_LEN for l in lens)}개, 조항 없음 {sum(not c['clause'] for c in chunks)}개")


if __name__ == "__main__":
    main()
