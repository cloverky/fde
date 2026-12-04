"""run8: run7(캐시된 LLM 3회 순위 + 중복 제거 + 500자 확장)에서, Top-5에 '표' 청크가 있으면
바로 다음 칸에 같은 위치의 PDF 원문 500자 창을 끼워 넣는다 (Docling 표 순서 / PDF 원문 순서 둘 다 제시).

이유: 대회는 passage 하나가 정답 근거 bigram의 70%를 담아야 맞힌다. Docling은 표를 행 순서로, PDF 원문(pymupdf)은 블록 순서로
읽어서, 정답 근거가 원문 순서면 표 passage가 70%를 못 넘는다 (reach.py: 원문 문장 742개 중 못 맞히는 4~5%가 대부분 표).
정답이 어느 순서로 만들어졌는지 모르니 둘 다 넣는다. 대가: 그 아래 순위가 한 칸씩 밀린다.

원문 창 고르기: 청크의 시작~끝 쪽(+다음 쪽) 원문을 500자 창으로 50자씩 밀며, 청크 내용 bigram을 가장 많이 담는 창.
Docling passage와 이미 80% 넘게 겹치면(표 순서 차이가 작으면) 끼워 넣지 않는다.

실행: set CHUNKS=chunks_v3 & .\\venv\\Scripts\\python.exe contest\\make_run_hedge.py run8
"""
import json
import os
import re
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("CHUNKS", "chunks_v3")
from cache_scores import CACHE, CHUNKS, questions  # noqa: E402
from dedup import dedup  # noqa: E402
from expand_passages import expand  # noqa: E402
from fuse import llm_score, rank  # noqa: E402
from reach import bigrams, coverage  # noqa: E402

PASSES, WIN, STEP, SAME = 3, 500, 50, 0.8
MD = HERE / "md"


def raw_page_texts():
    doc = pymupdf.open(HERE.parent / "policy.pdf")
    out = {}
    for i, p in enumerate(doc, 1):
        h = p.rect.height
        t = "".join(b[4] for b in p.get_text("blocks") if b[1] < h * 0.95).replace("\x01", " ")
        out[i] = re.sub(r"[ \t]*\n[ \t]*", "\n", re.sub(r"[ \t]+", " ", t)).strip()
    return out


def is_table(text):
    return sum(1 for l in text.split("\n") if l.lstrip().startswith("|")) >= 2


def locate_pages(c, md_norm):
    """청크의 실제 쪽 범위. 청크의 page 값은 병합 때문에 틀릴 수 있어(예: 장해분류표 청크가 모두 265쪽),
    청크 앞·뒤 25글자를 전체 쪽 Docling 텍스트에서 찾는다. 못 찾으면 page 값을 쓴다."""
    from reach import norm
    t = norm(c["text"])
    head, tail = t[:25], t[-25:]
    hs = [p for p in range(1, 295) if head in md_norm[p]]
    ts = [p for p in range(1, 295) if tail in md_norm[p]]
    p0 = min(hs, key=lambda p: abs(p - c["page"])) if hs else c["page"]
    later = [p for p in ts if p >= p0]
    p1 = min(later) if later else p0
    return p0, min(p1 + 1, 294) if p1 - p0 <= 3 else p0 + 1


def best_window(c, raw, md_norm):
    p0, p1 = locate_pages(c, md_norm)
    t = "\n".join(raw[p] for p in range(p0, p1 + 1))
    cb = bigrams(c["text"])
    best, bs = "", -1
    for s in range(0, max(1, len(t) - WIN // 2), STEP):
        w = t[s:s + WIN]
        v = coverage(cb, bigrams(w))
        if v > bs:
            best, bs = w, v
    return best.strip(), bs


def main():
    from reach import norm
    run = sys.argv[1]
    chunks = [json.loads(l) for l in open(HERE / f"{CHUNKS}.jsonl", encoding="utf-8")]
    pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cache = json.load(open(CACHE / "contest_llm.json", encoding="utf-8"))
    raw = raw_page_texts()
    md_norm = {p: norm((MD / f"p{p:03d}.md").read_text(encoding="utf-8")) for p in range(1, 295)}
    results, n_q, n_ins, ins_rank = [], 0, 0, []
    for q in questions("contest"):
        rec = cache[q["id"]]
        order = rank(rec, llm_score(rec, PASSES), k=len(rec["cand"]) + 50)
        top = dedup(order, lambda c: chunks[pos[c]]["text"])
        ctx, touched = [], False
        for cid in top:
            c = chunks[pos[cid]]
            dp = expand(pos[cid], chunks)
            ctx.append(dp)
            if is_table(c["text"]) and len(ctx) < 5:
                w, _ = best_window(c, raw, md_norm)
                if w and coverage(bigrams(w), bigrams(dp)) < SAME:
                    ctx.append(w)
                    n_ins += 1
                    ins_rank.append(len(ctx))
                    touched = True
            if len(ctx) >= 5:
                break
        n_q += touched
        results.append({"id": q["id"], "question": q["question"], "contexts": ctx[:5]})
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = {"run": run, "from": "run7", "chunks": f"{CHUNKS}.jsonl", "llm_model": "claude-haiku-5-5", "llm_passes": PASSES,
           "hedge": "Top-5의 표 청크 바로 뒤에 같은 위치 PDF 원문(pymupdf blocks, 꼬리말 제외) 500자 창 삽입 (Docling passage와 bigram 80% 이상 겹치면 생략)"}
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = len(results) == 250 and all(1 <= len(r["contexts"]) <= 5 and all(len(x) <= 500 for x in r["contexts"]) for r in results)
    from collections import Counter
    print(f"{run}: 원문 창 삽입 {n_ins}개 / 영향 질문 {n_q}개, 삽입 순위 분포 {sorted(Counter(ins_rank).items())} | 형식 {'통과' if ok else '실패'} {len(body.encode()) / 1024:.0f}KB")


if __name__ == "__main__":
    main()
