"""run14: 인용 위치를 대회 baseline 파서(pymupdf4llm) 원문에서 다시 잘라 칸에 넣는다 (API 호출 없음).

근거: run11·12·13에서 순위를 바꿔도 Hit@5가 0.944로 고정 → 같은 14문항은 정답 글자가 우리 passage(Docling)에 아예 없다.
대회 baseline이 pymupdf4llm으로 파싱하므로 정답 근거도 그 텍스트에서 나왔을 가능성이 크다.
인용1·인용2와 가장 비슷한 pymupdf4llm 청크(chunks_base.jsonl, reach_base.py가 만듦)에서 그 부분 창을 잘라
3위·5위 칸(run13의 사본 칸 자리)에 넣는다. 기호·겹친 공백은 make_run_dense.clean으로 정리.

실행: set CHUNKS=chunks_v3 & set OVERRIDE=chunks_v3_n50:5 & .\\venv\\Scripts\\python.exe contest\\base_view.py contest run14
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QK", "12")
import quote_multi as qm  # noqa: E402
import quote_stitch as qs  # noqa: E402
from alt_copies import build  # noqa: E402
from make_run_dense import clean  # noqa: E402
from reach import bigrams, coverage  # noqa: E402

HERE = Path(__file__).resolve().parent
MAX = 500


def main():
    qs_all = qs.questions(qs.SET)
    R = qs.ranked(qs_all)
    qs_all = [q for q in qs_all if q["id"] in R]
    qc = json.load(open(qs.CACHE / f"{qs.SET}_quote_multi.json", encoding="utf-8"))
    base = [json.loads(l) for l in open(HERE / "chunks_base.jsonl", encoding="utf-8")]
    # 쪽 단위로 이어 붙인 pymupdf4llm 원문 (청크 경계에 걸린 근거도 잡도록), 정리 후
    pages = {}
    for b in base:
        pages.setdefault(b["page"], []).append(b["text"])
    RAW = os.environ.get("BASE_RAW", "1") == "1"   # 1: pymupdf4llm 원문 그대로(<br>, | 포함) — 정답이 이 텍스트라면 이 글자들도 2-gram에 들어간다
    ptext = {p: ("\n".join(v) if RAW else clean("\n".join(v))) for p, v in pages.items()}
    pnums = sorted(ptext)
    PB = {p: bigrams(ptext[p]) for p in pnums}
    new_info, A = 0, {}
    for q in qs_all:
        i = q["id"]
        g = qm.merged(R[i], [x for x in qc[i]["passes"] if x])
        A[i] = {}
        cur = [bigrams(t) for t, _ in build(R[i], g, ["qq", "b1", "qq", "qq", "qq"], {})]
        for slot, gk in (("a1", 0), ("a2", 1), ("a3", 2)):
            if len(g) <= gk:
                continue
            j, span, _ = g[gk]
            qt = R[i][j][1][span[0]:span[1]]
            qb = bigrams(qt)
            p = max(pnums, key=lambda p: coverage(qb, PB[p]))
            if coverage(qb, PB[p]) < 0.5:
                continue
            loc = qs.locate(qt, ptext[p])
            if not loc:
                continue
            w = qs.window(ptext[p], loc, MAX)   # <br> 등으로 길어지므로 창 하나에 500자
            new = max(coverage(bigrams(w[:250] if False else w), c) for c in cur) < 0.7
            A[i][slot] = [(w, R[i][j][2])] if new else []
            if slot == "a1" and new:
                new_info += 1
    print(f"인용1의 pymupdf4llm 창이 현재 5칸 어디에도 70% 이상 안 들어 있는 문항: {new_info}/{len(qs_all)}")
    if len(sys.argv) < 3:
        return
    run = sys.argv[2]
    # 새 글자가 있는 문항만: 2위 = 인용1의 pymupdf4llm 창, 4위 = 인용2의 창. 나머지는 run12 배치 그대로
    lay_new = json.loads(os.environ.get("ALT_LAYOUT", '["qq","a1","b1","a2","qq"]'))
    lay_old = ["qq", "b1", "qq", "qq", "qq"]
    results, n_used = [], 0
    for q in qs_all:
        i = q["id"]
        g = qm.merged(R[i], [x for x in qc[i]["passes"] if x])
        alt = {"a1": A[i].get("a1", []), "a2": A[i].get("a2", [])}
        lay = lay_new if (alt["a1"] or alt["a2"]) else lay_old
        n_used += lay is lay_new
        results.append({"id": i, "question": q["question"], "contexts": [t[:MAX] for t, _ in build(R[i], g, lay, alt)]})
    print(f"pymupdf4llm 칸을 넣은 문항 {n_used}")
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = {"run": run, "from": "run12 인용 캐시", "layout_new": lay_new, "layout_other": lay_old, "n_base_view": n_used,
           "base_view": "인용1·2와 가장 비슷한 pymupdf4llm 쪽 원문(<br>·| 그대로)에서 그 부분 500자 창. 현재 5칸 어디에도 70% 이상 안 들어 있을 때만. a1 = 인용1 창(2위), a2 = 인용2 창(4위)"}
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = len(results) == 250 and all(1 <= len(x["contexts"]) <= 5 and all(len(c) <= MAX for c in x["contexts"]) for x in results)
    print(f"{run}: 형식 {'통과' if ok else '실패'}")


if __name__ == "__main__":
    main()
