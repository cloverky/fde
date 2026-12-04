"""run13: 1순위 근거의 '다른 위치 사본'을 칸에 넣는다 (API 호출 없음, 인용 캐시 재사용).

발견: 대회 문항 절반(127/249)은 1순위 인용과 2-gram 50% 이상 같은 글이 다른 소속(약관 요약서·가이드북·다른 특약·본문)에 있다.
정답은 질문을 만든 한 곳의 문장이라, 우리가 고른 사본과 표현이 조금만 달라도 70%를 못 넘는다.
그래서 인용1(·인용2)과 비슷한 글이 있는 다른 소속 청크에서 그 부분 창을 잘라 별도 칸에 넣는다.

칸 구성(ALT_LAYOUT): qq = 다음 인용 창 2개, b1 = 기존 1위 passage 통째, a1 = 인용1의 다른 위치 사본 창 2개, a2 = 인용2의 사본 창 2개
실행: .\\venv\\Scripts\\python.exe contest\\alt_copies.py v2
      set CHUNKS=chunks_v3 & set OVERRIDE=chunks_v3_n50:5 & .\\venv\\Scripts\\python.exe contest\\alt_copies.py contest run13
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QK", "12")
import quote_multi as qm  # noqa: E402
import quote_stitch as qs  # noqa: E402
from make_run_dense import expand_dense  # noqa: E402
from reach import bigrams, coverage  # noqa: E402

HERE = Path(__file__).resolve().parent
SET, MAX, SIM = qs.SET, 500, 0.5


def copies(quote_text, own_label, D, chunks, texts, exclude):
    """quote와 비슷한 글이 있는 다른 소속 청크들의 창 (비슷한 순)"""
    b = bigrams(quote_text)
    sc = sorted(((coverage(b, D[k]), k) for k in range(len(chunks)) if chunks[k]["label"] != own_label), reverse=True)
    out, labs = [], set()
    for v, k in sc:
        if v < SIM:
            break
        if chunks[k]["label"] in labs:
            continue
        span = qs.locate(quote_text, texts[k])
        if not span:
            continue
        w = qs.window(texts[k], span, 250)
        wb = bigrams(w)
        if any(coverage(wb, u) >= 0.8 for u in exclude):
            continue
        labs.add(chunks[k]["label"])
        out.append((w, chunks[k]["label"]))
    return out


def build(cands, groups, layout, alt):
    """qm.build와 같고, a1/a2 칸에 사본 창 2개씩"""
    gi, out, used, base_i = 0, [], [], 0

    def next_window(size):
        nonlocal gi
        while gi < len(groups):
            j, span, _ = groups[gi]
            gi += 1
            w = qs.window(cands[j][1], span, size)
            wb = bigrams(w)
            if any(coverage(wb, u) >= 0.8 for u in used):
                continue
            used.append(wb)
            return w, cands[j][2]
        return None, None
    for slot in layout:
        if slot in ("a1", "a2"):
            cs = [c for c in alt.get(slot, []) if not any(coverage(bigrams(c[0]), u) >= 0.8 for u in used)][:2]
            if cs:
                t = "\n".join(c[0] for c in cs)[:MAX]
                used.extend(bigrams(c[0]) for c in cs)
                out.append((t, cs[0][1]))
                continue
            slot = "qq"
        if slot == "b1" or gi >= len(groups):
            if base_i < len(cands):
                out.append((cands[base_i][1], cands[base_i][2]))
                used.append(bigrams(cands[base_i][1]))
                base_i += 1
            continue
        w1, l1 = next_window(250)
        if w1 is None:
            continue
        w2, _ = next_window(MAX - len(w1) - 1)
        out.append(((w1 + "\n" + w2) if w2 else w1, l1))
    while len(out) < 5 and base_i < len(cands):
        out.append((cands[base_i][1], cands[base_i][2]))
        base_i += 1
    return out[:5]


def main():
    qs_all = qs.questions(SET)
    R = qs.ranked(qs_all)
    qs_all = [q for q in qs_all if q["id"] in R]
    qc = json.load(open(qs.CACHE / f"{SET}_quote_multi.json", encoding="utf-8"))
    chunks = [json.loads(l) for l in open(HERE / f"{qs.CHUNKS}.jsonl", encoding="utf-8")]
    texts = [expand_dense(i, chunks) for i in range(len(chunks))]
    D = [bigrams(t) for t in texts]
    G, A = {}, {}
    for q in qs_all:
        i = q["id"]
        g = qm.merged(R[i], [x for x in qc[i]["passes"] if x])
        G[i] = g
        A[i] = {}
        named = qs.CHUNKS and __import__("retriever").Retriever.named_label(type("x", (), {"chunks": chunks, "ALIASES": __import__("retriever").Retriever.ALIASES})(), q["question"])
        for slot, gk in (("a1", 0), ("a2", 1)):
            if len(g) > gk:
                j, span, _ = g[gk]
                cs = copies(R[i][j][1][span[0]:span[1]], R[i][j][2], D, chunks, texts, [])
                if named:   # 특약 지정 질문은 그 특약 소속만 정답이므로 다른 소속 사본은 쓸모없다
                    cs = [c for c in cs if c[1] == named]
                A[i][slot] = cs
    layouts = {"run12": ["qq", "b1", "qq", "qq", "qq"],
               "사본 2위": ["qq", "a1", "b1", "qq", "a2"],
               "사본 3위": ["qq", "b1", "a1", "qq", "a2"],
               "사본 3위+4위": ["qq", "b1", "a1", "a2", "qq"]}
    if SET == "v2":
        items = {q["id"]: q for q in qs_all}

        def hit(it, t, lab):
            if it["gold_label"] and lab != it["gold_label"]:
                return False
            return coverage(bigrams(it["evidence"]), bigrams(t)) >= 0.7
        for name, lay in layouts.items():
            rr = [next((k for k, (t, l) in enumerate(build(R[i], G[i], lay, A[i]), 1) if hit(it, t, l)), None) for i, it in items.items()]
            n = len(rr)
            print(f"  {name:12} MRR@5 {sum(1 / x for x in rr if x) / n:.4f}  Hit@1 {sum(x == 1 for x in rr) / n:.3f}  Hit@5 {sum(x is not None for x in rr) / n:.3f}")
        print("  사본이 있는 문항:", sum(1 for i in items if A[i].get("a1")), "/", len(items))
        return
    run, lay = sys.argv[2], json.loads(os.environ.get("ALT_LAYOUT", '["qq","b1","a1","qq","a2"]'))
    results = [{"id": q["id"], "question": q["question"], "contexts": [t[:MAX] for t, _ in build(R[q["id"]], G[q["id"]], lay, A[q["id"]])]} for q in qs_all]
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = {"run": run, "from": "run12 인용 캐시", "layout": lay,
           "alt": f"인용1·2와 2-gram {SIM} 이상 같은 글이 있는 다른 소속 청크에서 해당 부분 250자 창, 소속별 1개, 칸마다 2개. 특약 지정 질문은 그 특약 소속만"}
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = len(results) == 250 and all(1 <= len(x["contexts"]) <= 5 and all(len(c) <= MAX for c in x["contexts"]) for x in results)
    print(f"{run}: 형식 {'통과' if ok else '실패'} | 사본 칸이 들어간 문항 {sum(1 for q in qs_all if A[q['id']].get('a1'))}")


if __name__ == "__main__":
    main()
