"""run12: 근거 인용을 여러 번 받아 합치고, 5칸 전부를 인용 창으로 채운다.

run11에서 확인: 1위 칸을 250자 인용 창 2개로 나눠도 Hit@1이 올랐다 → 정답 근거는 짧은 문장.
그래서 passage 하나에 근거 후보 2개씩 담아 5칸에 후보를 최대 10개까지 넣는다.

1) 기존 순위 상위 K(12)개 passage를 Haiku 5.5에 보여 주고 근거 문장 인용을 최대 5개 받는다.
   후보 순서를 섞어 P(3)번 반복. 같은 곳을 가리키는 인용끼리 묶고 1/순위 합으로 정렬.
2) 칸 구성(SLOTS): 인용 창 2개씩 이어 붙인 passage들 + 기존 1위 passage 통째(안전망).
3) v2 자체 평가셋(정답 근거 있음)으로 대회 채점식 비교 후 대회용 생성.

실행: .\\venv\\Scripts\\python.exe contest\\quote_multi.py v2
      set CHUNKS=chunks_v3 & set OVERRIDE=chunks_v3_n50:5 & .\\venv\\Scripts\\python.exe contest\\quote_multi.py contest run12
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("QK", "12")
import quote_stitch as qs  # noqa: E402  (SET·CHUNKS는 quote_stitch가 argv로 정함)
from reach import bigrams, coverage  # noqa: E402

HERE = Path(__file__).resolve().parent
SET, P, MAX = qs.SET, int(os.environ.get("QPASSES", "3")), 500
SYSTEM = qs.SYSTEM.replace("최대 3개", "최대 5개")


def ask(q, passages, perm):
    shown = [passages[j] for j in perm]
    body = "\n\n".join(f"[{i}]\n{t}" for i, t in enumerate(shown, 1))
    r = qs.client().messages.create(
        model=qs.MODEL, max_tokens=4096, system=SYSTEM,
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": qs.SCHEMA}},
        messages=[{"role": "user", "content": f"질문: {q}\n\n후보 passage:\n\n{body}"}])
    try:
        out = json.loads(next(b.text for b in r.content if b.type == "text"))["quotes"]
    except Exception:
        out = []
    for d in out:   # 보여 준 번호 -> 원래 후보 번호
        c = d.get("cand", 0)
        d["cand"] = perm[c - 1] + 1 if isinstance(c, int) and 1 <= c <= len(perm) else 0
    return out, [r.usage.input_tokens, r.usage.output_tokens]


def merged(cands, passes):
    """여러 번의 인용을 위치로 묶어 (점수순) [(cand_idx, span, score)]"""
    groups = []   # [cand, span, score, bigram]
    for quotes in passes:
        for r, d in enumerate(quotes, 1):
            j = d.get("cand", 0) - 1
            if not (0 <= j < len(cands)):
                continue
            span = qs.locate(d.get("quote", ""), cands[j][1])
            if not span:
                continue
            bg = bigrams(cands[j][1][span[0]:span[1]])
            for g in groups:
                if coverage(bg, g[3]) >= 0.6 or coverage(g[3], bg) >= 0.6:
                    g[2] += 1 / r
                    break
            else:
                groups.append([j, span, 1 / r, bg])
    groups.sort(key=lambda g: -g[2])
    return [(g[0], g[1], g[2]) for g in groups]


def build(cands, groups, layout):
    """layout 예: ["qq", "qq", "b1", "qq", "qq"]  qq = 다음 인용 창 2개(각 250자), b1 = 기존 1위 passage"""
    gi, out, used = 0, [], []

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
    base_i = 0
    for slot in layout:
        if slot == "b1" or gi >= len(groups):
            while base_i < len(cands) and any(coverage(bigrams(cands[base_i][1]), u) >= 0.95 for u in used if False):
                base_i += 1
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
    return out[:5]


def main():
    qs_all = qs.questions(SET)
    R = qs.ranked(qs_all)
    qs_all = [q for q in qs_all if q["id"] in R]
    qp = qs.CACHE / f"{SET}_quote_multi.json"
    qc = json.load(open(qp, encoding="utf-8")) if qp.exists() else {}
    jobs = [(q, p) for q in qs_all for p in range(P) if len(qc.get(q["id"], {}).get("passes", [])) <= p]
    print(f"[quote x{P}] {SET}: 호출 {len(jobs)}개", flush=True)

    def work(job):
        q, p = job
        n = len(R[q["id"]])
        perm = list(range(n))
        if p > 0:
            random.Random(f"{q['id']}|{p}").shuffle(perm)
        return q["id"], p, ask(q["question"], [t for _, t, _ in R[q["id"]]], perm)
    with ThreadPoolExecutor(12) as ex:
        for k, (i, p, (quotes, tok)) in enumerate(ex.map(work, jobs), 1):
            rec = qc.setdefault(i, {"passes": [], "tokens": [0, 0], "cand": [c for c, _, _ in R[i]]})
            while len(rec["passes"]) <= p:
                rec["passes"].append(None)
            rec["passes"][p] = quotes
            rec["tokens"] = [rec["tokens"][0] + tok[0], rec["tokens"][1] + tok[1]]
            if k % 50 == 0:
                json.dump(qc, open(qp, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"  {k}/{len(jobs)}", flush=True)
    json.dump(qc, open(qp, "w", encoding="utf-8"), ensure_ascii=False)

    layouts = {
        "run11식(1칸 인용, 나머지 기존)": ["qq", "b1", "b1", "b1", "b1"],
        "인용 4칸 + 기존1위": ["qq", "qq", "qq", "qq", "b1"],
        "인용 2칸 + 기존1위 + 인용 2칸": ["qq", "qq", "b1", "qq", "qq"],
        "인용 1칸 + 기존1위 + 인용 3칸": ["qq", "b1", "qq", "qq", "qq"],
        "인용 5칸": ["qq", "qq", "qq", "qq", "qq"],
    }
    if SET == "v2":
        items = {q["id"]: q for q in qs_all}

        def hit(it, t, lab):
            if it["gold_label"] and lab != it["gold_label"]:
                return False
            return coverage(bigrams(it["evidence"]), bigrams(t)) >= 0.7
        for npass in (1, P):
            for name, lay in layouts.items():
                rr = []
                for i, it in items.items():
                    res = build(R[i], merged(R[i], [x for x in qc[i]["passes"][:npass] if x]), lay)
                    rr.append(next((k for k, (t, l) in enumerate(res, 1) if hit(it, t, l)), None))
                n = len(rr)
                print(f"  {npass}회 {name:26} MRR@5 {sum(1 / r for r in rr if r) / n:.4f}  Hit@1 {sum(r == 1 for r in rr) / n:.3f}  Hit@5 {sum(r is not None for r in rr) / n:.3f}")
        return
    run, lay = sys.argv[2], json.loads(os.environ.get("LAYOUT", '["qq", "qq", "b1", "qq", "qq"]'))
    results = []
    for q in qs_all:
        res = build(R[q["id"]], merged(R[q["id"]], [x for x in qc[q["id"]]["passes"] if x]), lay)
        results.append({"id": q["id"], "question": q["question"], "contexts": [t[:MAX] for t, _ in res]})
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    tok = [sum(v["tokens"][0] for v in qc.values()), sum(v["tokens"][1] for v in qc.values())]
    cfg = {"run": run, "from": "run10 순위·passage", "llm_model": qs.MODEL,
           "quote": f"상위 {qs.K}개 passage에서 근거 인용 최대 5개 × {P}번(후보 순서 섞음), 같은 위치끼리 묶어 1/순위 합",
           "layout": lay, "layout_note": "qq = 인용 창 250자 + 다음 인용 창으로 500자, b1 = 기존 순위 passage 통째",
           "override": qs.OVERRIDE, "tokens_in": tok[0], "tokens_out": tok[1]}
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = len(results) == 250 and all(1 <= len(r["contexts"]) <= 5 and all(len(c) <= MAX for c in r["contexts"]) for r in results)
    print(f"{run}: 형식 {'통과' if ok else '실패'} {len(body.encode()) / 1024:.0f}KB, 토큰 입력 {tok[0]:,} 출력 {tok[1]:,}")


if __name__ == "__main__":
    main()
