"""캐시된 LLM 순위·bge 점수를 여러 방식으로 합쳐 자체 평가셋으로 채점 (API 호출 없음).

실행: .\\venv\\Scripts\\python.exe contest\\fuse.py v2      (bge 캐시가 있는 문항만 채점)
방식
  hybrid        Hybrid 후보 순서 그대로
  llm1          LLM 1회차만 (run3와 같은 방식)
  llmK          LLM K번 순위 합 (1/순위 합)
  bge           bge 점수 순
  fuse(λ)       LLM K번 합(평균) + λ × 1/bge순위
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from cache_scores import CACHE, questions  # noqa: E402
from local_eval import score  # noqa: E402


def llm_score(rec, passes):
    s = {}
    for o in rec["orders"][:passes]:
        for r, c in enumerate(o, 1):
            s[c] = s.get(c, 0) + 1 / r
    return {c: v / passes for c, v in s.items()}


def rank(rec, scores, k=5):
    base = {c: i for i, c in enumerate(rec["cand"])}
    pool = list(dict.fromkeys(rec["cand"] + list(scores)))
    return sorted(pool, key=lambda c: (-scores.get(c, 0), base.get(c, 99)))[:k]


def methods(rec, bge, passes):
    out = {"hybrid": rec["cand"][:5], "llm1": rank(rec, llm_score(rec, 1))}
    for p in range(2, passes + 1):
        out[f"llm{p}"] = rank(rec, llm_score(rec, p))
    if bge is not None:
        b_order = sorted(bge, key=lambda c: -bge[c])
        b_rr = {c: 1 / r for r, c in enumerate(b_order, 1)}
        out["bge"] = b_order[:5]
        for lam in (0.5, 1.0, 2.0):
            for p in (1, passes):
                ls = llm_score(rec, p)
                out[f"fuse llm{p}+bge λ={lam}"] = rank(rec, {c: ls.get(c, 0) + lam * b_rr.get(c, 0) for c in set(ls) | set(b_rr)})
    return out


def main():
    name = sys.argv[1]
    items = {q["id"]: q for q in questions(name)}
    llm = json.load(open(CACHE / f"{name}_llm.json", encoding="utf-8"))
    bge_p = CACHE / f"{name}_bge.json"
    bge = json.load(open(bge_p, encoding="utf-8")) if bge_p.exists() else {}
    ids = [i for i in items if i in llm and i in bge]
    passes = min(len(llm[i]["orders"]) for i in ids)
    chunks = {json.loads(l)["chunk_id"]: json.loads(l) for l in open(HERE / "chunks_v1.jsonl", encoding="utf-8")}
    per = {i: methods(llm[i], bge.get(i), passes) for i in ids}
    its = [items[i] for i in ids]
    print(f"{name}: {len(ids)}문항 (LLM {passes}번, bge 있음)")
    for m in per[ids[0]]:
        res = {i: [(chunks[c]["text"], chunks[c]["label"]) for c in per[i][m]] for i in ids}
        s, _ = score(its, res)
        a = s["all"]
        print(f"  {m:28} MRR@5 {a['mrr5']:.4f}  Hit@1 {a['hit1']:.3f}  Hit@5 {a['hit5']:.3f}")


if __name__ == "__main__":
    main()
