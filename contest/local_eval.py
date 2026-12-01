"""자체 평가셋(eval_set.json)을 대회 채점 방식으로 채점한다.

  정답 판정: 근거 문장의 글자 2-gram(공백 제거) 중 70% 이상이 passage 하나에 들어 있으면 정답.
            특약 지정 질문은 그 특약 소속 passage만 정답.
  지표: MRR@5(주), Hit@1, Hit@5. 전체와 질문 유형별.
  비교 대상: baseline(run0_baseline/chroma_db 그대로 조회) + 우리 청크(chunks_v1)의 Vector/BM25/Hybrid/Rerank

실행: .\\venv\\Scripts\\python.exe contest\\local_eval.py [청크파일 ...]   (기본 chunks_v1.jsonl)
결과: contest/local_eval_<청크이름>.json
"""
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from retriever import Retriever, _embedder  # noqa: E402

norm = lambda s: re.sub(r"\s+", "", s)


def bigrams(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def is_hit(item, passage, label):
    if item["gold_label"] and label != item["gold_label"]:
        return False
    ev = bigrams(item["evidence"])
    return len(ev & bigrams(passage)) / len(ev) >= 0.7


def score(items, results):
    """results[id] = [(text, label), ...] -> 지표 dict와 문항별 순위"""
    ranks = {}
    for it in items:
        ranks[it["id"]] = next((i for i, (t, lab) in enumerate(results[it["id"]], 1) if is_hit(it, t, lab)), None)

    def agg(ids):
        rs = [ranks[i] for i in ids]
        return {"n": len(rs), "mrr5": round(sum(1 / r for r in rs if r) / len(rs), 4),
                "hit1": round(sum(r == 1 for r in rs) / len(rs), 4), "hit5": round(sum(r is not None for r in rs) / len(rs), 4)}
    by_type = defaultdict(list)
    for it in items:
        by_type[it["type"]].append(it["id"])
    return {"all": agg([it["id"] for it in items]), "by_type": {t: agg(v) for t, v in by_type.items()}}, ranks


def baseline_results(items):
    import chromadb
    col = chromadb.PersistentClient(str(HERE / "run0_baseline" / "chroma_db")).get_collection("contest")
    qv = _embedder().encode(["query: " + it["question"] for it in items], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=qv, n_results=5)
    return {it["id"]: [(d, None) for d in docs] for it, docs in zip(items, res["documents"])}


def main():
    items = json.load(open(HERE / "eval_set.json", encoding="utf-8"))["items"]
    paths = sys.argv[1:] or [str(HERE / "chunks_v1.jsonl")]
    report = {}
    t = time.time()
    m, _ = score(items, baseline_results(items))
    report["baseline(pymupdf4llm 500/100, vector)"] = m
    print(f"baseline  MRR@5 {m['all']['mrr5']:.4f}  Hit@1 {m['all']['hit1']:.3f}  Hit@5 {m['all']['hit5']:.3f}  ({time.time() - t:.0f}s)")
    for p in paths:
        r = Retriever(p)
        name = Path(p).stem
        for meth in ("vector", "bm25_search", "hybrid", "rerank"):
            t = time.time()
            res = {it["id"]: [(c["text"], c["label"]) for c in getattr(r, meth)(it["question"], 5)] for it in items}
            m, ranks = score(items, res)
            report[f"{name}:{meth}"] = {**m, "ranks": ranks}
            print(f"{name}:{meth:12} MRR@5 {m['all']['mrr5']:.4f}  Hit@1 {m['all']['hit1']:.3f}  Hit@5 {m['all']['hit5']:.3f}  ({time.time() - t:.0f}s)")
        json.dump(report, open(HERE / f"local_eval_{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n유형별 MRR@5")
    types = list(next(iter(report.values()))["by_type"])
    print(f"{'':42}" + "".join(f"{t:>10}" for t in types))
    for k, v in report.items():
        print(f"{k[:42]:42}" + "".join(f"{v['by_type'][t]['mrr5']:>10.3f}" for t in types))


if __name__ == "__main__":
    main()
