"""로컬 실험 한 번: 환경변수로 설정을 바꿔 rerank_named를 자체 평가셋으로 채점.
  RERANK_MODEL, RERANK_N 환경변수 / 인자: 청크파일 (기본 chunks_v1.jsonl)
"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.stdout.reconfigure(encoding="utf-8")
from retriever import RERANK_MODEL, RERANK_N, Retriever
from local_eval import score
items = json.load(open(HERE / "eval_set.json", encoding="utf-8"))["items"]
r = Retriever(sys.argv[1] if len(sys.argv) > 1 else HERE / "chunks_v1.jsonl")
t = time.time()
res = {it["id"]: [(c["text"], c["label"]) for c in r.rerank_named(it["question"], 5)] for it in items}
m, ranks = score(items, res)
print(f"{RERANK_MODEL} n={RERANK_N}: MRR@5 {m['all']['mrr5']:.4f} Hit@1 {m['all']['hit1']:.3f} Hit@5 {m['all']['hit5']:.3f} ({time.time()-t:.0f}s)",
      {k: v['mrr5'] for k, v in m['by_type'].items()})
