"""로컬 실험: LLM 리랭킹을 자체 평가셋으로 채점 (병렬 5).  LLM_N, LLM_EFFORT 환경변수로 설정."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from llm_rerank import LLM_EFFORT, LLM_N, LLM_PASSES, llm_rerank  # noqa: E402
from local_eval import is_hit, score  # noqa: E402
from retriever import Retriever  # noqa: E402

items = json.load(open(HERE / "eval_set.json", encoding="utf-8"))["items"]
r = Retriever(HERE / "chunks_v1.jsonl")
t = time.time()
# 후보 자체에 정답이 있는 비율 (LLM이 넘을 수 없는 상한)
cand_hit = sum(any(is_hit(it, c["text"], c["label"]) for c in r.hybrid(it["question"], LLM_N, label=r.named_label(it["question"]))) for it in items)
with ThreadPoolExecutor(5) as ex:
    outs = list(ex.map(lambda it: llm_rerank(r, it["question"]), items))
res = {it["id"]: [(c["text"], c["label"]) for c in o[0]] for it, o in zip(items, outs)}
m, ranks = score(items, res)
tok_in = sum(o[1].input_tokens for o in outs)
tok_out = sum(o[1].output_tokens for o in outs)
print(f"LLM rerank n={LLM_N} effort={LLM_EFFORT} passes={LLM_PASSES} prompt={__import__("os").environ.get("LLM_PROMPT","v1")}: MRR@5 {m['all']['mrr5']:.4f} Hit@1 {m['all']['hit1']:.3f} Hit@5 {m['all']['hit5']:.3f} "
      f"| 후보 {LLM_N}개 안에 정답 {cand_hit}/{len(items)} | 토큰 in {tok_in:,} out {tok_out:,} | {time.time() - t:.0f}s")
print({k: v["mrr5"] for k, v in m["by_type"].items()})
json.dump(ranks, open(HERE / f"ranks_llm_n{LLM_N}_{LLM_EFFORT}_p{LLM_PASSES}.json", "w"))
