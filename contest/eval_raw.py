"""v2 평가셋을 두 가지 정답 기준으로 채점: (A) Docling 글자 근거  (B) PDF 원문 글자 근거(대회와 비슷하게)

  (B)는 근거를 PDF 원문에서 찾아 원문 구간으로 바꾼 것 (찾은 문항만).
  passage: docling 청크는 run4처럼 500자 확장, raw 청크는 그대로.
실행: .\\venv\\Scripts\\python.exe contest\\eval_raw.py chunks_v1 chunks_v2   (캐시된 LLM 1회차 순위 사용)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from expand_passages import expand  # noqa: E402
from fuse import llm_score, rank  # noqa: E402
from local_eval import score  # noqa: E402
from raw_passages import RawDoc, norm_chunk  # noqa: E402

raw = RawDoc(HERE.parent / "policy.pdf")
items = json.load(open(HERE / "v2_eval_set.json", encoding="utf-8"))["items"]
raw_items = []
for it in items:
    e = norm_chunk(it["evidence"])
    f = raw.norm.find(e[:15])
    g = raw.norm.find(e[-15:], f) if f >= 0 else -1
    if f >= 0 and g >= 0:
        raw_items.append({**it, "evidence": raw.text[raw.pos[f]:raw.pos[g + 14] + 1]})

for name in sys.argv[1:]:
    chunks = [json.loads(l) for l in open(HERE / f"{name}.jsonl", encoding="utf-8")]
    pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cache_dir = HERE / "cache" if name == "chunks_v1" else HERE / "cache" / name
    llm = json.load(open(cache_dir / "v2_llm.json", encoding="utf-8"))
    ptxt = lambda c: chunks[pos[c]]["text"] if chunks[pos[c]].get("src") == "raw" else expand(pos[c], chunks)
    for tag, its in (("A Docling 근거", items), ("B 원문 근거", raw_items)):
        res = {it["id"]: [(ptxt(c), chunks[pos[c]]["label"]) for c in rank(llm[it["id"]], llm_score(llm[it["id"]], 1))] for it in its}
        m, _ = score(its, res)
        a = m["all"]
        print(f"{name:10} {tag:14} n={len(its):3}  MRR@5 {a['mrr5']:.4f}  Hit@1 {a['hit1']:.3f}  Hit@5 {a['hit5']:.3f}  분류표 MRR {m['by_type'].get('분류표', {}).get('mrr5', 0):.3f}")
