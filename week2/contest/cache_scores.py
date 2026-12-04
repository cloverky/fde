"""리랭킹 점수 캐시: LLM 순위(여러 번)와 bge 리랭커 점수를 질문별로 저장해 두고, 합치는 방식은 나중에 fuse.py에서 실험한다.

실행: .\\venv\\Scripts\\python.exe contest\\cache_scores.py <set> <stage>
  set   : contest(대회 250문항) | v2(v2_eval_set.json) | v1(eval_set.json)
  stage : llm  -> Hybrid 후보 30개(특약명 필터) + Haiku 5.5(effort high) 순위 LLM_PASSES번(기본 3, 1회차는 Hybrid 순서, 이후 섞음)
          bge  -> (Hybrid 상위 12 ∪ LLM이 고른 후보) 에 bge-reranker-v2-m3 점수
결과: contest/cache/<set>_llm.json, <set>_bge.json (중단돼도 이어서 실행)
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("LLM_EFFORT", "high")
from llm_rerank import LLM_EFFORT, LLM_PASSES, _llm_order  # noqa: E402
from retriever import Retriever  # noqa: E402

CHUNKS = os.environ.get("CHUNKS", "chunks_v1")   # 청크 파일 이름 (chunks_v2 등)
N_CAND, N_BGE_HYBRID = int(os.environ.get("N_CAND", "30")), 12   # Hybrid 후보 수
_sub = CHUNKS + (f"_n{N_CAND}" if N_CAND != 30 else "")
CACHE = HERE / "cache" if _sub == "chunks_v1" else HERE / "cache" / _sub
QIDS = os.environ.get("QIDS")   # 이 json 파일(질문 id 목록)에 있는 질문만 실행
BGE = "BAAI/bge-reranker-v2-m3"


def questions(name):
    if name == "contest":
        return [{"id": q["id"], "question": q["question"]} for q in json.load(open(HERE / "dl" / "submission_template.json", encoding="utf-8"))["results"]]
    f = {"v2": "v2_eval_set.json", "v1": "eval_set.json"}[name]
    return json.load(open(HERE / f, encoding="utf-8"))["items"]


def load(p):
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def save(obj, p):
    tmp = p.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    tmp.replace(p)


def stage_llm(name, r, qs):
    out_p = CACHE / f"{name}_llm.json"
    cache = load(out_p)
    passes = int(os.environ.get("LLM_PASSES", "3"))
    if QIDS:
        keep = set(json.load(open(HERE / QIDS, encoding="utf-8")))
        qs = [q for q in qs if q["id"] in keep]
    todo = [q for q in qs if len(cache.get(q["id"], {}).get("orders", [])) < passes]
    print(f"[llm] {name}: {len(todo)}/{len(qs)}문항, {passes}번씩, effort {LLM_EFFORT}", flush=True)

    def work(q):
        label = r.named_label(q["question"])
        cand = r.hybrid(q["question"], N_CAND, label=label)
        ids = [c["chunk_id"] for c in cand]
        rec = cache.get(q["id"], {"cand": ids, "label": label, "orders": [], "tokens": [0, 0]})
        if set(rec["cand"]) != set(ids):   # 후보 '집합'이 같으면 (순서만 바뀌었으면) 캐시된 순위를 그대로 쓴다
            rec = {"cand": ids, "label": label, "orders": [], "tokens": [0, 0]}
        for p in range(len(rec["orders"]), passes):
            perm = list(range(len(cand)))
            if p > 0:
                random.Random(f"{q['question']}|{p}").shuffle(perm)
            order, u = _llm_order(q["question"], cand, perm)
            rec["orders"].append([ids[j] for j in order])
            rec["tokens"][0] += u.input_tokens
            rec["tokens"][1] += u.output_tokens
        return q["id"], rec

    t = time.time()
    with ThreadPoolExecutor(5) as ex:
        for i, (qid, rec) in enumerate(ex.map(work, todo), 1):
            cache[qid] = rec
            if i % 20 == 0 or i == len(todo):
                save(cache, out_p)
                print(f"  {i}/{len(todo)} ({time.time() - t:.0f}s)", flush=True)
    tok = [sum(v["tokens"][k] for v in cache.values()) for k in (0, 1)]
    print(f"[llm] 끝. 누적 토큰 in {tok[0]:,} out {tok[1]:,}", flush=True)


def stage_bge(name, r, qs):
    from sentence_transformers import CrossEncoder
    llm = load(CACHE / f"{name}_llm.json")
    out_p = CACHE / f"{name}_bge.json"
    cache = load(out_p)
    model = CrossEncoder(BGE, device="cpu", max_length=512)
    pos = {c["chunk_id"]: i for i, c in enumerate(r.chunks)}
    todo = [q for q in qs if q["id"] in llm and q["id"] not in cache]
    print(f"[bge] {name}: {len(todo)}/{len(qs)}문항", flush=True)
    t = time.time()
    for i, q in enumerate(todo, 1):
        rec = llm[q["id"]]
        ids = list(dict.fromkeys(rec["cand"][:N_BGE_HYBRID] + [c for o in rec["orders"] for c in o]))
        s = model.predict([(q["question"], r.chunks[pos[c]]["embed_text"]) for c in ids], batch_size=8)
        cache[q["id"]] = {c: float(v) for c, v in zip(ids, s)}
        if i % 10 == 0 or i == len(todo):
            save(cache, out_p)
            print(f"  {i}/{len(todo)} ({time.time() - t:.0f}s)", flush=True)


def main():
    name, stage = sys.argv[1], sys.argv[2]
    CACHE.mkdir(parents=True, exist_ok=True)
    r = Retriever(HERE / f"{CHUNKS}.jsonl")
    {"llm": stage_llm, "bge": stage_bge}[stage](name, r, questions(name))


if __name__ == "__main__":
    main()
