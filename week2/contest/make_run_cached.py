"""캐시된 LLM 순위(cache_scores.py 결과)로 제출 파일 만들기 (API 호출 없음) - run6, run7

순서: LLM K번 순위 1/순위 합 -> 후보 전체를 점수순 정렬 -> Top-5 중복 제거(청크 원문 2-gram 80%) -> 500자 확장
실행: set CHUNKS=chunks_v3 & .\\venv\\Scripts\\python.exe contest\\make_run_cached.py run7
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from cache_scores import CACHE, CHUNKS, questions  # noqa: E402
from dedup import dedup  # noqa: E402
from expand_passages import expand  # noqa: E402
from fuse import llm_score, rank  # noqa: E402

PASSES = int(os.environ.get("LLM_PASSES", "3"))
# OVERRIDE="chunks_v3_n50:5" -> 그 캐시에 있는 질문은 그 캐시(후보 50개)의 순위 5번 합으로 대신한다 (run9: 1위가 흔들리는 질문만 재실행)
OVERRIDE = os.environ.get("OVERRIDE")


def main():
    run = sys.argv[1]
    chunks = [json.loads(l) for l in open(HERE / f"{CHUNKS}.jsonl", encoding="utf-8")]
    pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cache = json.load(open(CACHE / "contest_llm.json", encoding="utf-8"))
    over, over_passes = {}, PASSES
    if OVERRIDE:
        name, over_passes = OVERRIDE.split(":")
        over, over_passes = json.load(open(HERE / "cache" / name / "contest_llm.json", encoding="utf-8")), int(over_passes)
    results, tok = [], [0, 0]
    for q in questions("contest"):
        rec, passes = (over[q["id"]], over_passes) if q["id"] in over else (cache[q["id"]], PASSES)
        tok = [tok[0] + rec["tokens"][0], tok[1] + rec["tokens"][1]]
        order = rank(rec, llm_score(rec, passes), k=len(rec["cand"]) + 50)
        top = dedup(order, lambda c: chunks[pos[c]]["text"])
        results.append({"id": q["id"], "question": q["question"], "contexts": [expand(pos[c], chunks) for c in top]})
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = {"run": run, "chunks": f"{CHUNKS}.jsonl", "candidates": "Hybrid 30 (특약명 필터)", "llm_model": "claude-haiku-5-5",
           "llm_effort": "high", "llm_passes": PASSES, "aggregate": "1/순위 합 (1회차 Hybrid 순서, 이후 후보 순서 섞음)",
           "dedup": "앞 순위와 2-gram 80% 이상 겹치면 제외", "passage_expand": "run4 방식 500자",
           "tokens_in_cumulative": tok[0], "tokens_out_cumulative": tok[1]}
    if OVERRIDE:
        cfg["override"] = f"{len(over)}문항은 cache/{OVERRIDE.split(':')[0]} (Hybrid 후보 50개, LLM {over_passes}번 합산) 사용: 3번 순위의 1위가 엇갈린 질문"
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = len(results) == 250 and all(1 <= len(r["contexts"]) <= 5 and all(len(c) <= 500 for c in r["contexts"]) for r in results)
    print(f"{run}: 형식 {'통과' if ok else '실패'}, {len(body.encode('utf-8')) / 1024:.0f}KB -> {out}")


if __name__ == "__main__":
    main()
