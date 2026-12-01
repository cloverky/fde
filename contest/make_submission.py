"""submission.json 만들기: 청크 파일 + 검색 방식 -> contest/runs/<run이름>/submission.json

실행: .\\venv\\Scripts\\python.exe contest\\make_submission.py <run이름> [청크파일] [방식]
  예: make_submission.py run1 contest\\chunks_v1.jsonl rerank
방식: vector | bm25_search | hybrid | rerank
같은 폴더에 config.json(설정 기록)과 submit_check.html(질문별 Top-5 점검)을 함께 남긴다.
"""
import html
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from retriever import EMBED_MODEL, RERANK_MODEL, Retriever  # noqa: E402

TOP_K, MAX_PASSAGE, MAX_BYTES = 5, 500, 3_000_000


def check(results, n):
    errs = []
    if sorted(r["id"] for r in results) != [f"q{i:03d}" for i in range(1, n + 1)]:
        errs.append("id 누락 또는 중복")
    for r in results:
        if not 1 <= len(r["contexts"]) <= TOP_K:
            errs.append(f"{r['id']}: contexts {len(r['contexts'])}개")
        if any(len(c) > MAX_PASSAGE for c in r["contexts"]):
            errs.append(f"{r['id']}: 500자 초과")
    return errs


def main():
    run = sys.argv[1]
    chunks = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "chunks_v1.jsonl"
    method = sys.argv[3] if len(sys.argv) > 3 else "rerank"
    out_dir = HERE / "runs" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    template = json.load(open(HERE / "dl" / "submission_template.json", encoding="utf-8"))["results"]

    t0 = time.time()
    r = Retriever(chunks)
    rows, usage = [], [0, 0]
    if method == "llm":   # run3: LLM 리랭킹 (Haiku 5.5), 질문 5개씩 병렬
        from concurrent.futures import ThreadPoolExecutor
        from llm_rerank import LLM_EFFORT, LLM_N, MODEL as LLM_MODEL, llm_rerank
        with ThreadPoolExecutor(5) as ex:
            outs = list(ex.map(lambda q: llm_rerank(r, q["question"], TOP_K), template))
        for q, (hits, u) in zip(template, outs):
            rows.append({"id": q["id"], "question": q["question"], "contexts": [h["text"][:MAX_PASSAGE] for h in hits], "hits": hits})
            usage[0] += u.input_tokens
            usage[1] += u.output_tokens
    else:
        for i, q in enumerate(template, 1):
            hits = getattr(r, method)(q["question"], TOP_K)
            rows.append({"id": q["id"], "question": q["question"], "contexts": [h["text"][:MAX_PASSAGE] for h in hits], "hits": hits})
            if i % 50 == 0:
                print(f"  {i}/{len(template)} ({time.time() - t0:.0f}s)", flush=True)

    body = json.dumps({"results": [{k: x[k] for k in ("id", "question", "contexts")} for x in rows]}, ensure_ascii=False, indent=1)
    errs = check(rows, len(template))
    size = len(body.encode("utf-8"))
    if size > MAX_BYTES:
        errs.append(f"파일 {size:,}B > 3MB")
    (out_dir / "submission.json").write_text(body, encoding="utf-8")
    json.dump({"run": run, "chunks": str(chunks.name), "n_chunks": len(r.chunks), "method": method,
               "embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL if method == "rerank" else None,
               "top_k": TOP_K, "seconds": round(time.time() - t0),
               **({"llm_model": LLM_MODEL, "llm_candidates": LLM_N, "llm_effort": LLM_EFFORT,
                   "tokens_in": usage[0], "tokens_out": usage[1]} if method == "llm" else {})},
              open(out_dir / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    blocks = "".join(
        f"<details><summary><b>{x['id']}</b> {html.escape(x['question'])}</summary>"
        + "".join(f"<p><b>{i}위 · p.{h['page']} · {html.escape(h['label'])} {html.escape(h['clause'])}</b><br>{html.escape(h['text'])}</p>"
                  for i, h in enumerate(x["hits"], 1)) + "</details>" for x in rows)
    (out_dir / "submit_check.html").write_text(
        "<!doctype html><meta charset=utf-8><title>submit_check</title><style>body{font-family:'Malgun Gothic',sans-serif;"
        "max-width:960px;margin:24px auto;padding:0 16px}details{border-bottom:1px solid #ddd;padding:6px 0}"
        "p{font-size:14px;white-space:pre-wrap;background:#f6f6f6;padding:6px}</style>"
        f"<h1>{run} 제출 전 점검</h1><p>{method} · 청크 {len(r.chunks)}개 · 파일 {size / 1024:.0f}KB · "
        f"형식 검사: {'통과' if not errs else html.escape('; '.join(errs[:10]))}</p>{blocks}", encoding="utf-8")
    print(f"저장: {out_dir / 'submission.json'} ({size / 1024:.0f}KB) · 형식 검사: {'통과' if not errs else errs} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
