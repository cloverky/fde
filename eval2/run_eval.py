"""새 평가셋(eval2/eval_set.json)으로 베이스라인 RAG(answer.py)를 평가한다.

  - 검색/답변은 eval2/chroma_db, eval2/chunks.jsonl 을 쓴다(search.py의 경로만 바꿔 끼움. answer.py 코드는 그대로).
  - 검색: Recall@5, MRR 두 가지 기준
      쪽 기준    : 정답 쪽(문제를 만든 리프 청크의 쪽)이 Top-5 쪽에 있는가
      내용 기준  : 정답 청크 본문과 25자 이상 겹치는 청크가 Top-5에 있는가
                   (약관은 특약마다 같은 조문이 반복돼서, 다른 쪽에서 같은 내용을 찾아도 맞는 검색이기 때문)
  - 답변: 근거 충실도 0·1·2 (전달된 청크 기준) + 정답 일치 0·1·2 (원본 청크의 기준 답 대비). 보류는 채점하지 않고 과잉 보류로 센다.

실행: .\\venv\\Scripts\\python.exe eval2\\run_eval.py
"""
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import anthropic

import search

search.DB_DIR = HERE / "chroma_db"          # 검색 대상을 eval2 색인으로
search.CHUNKS_PATH = HERE / "chunks.jsonl"
from answer import MODEL, THRESHOLD, WITHHELD, answer, build_context  # noqa: E402
from evaluate import judge  # noqa: E402  (근거 충실도 채점관 그대로)
from search import hybrid_search, retrieve, vector_search  # noqa: E402

K, WIN = 5, 25
norm = lambda s: re.sub(r"\s+", "", s)

CORRECT_SYSTEM = """너는 RAG 답변의 정답 일치 채점관이야. 질문, 기준 답, 기준 답의 근거가 된 약관 원문, 평가 대상 답변이 주어져.
답변이 기준 답과 같은 결론·조건을 말하는지만 평가해. 말투·길이는 보지 마. 원문과 기준 답에 없는 내용을 덧붙인 건 결론이 맞는 한 감점하지 마.
0 = 틀림: 기준 답과 다른 결론이거나 핵심 조건이 모순된다.
1 = 부분 일치: 결론은 맞지만 핵심 조건·수치·예외가 빠졌거나 일부가 틀리다.
2 = 일치: 기준 답의 결론과 핵심 조건이 모두 들어 있다."""
CORRECT_SCHEMA = {"type": "object", "properties": {"score": {"type": "integer", "enum": [0, 1, 2]}, "reason": {"type": "string"}},
                  "required": ["score", "reason"], "additionalProperties": False}


def judge_correct(client, item, ans):
    user = (f"질문: {item['question']}\n\n기준 답: {item['reference_answer']}\n\n약관 원문:\n{item['source_text']}\n\n"
            f"평가 대상 답변:\n{ans}")
    resp = client.messages.create(model=MODEL, max_tokens=4096, system=CORRECT_SYSTEM,
                                  output_config={"effort": "low", "format": {"type": "json_schema", "schema": CORRECT_SCHEMA}},
                                  messages=[{"role": "user", "content": user}])
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def overlaps(chunk_text, source_norm):
    t = norm(chunk_text)
    return any(t[i:i + WIN] in source_norm for i in range(max(1, len(t) - WIN + 1)))


def retrieval_row(fn, item):
    res = fn(item["question"], K)
    src = norm(item["source_text"])
    page_rank = next((i for i, r in enumerate(res, 1) if r["page"] in item["gold_pages"]), None)
    cont_rank = next((i for i, r in enumerate(res, 1) if overlaps(r["text"], src)), None)
    return {"pages": [r["page"] for r in res], "chunk_ids": [r["chunk_id"] for r in res],
            "page_rank": page_rank, "content_rank": cont_rank}


def metrics(rows, key, rk):
    rs = [r[key][rk] for r in rows]
    return {"recall_at_5": sum(x is not None for x in rs) / len(rs), "mrr": sum(1 / x for x in rs if x) / len(rs)}


def main():
    ev = json.load(open(HERE / "eval_set.json", encoding="utf-8"))
    client = anthropic.Anthropic()
    rows, t0 = [], time.time()
    for it in ev["items"]:
        row = {k: it[k] for k in ("id", "question", "reference_answer", "gold_pages", "source_chunk_id", "source_heading", "source_text")}
        row["retrieval"] = {"retrieve": retrieval_row(retrieve, it), "hybrid": retrieval_row(hybrid_search, it),
                            "vector": retrieval_row(vector_search, it)}
        r = answer(it["question"])
        withheld = r["answer"].strip() == WITHHELD and not r["citations"]
        kept = [c for c in r["retrieved"] if c["kept"]]
        row.update({"answer": r["answer"], "citations": r["citations"], "withheld": withheld,
                    "retrieved": [{k: c[k] for k in ("chunk_id", "page", "clause", "score", "kept")} for c in r["retrieved"]],
                    "faithful": None, "correct": None})
        if not withheld:
            row["faithful"] = judge(client, it["question"], r["answer"], kept)
            row["correct"] = judge_correct(client, it, r["answer"])
        rows.append(row)
        print(f"{it['id']} {'보류' if withheld else 'f=%d c=%d' % (row['faithful']['score'], row['correct']['score'])} "
              f"| 쪽Recall {row['retrieval']['retrieve']['page_rank']} 내용Recall {row['retrieval']['retrieve']['content_rank']} "
              f"({time.time() - t0:.0f}s)", flush=True)

    ans = [r for r in rows if not r["withheld"]]
    dist = lambda key: {s: sum(r[key]["score"] == s for r in ans) for s in (0, 1, 2)}
    summary = {"n": len(rows), "answered": len(ans), "over_withheld": len(rows) - len(ans),
               "faithful": {"mean": sum(r["faithful"]["score"] for r in ans) / len(ans) if ans else None, "dist": dist("faithful")},
               "correct": {"mean": sum(r["correct"]["score"] for r in ans) / len(ans) if ans else None, "dist": dist("correct"),
                           "full_credit_of_all": sum(r["correct"]["score"] == 2 for r in ans) / len(rows)}}
    summary["retrieval"] = {}
    for fn in ("vector", "hybrid", "retrieve"):
        sub = [{"x": r["retrieval"][fn]} for r in rows]
        summary["retrieval"][fn] = {"page": metrics(sub, "x", "page_rank"), "content": metrics(sub, "x", "content_rank")}
    out = {"model": MODEL, "threshold": THRESHOLD, "pages": json.load(open(HERE / "pages.json", encoding="utf-8")),
           "n_corpus_chunks": sum(1 for _ in open(HERE / "chunks.jsonl", encoding="utf-8")),
           "skipped_unusable": len(ev["skipped_unusable"]), "n_candidates": ev["n_candidates"],
           "summary": summary, "rows": rows}
    json.dump(out, open(HERE / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
