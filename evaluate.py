"""answer.py의 answer(question)로 검색·답변 품질을 평가한다.

실행: .\\venv\\Scripts\\python.exe evaluate.py --label before     -> eval_results_before.json
      (answer.py를 고친 뒤)   evaluate.py --label after          -> eval_results_after.json
      .\\venv\\Scripts\\python.exe eval_report.py                  -> eval_report.html

1. 검색: retrieve(query, 5)가 돌려준 청크의 쪽 번호로 Recall@5, MRR (정답 쪽이 있는 질문만)
   - 비교용으로 Vector / Hybrid도 같은 방식으로 잰다.
2. 답변: LLM-as-a-Judge(claude-haiku-5-5)가 근거 충실도 0·1·2점. 모델에 전달된 청크만 근거로 인정한다.
   - 0 근거와 어긋남 / 1 일부만 근거 있음 / 2 모두 근거로 뒷받침
   - 보류('약관에서 찾을 수 없습니다.')한 답은 채점하지 않고 보류가 맞았는지만 본다.
3. 보류: in_policy=false는 보류해야 정답, in_policy=true인데 보류하면 과잉 보류.
"""
import argparse
import json
import sys
from pathlib import Path

import anthropic

import answer as answer_module  # .env 키 로딩 포함
from answer import WITHHELD, answer, build_context
from search import hybrid_search, retrieve, vector_search

ROOT = Path(__file__).resolve().parent
MODEL = "claude-haiku-5-5"
K = 5

JUDGE_SYSTEM = """너는 RAG 답변의 근거 충실도 채점관이야. 질문, 답변, 그리고 답변자가 받은 약관 발췌([번호] 머리말 + 본문)가 주어져.
답변의 모든 주장이 발췌 본문으로 뒷받침되는지만 평가해. 답변이 실제 약관과 일치하는지, 문장이 좋은지는 보지 마. 발췌에 없는 내용은 네 지식으로 보충하지 마.

점수
0 = 근거와 어긋남: 핵심 주장이 발췌와 모순되거나 발췌에 없는 내용을 사실처럼 말한다.
1 = 일부만 근거 있음: 핵심은 발췌에 있으나 일부 문장·수치·조건이 발췌에 없거나 인용 번호가 맞지 않는다.
2 = 모두 근거로 뒷받침: 답변의 모든 주장이 발췌 본문에 있고, 인용 번호도 해당 발췌와 맞는다.

unsupported에는 발췌로 뒷받침되지 않는 답변 속 주장을 그대로 적어(없으면 빈 배열)."""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "enum": [0, 1, 2]},
                   "reason": {"type": "string"},
                   "unsupported": {"type": "array", "items": {"type": "string"}}},
    "required": ["score", "reason", "unsupported"],
    "additionalProperties": False,
}


def judge(client, question, ans, context_chunks):
    user = f"{build_context(context_chunks)}\n\n질문: {question}\n\n답변:\n{ans}"
    resp = client.messages.create(
        model=MODEL, max_tokens=4096, system=JUDGE_SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
        messages=[{"role": "user", "content": user}])
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def retrieval_row(search_fn, question, gold):
    res = search_fn(question, K)
    pages = [r["page"] for r in res]
    rank = next((i for i, p in enumerate(pages, 1) if p in gold), None)
    return {"pages": pages, "chunk_ids": [r["chunk_id"] for r in res], "first_hit_rank": rank,
            "recall": rank is not None, "rr": 1 / rank if rank else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    client = anthropic.Anthropic()
    items = json.load(open(ROOT / "eval_set.json", encoding="utf-8"))
    rows = []
    for it in items:
        q, gold = it["question"], set(it["gold_pages"])
        row = {"id": it["id"], "question": q, "in_policy": it["in_policy"], "gold_pages": it["gold_pages"]}
        if it["in_policy"]:
            row["retrieval"] = {"retrieve": retrieval_row(retrieve, q, gold),
                                "vector": retrieval_row(vector_search, q, gold),
                                "hybrid": retrieval_row(hybrid_search, q, gold)}
        r = answer(q)
        withheld = r["answer"].strip() == WITHHELD and not r["citations"]
        kept = [c for c in r["retrieved"] if c["kept"]]
        row.update({"answer": r["answer"], "citations": r["citations"], "withheld": withheld,
                    "retrieved": [{k: c[k] for k in ("chunk_id", "page", "clause", "score", "kept")} for c in r["retrieved"]],
                    "withhold_correct": withheld == (not it["in_policy"]),
                    "over_withheld": withheld and it["in_policy"], "judge": None})
        if not withheld:
            row["judge"] = judge(client, q, r["answer"], kept)
        rows.append(row)
        j = row["judge"]
        print(it["id"], "보류" if withheld else f"답변 judge={j['score']}",
              "| 보류판정", "O" if row["withhold_correct"] else "X",
              "| Recall", row.get("retrieval", {}).get("retrieve", {}).get("first_hit_rank"))

    inp = [r for r in rows if r["in_policy"]]
    summary = {"n": len(rows), "n_in": len(inp)}
    for key in ("retrieve", "vector", "hybrid"):
        summary[key] = {"recall_at_5": sum(r["retrieval"][key]["recall"] for r in inp) / len(inp),
                        "mrr": sum(r["retrieval"][key]["rr"] for r in inp) / len(inp)}
    scored = [r["judge"]["score"] for r in rows if r["judge"]]
    summary["faithfulness"] = {"scored": len(scored), "mean": sum(scored) / len(scored) if scored else None,
                               "dist": {s: scored.count(s) for s in (0, 1, 2)}}
    summary["withhold_correct"] = sum(r["withhold_correct"] for r in rows)
    summary["out_withheld_ok"] = sum(r["withhold_correct"] for r in rows if not r["in_policy"])
    summary["n_out"] = sum(not r["in_policy"] for r in rows)
    summary["over_withheld"] = sum(r["over_withheld"] for r in rows)
    out = {"label": args.label, "model": MODEL, "threshold": answer_module.THRESHOLD, "summary": summary, "rows": rows}
    json.dump(out, open(ROOT / f"eval_results_{args.label}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))
    print(f"저장: eval_results_{args.label}.json")


if __name__ == "__main__":
    main()
