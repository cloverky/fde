"""멀티턴 상담 평가: eval/scenarios.json의 시나리오를 에이전트로 끝까지 돌리고 채점한다.

지표 (턴 단위)
  status_ok     답변 상태가 허용 목록에 있는가 (되묻기·보류·약관외 판단 포함)
  cite_hit      정답 조항(gold)이 인용에 있는가 (gold 있는 턴만)
  cite_valid    모델이 낸 인용 중 서버 검증을 통과한 비율 (원문에 글자 그대로 있는 인용)
  rewrite_ok    재작성 질문에 앞 턴 맥락 단어가 들어갔는가 (rewrite 지정 턴만)
  answer_score  LLM 채점 0~2: 정답 조항 원문과 대조해 결론·숫자·조건이 맞고 지어낸 내용이 없는가 (gold 있는 턴만)
  sec, cache    턴 처리 시간, 입력 중 캐시 읽기 비율

실행: .\\venv\\Scripts\\python.exe -m counsel.eval_counsel "메모"   (결과: counsel/eval/results/<시각>/, 기록: eval/experiments.csv)
"""
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path

from . import agent, tools

HERE = Path(__file__).parent / "eval"
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "score": {"type": "integer", "enum": [0, 1, 2]}},
    "required": ["reason", "score"], "additionalProperties": False,
}
JUDGE_PROMPT = """보험 상담 답변을 채점한다. [정답 조항 원문]이 이 질문의 기준 근거다.

채점 기준
- 2점: 결론이 정답 조항과 맞고, 조항의 핵심 조건·숫자(기간, 횟수, 한도, %)를 틀리지 않았으며, 원문에 없는 사실을 지어내지 않았다. 고객 정보가 없어 조건부로 답한 것은 감점하지 않는다.
- 1점: 방향은 맞지만 핵심 조건·숫자를 빠뜨리거나 하나를 잘못 말했다. 또는 근거와 다른 조항을 섞어 일부 부정확하다.
- 0점: 결론이 틀렸거나, 정답 조항과 모순되거나, 근거 없는 내용을 단정했다. 정답 조항이 있는데 찾지 못했다고 보류한 것도 0점.
- [답변이 인용한 원문]에 있는 내용은 지어낸 것이 아니다. 정답 조항 밖의 내용이라도 인용 원문과 맞으면 감점하지 않는다. 인용 원문과 다르게 옮겼으면 감점한다.
- [고객 계약]과 맞는 고객 정보(가입 특약, 계약일 등)도 지어낸 것이 아니다.
- 각 원문 머리말 <소속 조항 p.쪽>의 쪽 번호는 서버가 붙인 메타데이터다. 답변의 (조항, p.쪽) 표기가 머리말의 쪽과 맞으면 감점하지 않는다.
reason에 판단 근거를 한두 문장으로 먼저 쓰고 score를 매긴다.

[질문 (앞 대화를 반영한 재작성)]
{q}

[정답 조항 원문]
{gold}

[답변이 인용한 원문]
{cited}

[고객 계약]
{contract}

[답변]
{answer}"""

SEM = asyncio.Semaphore(int(os.environ.get("EVAL_PARALLEL", "3")))


def gold_text(gold):
    out = []
    for label_prefix, art in gold[:2]:
        labels = sorted({c["label"] for c in tools.retriever().chunks if c["label"].startswith(label_prefix)})
        for lab in labels[:1]:
            r = tools.get_clause(lab, art) if art else {"found": True, "소속": lab, "조항": "", "원문": "\n".join(
                c["text"] for c in tools.retriever().chunks if c["label"] == lab)[:1500]}
            if r.get("found"):
                out.append(f"<{r['소속']} {r['조항']} p.{r.get('쪽', '')}>\n{r['원문']}")
    return "\n\n".join(out) or "(없음)"


def cite_hit(cites, gold):
    return any(c["label"].startswith(lp) and (not art or c["clause"].replace(" ", "").startswith(art)) for c in cites for lp, art in gold)


async def judge(q, gold, answer, cited, contract):
    r = await agent.client.messages.create(
        model=agent.MODEL, max_tokens=8000, output_config={"effort": "medium", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, gold=gold, answer=answer, cited=cited, contract=contract)}])
    try:
        return json.loads("".join(b.text for b in r.content if b.type == "text"))
    except json.JSONDecodeError:
        return {"score": None, "reason": f"채점 출력 파싱 실패 ({r.stop_reason})"}


async def run_scenario(sc):
    async with SEM:
        s = {"counselor_id": "eval", "customer_id": sc["customer"], "contract": None, "state": {}, "turns": [], "history": [], "usage": {}}
        rows = []
        for i, t in enumerate(sc["turns"], 1):
            t0 = time.perf_counter()
            final = None
            async for ev in agent.run_turn(s, t["q"], f"{sc['id']}-{i}"):
                if ev["type"] == "final":
                    final = ev
            sec = time.perf_counter() - t0
            tr, u = final["trace"], final["usage"]
            n_model = len(tr.get("result", {}).get("citations", [])) + len(tr.get("dropped_citations", []))
            row = {"scenario": sc["id"], "turn": i, "q": t["q"], "rewritten": final["rewritten"], "intent": final["intent"],
                   "status": final["status"], "status_ok": final["status"] in t["status"], "answer": final["answer"],
                   "citations": [f"{c['label'][:16]} {c['clause'][:14]} p.{c['page']}" for c in final["citations"]],
                   "cite_valid": (len(final["citations"]) / n_model) if n_model else None,
                   "judge_score": final["judge"]["score"] if final["judge"] else None,
                   "sec": round(sec, 1), "input": u.get("input", 0), "output": u.get("output", 0),
                   "cache_read": u.get("cache_read", 0), "cache_creation": u.get("cache_creation", 0)}
            if t.get("rewrite"):
                row["rewrite_ok"] = all(w in final["rewritten"] for w in t["rewrite"])
            if t.get("gold"):
                row["cite_hit"] = cite_hit(final["citations"], t["gold"])
                g = await asyncio.to_thread(gold_text, t["gold"])
                cited = "\n\n".join(f"<{e['소속']} {e['조항']} p.{e['쪽']}>\n{e['원문']}" for e in final["evidence"] if e["cited"]) or "(없음)"
                j = await judge(final["rewritten"], g, final["answer"], cited, json.dumps(tools.CUSTOMERS[sc["customer"]], ensure_ascii=False))
                row["answer_score"], row["answer_reason"] = j["score"], j["reason"]
                row["gold_text"], row["cited_text"] = g, cited
            rows.append(row)
            print(f"  {sc['id']}-{i} {row['status']:5} ok={row['status_ok']!s:5} hit={row.get('cite_hit', '-')!s:5} "
                  f"score={row.get('answer_score', '-')} {row['sec']}s", flush=True)
        return rows


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(rows):
    tot_in = sum(r["input"] + r["cache_read"] + r["cache_creation"] for r in rows)
    return {
        "turns": len(rows),
        "status_acc": mean([r["status_ok"] for r in rows]),
        "cite_hit": mean([r["cite_hit"] for r in rows if "cite_hit" in r]),
        "answer_score": mean([r["answer_score"] for r in rows if "answer_score" in r]),
        "answer_2pt": mean([r["answer_score"] == 2 for r in rows if "answer_score" in r]),
        "rewrite_acc": mean([r["rewrite_ok"] for r in rows if "rewrite_ok" in r]),
        "cite_valid": mean([r["cite_valid"] for r in rows]),
        "sec_mean": mean([r["sec"] for r in rows]),
        "sec_p90": sorted(r["sec"] for r in rows)[int(len(rows) * 0.9) - 1],
        "cache_read_ratio": round(sum(r["cache_read"] for r in rows) / tot_in, 3),
        "tokens_in": tot_in, "tokens_out": sum(r["output"] for r in rows),
    }


async def main(note):
    scen = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    only = os.environ.get("EVAL_ONLY")
    if only:
        scen = [s for s in scen if s["id"] in only.split(",")]
    await agent.warmup()
    t0 = time.time()
    rows = [r for rs in await asyncio.gather(*(run_scenario(s) for s in scen)) for r in rs]
    summ = summarize(rows)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out = HERE / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cfg = {"model": agent.MODEL, "effort": agent.EFFORT, "thinking": os.environ.get("COUNSEL_THINKING", "off"),
           "rerank": "Hybrid+mmarco", "window_turns": agent.WINDOW_TURNS}
    json.dump({"run_id": run_id, "note": note, "config": cfg, "summary": summ, "wall_sec": round(time.time() - t0)},
              open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    exp = HERE / "experiments.csv"
    new = not exp.exists()
    with open(exp, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_id", "note", *cfg.keys(), *summ.keys()])
        w.writerow([run_id, note, *cfg.values(), *summ.values()])
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else ""))
