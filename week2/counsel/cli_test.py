"""서버 없이 에이전트 한 대화를 돌려 보는 테스트.

실행: .\\venv\\Scripts\\python.exe -m counsel.cli_test C001 "질문1" "질문2" ...
"""
import asyncio
import json
import sys

from . import agent


def new_session(counselor_id, customer_id):
    return {"counselor_id": counselor_id, "customer_id": customer_id, "contract": None,
            "state": {}, "turns": [], "history": [], "usage": {}}


async def main(customer, questions):
    s = new_session("test", customer)
    print("warmup", await agent.warmup())
    for q in questions:
        print(f"\n===== 상담사: {q}")
        async for ev in agent.run_turn(s, q, "cli"):
            t = ev["type"]
            if t == "stage" and ev["status"] == "done":
                r = ev.get("result")
                print(f"  [{ev['name']}] {ev['ms']}ms cache_read={ev['usage']['cache_read']} in={ev['usage']['input']} "
                      f"| {json.dumps(r, ensure_ascii=False)[:160] if not isinstance(r, str) else r}")
            elif t == "tool_call":
                print(f"  -> {ev['name']}({json.dumps(ev['input'], ensure_ascii=False)})")
            elif t == "tool_result":
                print(f"     <- {ev['summary']}")
            elif t == "final":
                print(f"\n[{ev['status']}] (재작성: {ev['rewritten']} / 의도: {ev['intent']})\n{ev['answer']}")
                for c in ev["citations"]:
                    print(f"   인용 {c['label'][:20]} {c['clause'][:20]} p.{c['page']}: {c['quote'][:60]}")
                if ev["trace"].get("dropped_citations"):
                    print("   버린 인용:", len(ev["trace"]["dropped_citations"]))
                print("   상태:", ev["state"], "| 토큰:", ev["usage"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main(sys.argv[1], sys.argv[2:]))
