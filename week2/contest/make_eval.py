"""대회 방식 자체 평가셋 만들기 -> contest/eval_set.json  (로컬 검증 전용, 외부 공유 금지)

  * 청킹과 무관하게 '쪽 원문'에서 문제를 만든다 (우리 청킹에 유리한 편향을 막기 위해).
  * 11~293쪽 중 목차·빈 쪽을 뺀 쪽에서 seed 고정으로 80쪽을 뽑아 쪽마다 질문 1개.
  * 질문 유형은 대회 예시 5가지를 돌아가며 지정: 일상 표현 / 특약 지정 / 숫자·기간 / 조건·예외 / 분류표
  * Haiku 5.5가 질문 + 근거 문장(쪽 원문에서 그대로 복사)을 만든다. 근거가 원문에 실제로 있는지 코드로 확인.
  * 특약 지정 질문은 gold_label(소속 특약)이 맞는 passage만 정답으로 친다 (대회 규칙과 같게).

실행: .\\venv\\Scripts\\python.exe contest\\make_eval.py
"""
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_chunks as bc  # noqa: E402  (clean, is_toc_page, load_toc, label_of 재사용)

MODEL = "claude-haiku-5-5"
SEED, N = int(os.environ.get("EVAL_SEED", "11")), int(os.environ.get("EVAL_N", "80"))
FIRST_PAGE = int(os.environ.get("EVAL_FIRST_PAGE", "11"))   # v2: 32 (약관 본문부터, 가이드북·요약서 제외)
OUT_NAME = os.environ.get("EVAL_OUT", "eval_set.json")
TYPES = ["일상 표현", "특약 지정", "숫자·기간", "조건·예외", "분류표"]
sys.stdout.reconfigure(encoding="utf-8")
if not os.environ.get("ANTHROPIC_API_KEY"):
    k = dotenv_values(HERE.parent.parent / ".env").get("ANTHROPIC_API_KEY")
    if k:
        os.environ["ANTHROPIC_API_KEY"] = k

SYSTEM = """너는 치아보험 가입 고객이야. 약관의 한 쪽을 받아서, 그 쪽만 보면 답할 수 있는 질문을 하나 만들어.

규칙
1. 지정된 유형에 맞춰 1~2문장의 자연스러운 한국어 질문을 만든다.
   - 일상 표현: 약관 용어 대신 일상 말투로 상황을 말한다 (예: 은행에서 보험료를 냈는데 영수증을 못 받았어요)
   - 특약 지정: 질문에 소속 특약 이름을 그대로 넣는다 (예: 표준하체인수특약의 삭감 기간 중 사고는?)
   - 숫자·기간: 답이 숫자·기간·비율인 질문 (예: 청약 철회 후 환급까지 며칠?)
   - 조건·예외: 보장 조건이나 예외를 묻는다 (예: 저절로 빠진 이도 장해로 인정하나요?)
   - 분류표: 분류표·코드·표의 항목을 묻는다 (예: 배꼽 부위 탈장의 분류코드는?)
   유형이 이 쪽 내용과 맞지 않으면 가장 가까운 다른 유형으로 만들고 type에 실제 유형을 적는다.
2. evidence에는 답의 근거를 쪽 원문에서 그대로 복사한다. 연속된 한 구간, 30~250자. 글자·띄어쓰기를 바꾸지 않는다.
3. 목차·표지·머리말처럼 질문거리가 없으면 usable=false, 나머지는 빈 문자열."""
SCHEMA = {"type": "object",
          "properties": {"usable": {"type": "boolean"}, "type": {"type": "string", "enum": TYPES},
                         "question": {"type": "string"}, "evidence": {"type": "string"}},
          "required": ["usable", "type", "question", "evidence"], "additionalProperties": False}
norm = lambda s: re.sub(r"\s+", "", s)


def gen(client, page, label, text, qtype):
    user = f"소속: {label}\n지정 유형: {qtype}\n\n<page>\n{text[:6000]}\n</page>"
    r = client.messages.create(model=MODEL, max_tokens=4096, system=SYSTEM,
                               output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                               messages=[{"role": "user", "content": user}])
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def main():
    toc = bc.load_toc()
    pages = []
    for p in range(FIRST_PAGE, 294):
        t = bc.clean((bc.MD / f"p{p:03d}.md").read_text(encoding="utf-8"))
        if len(t) > 200 and not bc.is_toc_page(t):
            pages.append((p, bc.label_of(toc, p), t))
    rng = random.Random(SEED)
    pick = sorted(rng.sample(pages, N))
    client = anthropic.Anthropic()
    jobs = [(p, lab, t, TYPES[i % len(TYPES)]) for i, (p, lab, t) in enumerate(pick)]
    with ThreadPoolExecutor(5) as ex:
        outs = list(ex.map(lambda j: gen(client, *j), jobs))
    items, bad = [], []
    for (p, lab, t, want), o in zip(jobs, outs):
        if not o["usable"]:
            bad.append((p, "unusable"))
            continue
        if norm(o["evidence"]) not in norm(t) or len(norm(o["evidence"])) < 15:
            bad.append((p, "근거가 원문에 없음"))
            continue
        items.append({"id": f"{OUT_NAME[:2]}{len(items) + 1:03d}", "question": o["question"].strip(), "type": o["type"],
                      "evidence": o["evidence"].strip(), "page": p, "label": lab,
                      "gold_label": lab if o["type"] == "특약 지정" else None})
    json.dump({"seed": SEED, "n_pages": N, "dropped": bad, "items": items},
              open(HERE / OUT_NAME, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    from collections import Counter
    print(f"질문 {len(items)}개 (버림 {len(bad)}: {bad})")
    print("유형:", dict(Counter(i["type"] for i in items)))
    for it in items[:8]:
        print(f"  {it['id']} p.{it['page']} [{it['type']}] {it['question']}")


if __name__ == "__main__":
    main()
