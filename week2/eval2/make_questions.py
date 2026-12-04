"""평가 문제 생성: 100쪽 md -> 마크다운 리프 섹션 청킹(문제 생성 전용) -> 40개 랜덤 추출 -> Haiku 5.5가 고객 질문 생성

  * 이 청킹(leaf_chunks.jsonl)은 RAG 색인에 쓰지 않는다. 정답 위치(쪽)와 기준 답을 만드는 데만 쓴다.
  * 리프 섹션 = 마크다운 제목(#)에서 다음 제목 직전까지. 제목 없이 쪽 맨 앞에 이어지는 본문은 앞 쪽 문맥이 없어 제외.
  * 질문: 약관을 읽어 본 적 없는 고객의 자연스러운 말투. 약관 용어를 베끼지 않고 상황으로 풀어 쓰게 한다.
  * 질문으로 만들기 부적합한 청크(목차·표 조각 등)는 모델이 usable=false로 걸러 건너뛰고 다음 청크로 채운다.

실행: .\\venv\\Scripts\\python.exe eval2\\make_questions.py   (키: ANTHROPIC_API_KEY 또는 .env)
"""
import html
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
ROOT = HERE.parent
MD_DIR = HERE / "md"
SEED, N_QUESTIONS, N_CANDIDATES = 7, 40, 70
MIN_BODY, MAX_CHARS = 100, 2500
MODEL = "claude-haiku-5-5"

sys.stdout.reconfigure(encoding="utf-8")
if not os.environ.get("ANTHROPIC_API_KEY"):
    k = dotenv_values(ROOT.parent / ".env").get("ANTHROPIC_API_KEY")
    if k:
        os.environ["ANTHROPIC_API_KEY"] = k

HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.M)


def clean(md):
    return html.unescape(re.sub(r"<!--.*?-->", "", md)).strip()


def leaf_sections(page, text):
    """마크다운 제목 기준으로 자른 리프 섹션 [{chunk_id, page, heading, text}]"""
    hs = list(HEADING.finditer(text))
    out = []
    for i, m in enumerate(hs):
        end = hs[i + 1].start() if i + 1 < len(hs) else len(text)
        nxt_level = len(hs[i + 1].group(1)) if i + 1 < len(hs) else 0
        if nxt_level > len(m.group(1)):  # 아래에 하위 제목이 있으면 리프가 아님
            continue
        body = text[m.end():end].strip()
        if len(re.sub(r"[\s|\-:]", "", body)) < MIN_BODY or len(body) > MAX_CHARS:
            continue
        out.append({"chunk_id": f"leaf-p{page:03d}-{len(out) + 1:02d}", "page": page,
                    "heading": m.group(2).strip(), "text": f"{m.group(0).strip()}\n\n{body}"})
    return out


SYSTEM = """너는 보험에 가입한 일반 고객이야. 약관을 읽어 본 적이 없고, 상담 창구나 챗봇에 궁금한 걸 물어보려고 해.
아래 약관 발췌를 받아서, 이 발췌만 읽으면 답할 수 있는 질문을 하나 만들어.

질문 규칙
1. 실제 고객이 물어볼 법한 자연스러운 구어체 한국어 1~2문장. 필요하면 내 상황(치료 받은 일, 계약 시기 등)을 한 마디 덧붙여도 돼.
2. 발췌의 문장이나 전문 용어를 그대로 베끼지 말고 일상 표현으로 풀어 써. ('약관', '발췌', '조항', '제n조', '쪽', '아래 내용' 같은 말은 쓰지 마.)
3. 답이 발췌 본문 안에 분명히 있어야 해. 발췌에 없는 사실을 전제하지 마.
4. 발췌가 목차·서식·표 조각·머리말·연락처 등이라 질문거리가 못 되거나, 문맥 없이는 뜻을 알 수 없으면 usable=false로 하고 question은 빈 문자열.

reference_answer에는 발췌만 근거로 한 정답을 1~3문장으로 적어(usable=false면 빈 문자열)."""
SCHEMA = {"type": "object",
          "properties": {"usable": {"type": "boolean"}, "question": {"type": "string"},
                         "reference_answer": {"type": "string"}},
          "required": ["usable", "question", "reference_answer"], "additionalProperties": False}


def generate(client, chunk):
    resp = client.messages.create(
        model=MODEL, max_tokens=4096, system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": f"<excerpt>\n{chunk['text']}\n</excerpt>"}])
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def main():
    pages = json.load(open(HERE / "pages.json", encoding="utf-8"))["pages"]
    leaves = []
    for p in pages:
        f = MD_DIR / f"p{p:03d}.md"
        if f.exists():
            leaves += leaf_sections(p, clean(f.read_text(encoding="utf-8")))
    with open(HERE / "leaf_chunks.jsonl", "w", encoding="utf-8") as fh:
        for c in leaves:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"리프 섹션 {len(leaves)}개 (쪽 {len(pages)}개에서) -> leaf_chunks.jsonl")

    order = leaves[:]
    random.Random(SEED).shuffle(order)
    cand = order[:N_CANDIDATES]
    client = anthropic.Anthropic()
    with ThreadPoolExecutor(5) as ex:
        gens = list(ex.map(lambda c: generate(client, c), cand))

    items, skipped = [], []
    for c, g in zip(cand, gens):
        if g["usable"] and g["question"].strip() and len(items) < N_QUESTIONS:
            items.append({"id": f"e{len(items) + 1:02d}", "question": g["question"].strip(),
                          "reference_answer": g["reference_answer"].strip(), "gold_pages": [c["page"]],
                          "source_chunk_id": c["chunk_id"], "source_heading": c["heading"], "source_text": c["text"]})
        elif not g["usable"]:
            skipped.append(c["chunk_id"])
    json.dump({"seed": SEED, "n_candidates": len(cand), "skipped_unusable": skipped, "items": items},
              open(HERE / "eval_set.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"후보 {len(cand)}개 중 질문 {len(items)}개 생성, 부적합으로 건너뜀 {len(skipped)}개 -> eval_set.json")
    for it in items:
        print(f"  {it['id']} (p.{it['gold_pages'][0]}) {it['question']}")


if __name__ == "__main__":
    main()
