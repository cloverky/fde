"""test_questions.json + 근거 문구 -> eval_set.json (질문마다 policy.pdf의 정답 쪽)

정답 쪽 = 근거 문구(공백 무시)가 실제로 들어 있는 쪽을 policy.pdf 전체에서 찾아, 검색 대상(INDEX_PAGES=36~45쪽) 안의 쪽.
같은 문구가 특약 부분(88~94, 122~126, 154~159쪽 등)에도 반복되므로 전체 발견 쪽은 pdf_pages_found에 따로 남긴다.
in_policy=false 질문은 정답 쪽이 없다(gold_pages=[]).

실행: .\\venv\\Scripts\\python.exe build_eval_set.py
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
INDEX_PAGES = range(36, 46)  # chunks.jsonl / chroma_db에 들어 있는 쪽
EVIDENCE = {  # 질문 id -> 근거가 되는 약관 문구 (여러 쪽에 걸치면 문구 여러 개)
    "q01": ["치석제거(스케일링)치료보험금 (연간 1회 한도)", "치석제거(스케일링) 연간 1회"],
    "q02": ["치관장착(Crown)치료"],
    "q03": ["제3대구치(사랑니)"],
    "q04": ["부정치열을 교정하기 위하여 치아를 발치하는 경우"],
    "q05": ["장해지급률을 더하여 50%이상인 장해상태"],
    "q06": ["함께 제3자를 정하고 그 제3자의 의견에 따를 수"],
    "q07": ["보험기간 만료이후 180일이내"],
    "q08": ["라미네이트, 잇몸성형 등 미용"],
}
NOTES = {
    "q09": "이 약관에 암 진단비 보장은 없다. 18쪽의 '암 진단비'는 다른 암보험 상품의 민원 사례일 뿐이다.",
    "q10": "약관과 무관한 질문.",
}
norm = lambda s: re.sub(r"\s+", "", s)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pages = [norm(p.get_text()) for p in pymupdf.open(ROOT / "policy.pdf")]
    out = []
    for q in json.load(open(ROOT / "test_questions.json", encoding="utf-8")):
        ev = EVIDENCE.get(q["id"], []) if q["in_policy"] else []
        found = {}
        for ph in ev:
            found[ph] = [i + 1 for i, t in enumerate(pages) if norm(ph) in t]
        all_pages = sorted({p for v in found.values() for p in v})
        gold = [p for p in all_pages if p in INDEX_PAGES]
        if q["in_policy"] and not gold:
            raise SystemExit(f"{q['id']}: 근거 문구가 36~45쪽에서 발견되지 않음")
        out.append({**q, "gold_pages": gold, "evidence": ev, "pdf_pages_found": all_pages,
                    "note": NOTES.get(q["id"], "")})
        print(q["id"], "gold", gold, "| PDF 전체에서 발견", all_pages)
    json.dump(out, open(ROOT / "eval_set.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("저장: eval_set.json")


if __name__ == "__main__":
    main()
