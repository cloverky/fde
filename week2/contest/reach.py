"""도달 가능성 분석 (API 없음): 대회 채점식(NFKC, 공백·문장부호 제거, bigram 중복 반영 coverage ≥ 0.7)으로
PDF 원문에서 뽑은 '정답 근거 후보' 문장을 우리 passage 중 하나라도 맞힐 수 있는지 센다.

정답 근거가 PDF 원문 순서로 만들어졌다고 가정하고, 원문 쪽 텍스트를 문장(줄) 단위로 잘라 40~200자 구간을 표본으로 쓴다.
passage 표현 방식별로 '어떤 passage도 0.7을 못 넘는 근거' 비율을 비교한다 (검색 순위와 무관한, 표현 자체의 한계).

실행: .\\venv\\Scripts\\python.exe contest\\reach.py
"""
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from expand_passages import expand  # noqa: E402


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    return "".join(ch for ch in s if not ch.isspace() and not unicodedata.category(ch).startswith("P"))


def bigrams(s):
    s = norm(s)
    return Counter(s[i:i + 2] for i in range(len(s) - 1))


def coverage(gold_bg, pas_bg):
    tot = sum(gold_bg.values())
    return sum(min(c, pas_bg.get(b, 0)) for b, c in gold_bg.items()) / tot if tot else 0


def raw_pages():
    doc = pymupdf.open(HERE.parent / "policy.pdf")
    out = {}
    for i, p in enumerate(doc, 1):
        h = p.rect.height
        out[i] = "".join(b[4] for b in p.get_text("blocks") if b[1] < h * 0.95)
    return out


def samples(pages, n_per_page=3, seed=0):
    rnd = random.Random(seed)
    out = []
    for p, t in pages.items():
        if p < 3:
            continue
        lines = [l.strip() for l in re.split(r"(?<=[.다])\s*\n|\n(?=[①-⑳]|\d+\.|[가-하]\.)", t) if len(norm(l)) >= 30]
        for l in rnd.sample(lines, min(n_per_page, len(lines))):
            out.append((p, l[:200]))
    return out


def main():
    chunks = [json.loads(l) for l in open(HERE / "chunks_v3.jsonl", encoding="utf-8")]
    pages = raw_pages()
    S = samples(pages)
    reps = {
        "청크 원문": [c["text"] for c in chunks],
        "청크 + 500자 확장(제출 방식)": [expand(i, chunks) for i in range(len(chunks))],
    }
    # 원문 창: 쪽 원문을 500자 창, 250자 간격으로
    win = []
    for p, t in pages.items():
        t = re.sub(r"\s+", " ", t)
        for s in range(0, max(1, len(t) - 100), 250):
            win.append(t[s:s + 500])
    reps["PDF 원문 500자 창(250 간격)"] = win
    print(f"표본 근거 {len(S)}개 (PDF 원문 문장 40~200자)")
    for name, ps in reps.items():
        pbg = [bigrams(x[:500]) for x in ps]
        miss = []
        for p, g in S:
            gb = bigrams(g)
            if not any(coverage(gb, b) >= 0.7 for b in pbg):
                miss.append((p, g))
        print(f"  {name:28} 못 맞히는 근거 {len(miss):4} / {len(S)} ({len(miss) / len(S):.1%})")
        if name.startswith("청크 + 500"):
            json.dump(miss, open(HERE / "reach_miss.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
