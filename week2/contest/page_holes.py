"""쪽별 구멍 찾기 (API 없음): PDF 원문(pymupdf) 쪽마다 글자 2-gram 중 우리 청크 전체에 들어 있는 비율.
짧은 줄(분류표 행 등)도 빠짐없이 보려고 줄 단위가 아니라 쪽 전체 2-gram으로 잰다.

실행: .\\venv\\Scripts\\python.exe contest\\page_holes.py [chunks_v3]
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from reach import bigrams, raw_pages  # noqa: E402


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "chunks_v3"
    ch = [json.loads(l) for l in open(HERE / f"{name}.jsonl", encoding="utf-8")]
    allb = Counter()
    for c in ch:
        allb.update(bigrams(c["text"]))
    rows = []
    for p, t in raw_pages().items():
        pb = bigrams(t.replace("\x01", " "))
        tot = sum(pb.values())
        if tot < 30:
            continue
        have = sum(min(v, allb.get(b, 0)) for b, v in pb.items())
        rows.append((have / tot, p, tot))
    rows.sort()
    print(f"쪽 {len(rows)}개, 2-gram 담은 비율 하위 25쪽")
    for r, p, tot in rows[:25]:
        print(f"  p{p:>3}  {r:.0%}  (2-gram {tot})")


if __name__ == "__main__":
    main()
