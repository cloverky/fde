"""passage 확장: 제출 파일의 각 passage(청크)를 같은 소속의 바로 뒤·앞 청크 원문으로 500자까지 채운다.

  원래 청크 원문은 그대로 다 들어가고 뒤에 텍스트가 붙기만 하므로, 이미 정답인 passage는 계속 정답이다.
  정답 근거가 청크 경계에 걸쳐 있던 경우에만 새로 정답이 될 수 있다 (점수가 내려갈 수 없는 변경).
  이어 붙이는 텍스트는 약관 원문의 연속된 부분이다 (청크는 원문 순서대로 잘려 있음).

실행: .\\venv\\Scripts\\python.exe contest\\expand_passages.py <입력 run> <출력 run>
  예: expand_passages.py run3 run4
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
MAX = 500


def expand(i, chunks):
    c = chunks[i]
    text = c["text"]
    nxt, prv = i + 1, i - 1
    # 1) 뒤 청크를 붙인다 (조 본문은 보통 뒤로 이어짐)
    while nxt < len(chunks) and chunks[nxt]["label"] == c["label"] and len(text) < MAX - 1:
        add = chunks[nxt]["text"]
        room = MAX - len(text) - 1
        text = text + "\n" + add[:room]
        if len(add) > room:
            break
        nxt += 1
    # 2) 남으면 앞 청크 끝부분을 앞에 붙인다
    while prv >= 0 and chunks[prv]["label"] == c["label"] and len(text) < MAX - 1:
        add = chunks[prv]["text"]
        room = MAX - len(text) - 1
        text = add[-room:] + "\n" + text
        if len(add) > room:
            break
        prv -= 1
    return text[:MAX]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    chunks = [json.loads(l) for l in open(HERE / "chunks_v1.jsonl", encoding="utf-8")]
    by_text = {}
    for i, c in enumerate(chunks):
        by_text.setdefault(c["text"][:MAX], i)
    sub = json.load(open(HERE / "runs" / src / "submission.json", encoding="utf-8"))
    miss, before, after = 0, [], []
    for r in sub["results"]:
        new = []
        for t in r["contexts"]:
            i = by_text.get(t)
            if i is None:
                miss += 1
                new.append(t)
                continue
            e = expand(i, chunks)
            assert t in e or re.sub(r"\s", "", t) in re.sub(r"\s", "", e)
            before.append(len(t))
            after.append(len(e))
            new.append(e)
        r["contexts"] = new
    out = HERE / "runs" / dst
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(sub, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = json.load(open(HERE / "runs" / src / "config.json", encoding="utf-8"))
    cfg.update({"run": dst, "from": src, "passage_expand": "같은 소속의 뒤·앞 청크 원문으로 500자까지 채움"})
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = len(before)
    over = sum(len(c) > MAX for r in sub["results"] for c in r["contexts"])
    print(f"passage {n}개 확장 (매칭 실패 {miss}) | 평균 길이 {sum(before)/n:.0f} -> {sum(after)/n:.0f}자 | 500자 초과 {over} | "
          f"파일 {len(body.encode('utf-8'))/1024:.0f}KB -> {out / 'submission.json'}")


if __name__ == "__main__":
    main()
