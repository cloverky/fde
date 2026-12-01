"""passage를 PDF 원문 글자로 바꾸기 (run5)

문제: Docling은 둥근 따옴표(“ ”)를 곧은 따옴표(")로 바꾸고, 마크다운 기호(#, -, |)를 넣고, 표의 숫자 일부를 빠뜨린다.
     대회는 '원문 근거 문장의 글자 2-gram 70%'로 채점하므로, 이 차이만큼 정답을 놓친다.
방법: 청크(Docling 텍스트)가 PDF 원문(pymupdf get_text)의 어느 구간인지 찾아, 그 원문 구간을 passage로 낸다.
     - 비교용 정규화: 공백 제거, 따옴표·가운뎃점 통일, 마크다운 기호 제거
     - 청크 앞 40자 / 뒤 40자를 원문에서 찾아 구간을 정한다 (못 찾으면 Docling 텍스트 유지)
     - 원문 구간이 500자보다 짧으면 원문에서 뒤로(모자라면 앞으로) 이어 500자를 채운다 (run4의 확장과 같은 생각)

실행: .\\venv\\Scripts\\python.exe contest\\raw_passages.py <입력 run> <출력 run>
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
MAX, KEY = 500, 40
TRANS = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "･": "·", "∙": "·", "ㆍ": "·", "․": "·"})


def norm_with_map(s):
    """공백·마크다운 기호를 뺀 정규화 문자열과, 각 글자의 원래 위치."""
    out, pos = [], []
    for i, ch in enumerate(s):
        if ch.isspace() or ch in "#|*":
            continue
        out.append(ch.translate(TRANS))
        pos.append(i)
    return "".join(out), pos


def norm_chunk(t):
    t = re.sub(r"^\s*(#{1,6}\s*|[-*]\s+|\|?-{3,}.*$)", "", t, flags=re.M)   # 줄머리 마크다운 제거
    t = re.sub(r"^\s*\d+\.\s+(?=[가-하]\.)", "", t, flags=re.M)            # Docling이 붙인 번호 '4. 가.' -> '가.'
    return norm_with_map(t)[0]


class RawDoc:
    def __init__(self, pdf):
        d = pymupdf.open(pdf)
        self.text = ""
        self.page_start = []
        for p in d:
            self.page_start.append(len(self.text))
            self.text += p.get_text() + "\n"
        self.norm, self.pos = norm_with_map(self.text)
        self.npage = [0] * len(self.page_start)
        j = 0
        for k, st in enumerate(self.page_start):   # 각 쪽이 정규화 문자열에서 시작하는 위치
            while j < len(self.pos) and self.pos[j] < st:
                j += 1
            self.npage[k] = j

    def locate(self, chunk_text, page):
        """청크가 원문 어디인지 (raw 시작, raw 끝) 또는 None. 해당 쪽 앞뒤 1쪽 안에서 찾는다."""
        c = norm_chunk(chunk_text)
        if len(c) < 20:
            return None
        lo = self.npage[max(page - 2, 0)]
        hi = self.npage[min(page + 1, len(self.npage) - 1)] if page + 1 < len(self.npage) else len(self.norm)
        hi = min(len(self.norm), hi + 2000)
        tail = c[-KEY:]
        s = -1
        for off in (0, 20, 40, 80, 120, 160):   # 앞부분(제목·표 머리)이 원문과 순서가 다르면 조금 뒤에서 찾는다
            if off + 20 > len(c):
                break
            f = self.norm.find(c[off:off + 20], lo, hi)
            if f >= 0:
                s = max(lo, f - off)
                break
        if s < 0:
            return None
        e = self.norm.find(tail, s, min(len(self.norm), s + len(c) + 400))
        e = e + len(tail) if e >= 0 else min(len(self.norm), s + len(c))   # 끝을 못 찾으면(표 순서 차이) 길이로 근사
        return self.pos[s], self.pos[e - 1] + 1

    def passage(self, a, b):
        """원문 [a,b)를 포함하는 500자 이하 구간. 짧으면 뒤로, 그래도 짧으면 앞으로 늘린다. 공백은 한 칸으로."""
        squash = lambda s: re.sub(r"[ \t]*\n[ \t]*", "\n", re.sub(r"[ \t]+", " ", s)).strip()
        core = squash(self.text[a:b])
        if len(core) >= MAX:
            return core[:MAX]
        end = b
        while end < len(self.text) and len(squash(self.text[a:end + 1])) < MAX:
            end += 1
        start = a
        while start > 0 and len(squash(self.text[start - 1:end])) <= MAX:
            start -= 1
        return squash(self.text[start:end])[:MAX]


def _bg(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def keep_ratio(chunk_text, passage):
    b = _bg(norm_chunk(chunk_text))
    return len(b & _bg(norm_with_map(passage)[0])) / max(1, len(b))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    raw = RawDoc(HERE.parent / "policy.pdf")
    chunks = [json.loads(l) for l in open(HERE / "chunks_v1.jsonl", encoding="utf-8")]
    by_text = {c["text"][:MAX]: c for c in chunks}
    idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    from expand_passages import expand   # 원문을 못 찾은 passage는 run4처럼 Docling 텍스트로 500자 확장
    # run4처럼 확장된 passage가 들어와도 run3(원래 청크) 기준으로 찾는다
    base = src if (HERE / "runs" / src / "config.json").exists() else src
    sub = json.load(open(HERE / "runs" / src / "submission.json", encoding="utf-8"))
    ok = fail = 0
    cache = {}
    for r in sub["results"]:
        new = []
        for t in r["contexts"]:
            c = by_text.get(t)
            if c is None:
                fail += 1
                new.append(t)
                continue
            if c["chunk_id"] not in cache:
                loc = raw.locate(c["text"], c["page"])
                cand = raw.passage(*loc) if loc else None
                # 안전장치: 원래 청크 내용(2-gram)의 95% 이상이 원문 passage에 있을 때만 바꾼다
                cache[c["chunk_id"]] = cand if cand and keep_ratio(c["text"], cand) >= 0.95 else None
            p = cache[c["chunk_id"]]
            if p is None:
                fail += 1
                new.append(expand(idx[c["chunk_id"]], chunks))
            else:
                ok += 1
                new.append(p)
        r["contexts"] = new
    out = HERE / "runs" / dst
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(sub, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = json.load(open(HERE / "runs" / src / "config.json", encoding="utf-8"))
    cfg.update({"run": dst, "from": src, "passage_text": "PDF 원문(pymupdf, 꼬리말 제외) 구간 500자. 원문 대조 실패(청크 내용 95% 미만 보존) 시 Docling 텍스트 500자 확장(run4 방식)"})
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    lens = [len(c) for r in sub["results"] for c in r["contexts"]]
    print(f"원문으로 바꿈 {ok} / 못 찾음 {fail} | 평균 {sum(lens)/len(lens):.0f}자, 최대 {max(lens)} | {len(body.encode('utf-8'))/1024:.0f}KB -> {out}")


if __name__ == "__main__":
    main()
