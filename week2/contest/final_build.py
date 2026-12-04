"""run15: 인용 캐시(quote_multi) + 칸 구성 실험을 한 파일에서 (API 호출 없음).

창 종류
  D(k, size) : k번째 인용의 Docling(정리된) 창
  M(k, size) : k번째 인용 위치를 pymupdf4llm 쪽 원문(<br>·| 그대로)에서 자른 창. 못 찾으면 D로 대체
  B          : 기존 1위 passage 통째
칸 = 창 1~2개를 이어 붙인 500자 이하 passage. 앞 칸과 2-gram 80% 이상 겹치는 창은 건너뛴다.

실행: .\\venv\\Scripts\\python.exe contest\\final_build.py v2
      set CHUNKS=chunks_v3 & set OVERRIDE=chunks_v3_n50:5 & .\\venv\\Scripts\\python.exe contest\\final_build.py contest [run]
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QK", "12")
import quote_multi as qm  # noqa: E402
import quote_stitch as qs  # noqa: E402
from reach import bigrams, coverage  # noqa: E402

HERE = Path(__file__).resolve().parent
SET, MAX = qs.SET, 500


def load_pm4():
    base = [json.loads(l) for l in open(HERE / "chunks_base.jsonl", encoding="utf-8")]
    pages = {}
    for b in base:
        pages.setdefault(b["page"], []).append(b["text"])
    pt = {p: "\n".join(v) for p, v in pages.items()}
    return pt, {p: bigrams(t) for p, t in pt.items()}


class Q:
    """한 문항의 창 재료"""

    def __init__(self, cands, groups, pt, pb):
        self.c, self.g, self.pt, self.pb = cands, groups, pt, pb
        self._m = {}

    def quote(self, k):
        j, span, _ = self.g[k]
        return self.c[j][1][span[0]:span[1]], self.c[j][2]

    def D(self, k, size):
        j, span, _ = self.g[k]
        return qs.window(self.c[j][1], span, size), self.c[j][2]

    def M(self, k, size):
        key = (k, size)
        if key not in self._m:
            qt, lab = self.quote(k)
            qb = bigrams(qt)
            p = max(self.pb, key=lambda p: coverage(qb, self.pb[p]))
            loc = qs.locate(qt, self.pt[p]) if coverage(qb, self.pb[p]) >= 0.5 else None
            self._m[key] = (qs.window(self.pt[p], loc, size), lab) if loc else self.D(k, size)
        return self._m[key]


def build(qo, layout):
    """layout: 칸 목록, 칸 = 창 목록. 창 = ("D"|"M", 크기) 또는 ("B",)  — 인용 번호는 종류별로 차례대로 소비"""
    out, used = [], []
    nxt = {"D": 0, "M": 0}
    bi = 0
    for slot in layout:
        parts, lab = [], None
        for w in slot:
            if w[0] == "B":
                while bi < len(qo.c):
                    t, l = qo.c[bi][1], qo.c[bi][2]
                    bi += 1
                    if not any(coverage(bigrams(t), u) >= 0.95 for u in used):
                        parts.append(t)
                        lab = lab or l
                        break
                continue
            kind, size = w
            while nxt[kind] < len(qo.g):
                k = nxt[kind]
                nxt[kind] += 1
                room = MAX - sum(len(p) + 1 for p in parts)
                t, l = getattr(qo, kind)(k, min(size, room))
                tb = bigrams(t)
                if any(coverage(tb, u) >= 0.8 for u in used):
                    continue
                parts.append(t)
                lab = lab or l
                break
        if parts:
            txt = "\n".join(parts)[:MAX]
            used.append(bigrams(txt))
            out.append((txt, lab))
    while len(out) < 5 and bi < len(qo.c):
        out.append((qo.c[bi][1], qo.c[bi][2]))
        bi += 1
    return out[:5]


RUN12 = [[("D", 250), ("D", 250)], [("B",)], [("D", 250), ("D", 250)], [("D", 250), ("D", 250)], [("D", 250), ("D", 250)]]
RUN14 = [[("D", 250), ("D", 250)], [("M", 500)], [("B",)], [("M", 500)], [("D", 250), ("D", 250)]]
LAYOUTS = {
    "run12": RUN12,
    "run14식(M 2·4위)": RUN14,
    "it1: 1위 M+M": [[("M", 250), ("M", 250)], [("D", 250), ("D", 250)], [("B",)], [("M", 250), ("M", 250)], [("D", 250), ("D", 250)]],
    "it2: 1위 M300+M200": [[("M", 300), ("M", 200)], [("D", 250), ("D", 250)], [("B",)], [("M", 300), ("M", 200)], [("D", 250), ("D", 250)]],
    "it3: 1위 M+D": [[("M", 250), ("D", 250)], [("D", 250), ("M", 250)], [("B",)], [("M", 250), ("M", 250)], [("D", 250), ("D", 250)]],
    "it4: 1위 M500": [[("M", 500)], [("D", 250), ("D", 250)], [("B",)], [("M", 300), ("M", 200)], [("D", 250), ("D", 250)]],
    "it5: it2 + 2위 B": [[("M", 300), ("M", 200)], [("B",)], [("D", 250), ("D", 250)], [("M", 300), ("M", 200)], [("D", 250), ("D", 250)]],
    "it6: it2 + 1위 M350+M150": [[("M", 350), ("M", 150)], [("D", 250), ("D", 250)], [("B",)], [("M", 300), ("M", 200)], [("D", 250), ("D", 250)]],
    "it7: it2 + 2위 M+M": [[("M", 300), ("M", 200)], [("M", 300), ("M", 200)], [("B",)], [("D", 250), ("D", 250)], [("D", 250), ("D", 250)]],
    "it8: it2 + 1위 M280+M220": [[("M", 280), ("M", 220)], [("D", 250), ("D", 250)], [("B",)], [("M", 300), ("M", 200)], [("D", 250), ("D", 250)]],
}


def main():
    qs_all = qs.questions(SET)
    R = qs.ranked(qs_all)
    qs_all = [q for q in qs_all if q["id"] in R]
    qc = json.load(open(qs.CACHE / f"{SET}_quote_multi.json", encoding="utf-8"))
    pt, pb = load_pm4()
    QO = {q["id"]: Q(R[q["id"]], qm.merged(R[q["id"]], [x for x in qc[q["id"]]["passes"] if x]), pt, pb) for q in qs_all}
    if SET == "v2":
        items = {q["id"]: q for q in qs_all}

        def hit(it, t, lab):
            if it["gold_label"] and lab != it["gold_label"]:
                return False
            return coverage(bigrams(it["evidence"]), bigrams(t)) >= 0.7
        for name, lay in LAYOUTS.items():
            rr = [next((k for k, (t, l) in enumerate(build(QO[i], lay), 1) if hit(it, t, l)), None) for i, it in items.items()]
            n = len(rr)
            print(f"  {name:20} MRR@5 {sum(1 / x for x in rr if x) / n:.4f}  Hit@1 {sum(x == 1 for x in rr) / n:.3f}  Hit@5 {sum(x is not None for x in rr) / n:.3f}")
        return
    # 대회: 정답을 모르니 '인용1·2의 pymupdf4llm 창(500자)이 70% 이상 들어간 가장 높은 칸'을 대리 지표로 본다
    for name, lay in LAYOUTS.items():
        rr = []
        for q in qs_all:
            qo = QO[q["id"]]
            if not qo.g:
                continue
            res = [bigrams(t) for t, _ in build(qo, lay)]
            tgt = [bigrams(qo.M(0, 200)[0])]
            rr.append(next((k for k, b in enumerate(res, 1) if coverage(tgt[0], b) >= 0.7), None))
        n = len(rr)
        print(f"  {name:20} 대리 MRR {sum(1 / x for x in rr if x) / n:.4f}  1위 {sum(x == 1 for x in rr) / n:.3f}  5칸 {sum(x is not None for x in rr) / n:.3f}")
    if len(sys.argv) < 3:
        return
    run, name = sys.argv[2], os.environ.get("FINAL", "it1: 1위 M+M")
    results = [{"id": q["id"], "question": q["question"], "contexts": [t[:MAX] for t, _ in build(QO[q["id"]], LAYOUTS[name])]} for q in qs_all]
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = {"run": run, "from": "run12 인용 캐시(상위 12개, 인용 최대 5개 × 3번)", "llm_model": qs.MODEL, "layout_name": name,
           "layout": LAYOUTS[name], "windows": "D = Docling(정리) 인용 창, M = 같은 위치 pymupdf4llm 쪽 원문(<br>·| 그대로) 창, B = 기존 1위 passage",
           "override": qs.OVERRIDE}
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = len(results) == 250 and all(1 <= len(x["contexts"]) <= 5 and all(len(c) <= MAX for c in x["contexts"]) for x in results)
    print(f"{run}: {name} | 형식 {'통과' if ok else '실패'} {len(body.encode()) / 1024:.0f}KB")


if __name__ == "__main__":
    main()
