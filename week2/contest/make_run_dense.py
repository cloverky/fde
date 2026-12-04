"""run10: run9와 같은 순위, passage만 '빽빽하게' 만든다 (API 호출 없음).

발견: 대회는 passage를 원문 글자 500자까지만 보지만, 채점은 공백·문장부호를 지운 뒤 2-gram으로 한다.
run9 passage는 500자를 채워도 채점 글자는 평균 331자(표는 230자)뿐이었다. Docling 표 마크다운의 칸 채움 공백,
'|', '---', '##', '- ' 같은 기호가 500자 자리를 먹고 있었다.

방법: 청크 원문에서 마크다운 기호와 겹친 공백을 지워(글자 내용·순서는 그대로) 같은 500자에 원문을 더 많이 담는다.
채우는 순서는 run9와 같다(청크 → 같은 조항 뒤 청크 → 앞 청크). 정리된 청크 내용이 run9 passage 내용을 모두 포함하므로
run9에서 맞힌 passage는 계속 맞힌다(2-gram이 늘기만 함). 이 점을 아래 check()로 확인한다.

실행: set CHUNKS=chunks_v3 & set OVERRIDE=chunks_v3_n50:5 & .\\venv\\Scripts\\python.exe contest\\make_run_dense.py run10
"""
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from cache_scores import CACHE, CHUNKS, questions  # noqa: E402
from dedup import dedup  # noqa: E402
from expand_passages import expand  # noqa: E402
from fuse import llm_score, rank  # noqa: E402
from reach import bigrams, coverage, norm  # noqa: E402

PASSES = int(os.environ.get("LLM_PASSES", "3"))
OVERRIDE = os.environ.get("OVERRIDE")
MAX = 500


def clean(t):
    lines = []
    for l in t.split("\n"):
        s = l.strip()
        if re.fullmatch(r"\|?[\s:|-]*-{3,}[\s:|-]*\|?", s):  # 표 구분선 |---|---|
            continue
        s = re.sub(r"^#+\s*", "", s)          # 제목 표시
        s = re.sub(r"^[-*]\s+", "", s)        # 목록 표시
        if s.startswith("|"):
            s = s.strip("|")
            s = " ".join(c.strip() for c in s.split("|") if c.strip())  # 칸 구분·채움 공백 제거
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def expand_dense(i, chunks):
    """같은 조항(label)의 연속 청크를 정리해 이어 붙인 글에서, 청크 i 시작부터 뒤로 500자(모자라면 앞으로 당김).
    run9 방식과 채우는 방향이 같고, 정리된 글이 더 짧으므로 run9 passage 범위를 항상 포함한다."""
    lab = chunks[i]["label"]
    a = i
    while a > 0 and chunks[a - 1]["label"] == lab:
        a -= 1
    b = i
    while b + 1 < len(chunks) and chunks[b + 1]["label"] == lab:
        b += 1
    parts = [clean(chunks[j]["text"]) for j in range(a, b + 1)]
    start = sum(len(p) + 1 for p in parts[: i - a])
    full = "\n".join(parts)
    end = min(len(full), start + MAX)
    return full[max(0, end - MAX):end].strip()


def main():
    run = sys.argv[1]
    chunks = [json.loads(l) for l in open(HERE / f"{CHUNKS}.jsonl", encoding="utf-8")]
    pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cache = json.load(open(CACHE / "contest_llm.json", encoding="utf-8"))
    over, over_passes = {}, PASSES
    if OVERRIDE:
        name, over_passes = OVERRIDE.split(":")
        over, over_passes = json.load(open(HERE / "cache" / name / "contest_llm.json", encoding="utf-8")), int(over_passes)
    results, old_n, new_n, worse = [], 0, 0, 0
    for q in questions("contest"):
        rec, passes = (over[q["id"]], over_passes) if q["id"] in over else (cache[q["id"]], PASSES)
        order = rank(rec, llm_score(rec, passes), k=len(rec["cand"]) + 50)
        top = dedup(order, lambda c: chunks[pos[c]]["text"])
        ctx = []
        for cid in top:
            old, new = expand(pos[cid], chunks), expand_dense(pos[cid], chunks)
            old_n += len(norm(old))
            new_n += len(norm(new))
            if coverage(bigrams(old), bigrams(new)) < 0.999:
                worse += 1
            ctx.append(new)
        results.append({"id": q["id"], "question": q["question"], "contexts": ctx})
    n = sum(len(r["contexts"]) for r in results)
    out = HERE / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
    (out / "submission.json").write_text(body, encoding="utf-8")
    cfg = {"run": run, "from": "run9 (같은 순위)", "chunks": f"{CHUNKS}.jsonl", "llm_model": "claude-haiku-5-5",
           "llm_passes": PASSES, "override": OVERRIDE,
           "passage": "청크 원문에서 마크다운 기호(표 칸 구분·채움 공백, 구분선, #, 목록 -)와 겹친 공백만 지우고 같은 조항 뒤·앞으로 500자까지 채움"}
    json.dump(cfg, open(out / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = len(results) == 250 and all(1 <= len(r["contexts"]) <= 5 and all(len(c) <= MAX for c in r["contexts"]) for r in results)
    print(f"{run}: 채점 글자 평균 {old_n / n:.0f} -> {new_n / n:.0f}자 | run9 내용을 다 못 담은 passage {worse}/{n} | "
          f"형식 {'통과' if ok else '실패'} {len(body.encode()) / 1024:.0f}KB")


if __name__ == "__main__":
    main()
