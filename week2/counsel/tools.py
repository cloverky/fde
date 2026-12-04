"""상담 챗봇의 도구 3개 (LLM이 Function calling으로 호출, 실행은 서버가 한다).

  search_policy(query, k, rider)  대회 검색 시스템(chunks_v3 + Hybrid RRF + mmarco 리랭커, 특약 필터)으로 약관 조항 Top-k
  get_clause(label, clause)       같은 소속·조항의 조각을 모두 이어 붙인 조항 전문
  get_contract(customer)          상담 중인 고객의 계약 정보. 고객은 서버 세션이 정하고 LLM은 고를 수 없다.

인용용 쪽 범위: 청크에는 시작 쪽만 있어서, 청크 끝부분 글자가 어느 쪽 Docling md에 있는지 찾아 끝 쪽을 보탠다.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTEST = ROOT / "contest"
sys.path.insert(0, str(CONTEST))
from retriever import Retriever  # noqa: E402

CHUNKS = CONTEST / "chunks_v3.jsonl"
MD = CONTEST / "md"
CUSTOMERS = json.loads((Path(__file__).parent / "data" / "customers.json").read_text(encoding="utf-8"))
K_MAX = 8
TEXT_MAX = 1200   # get_clause 한 번에 돌려줄 조항 전문 최대 글자 (너무 긴 조항은 앞부분만)

_r = None


def _norm(s):
    return re.sub(r"[\s#|*\-]", "", s)


def retriever():
    """검색기와 임베딩·리랭커는 무거워서 처음 한 번만 올린다."""
    global _r
    if _r is None:
        _r = Retriever(CHUNKS)
        pages = {p: _norm((MD / f"p{p:03d}.md").read_text(encoding="utf-8")) for p in range(1, 295)}
        for c in _r.chunks:
            tail = _norm(c["text"])[-25:]
            ends = [p for p in range(c["page"], min(c["page"] + 4, 295)) if tail in pages[p]]
            c["page_end"] = ends[0] if ends else c["page"]
        _r.rerank("warmup", 1)   # 리랭커 모델 로드
    return _r


# 특약 이름(괄호 앞) -> 약관 목차의 소속 이름. LLM에는 짧은 이름을 enum으로 보여준다.
def rider_labels():
    labels = {c["label"] for c in retriever().chunks if "특약" in c["label"]}
    return {l.split("(")[0].strip(): l for l in sorted(labels)}


def _pages(c):
    return f"{c['page']}" if c["page_end"] == c["page"] else f"{c['page']}-{c['page_end']}"


def _hit(c, score=None):
    out = {"chunk_id": c["chunk_id"], "소속": c["label"], "조항": c["clause"], "쪽": _pages(c), "원문": c["text"]}
    if score is not None:
        out["점수"] = round(score, 3)
    return out


def search_policy(query: str, k: int = 5, rider: str | None = None) -> dict:
    r = retriever()
    k = max(1, min(int(k or 5), K_MAX))
    label = rider_labels().get(rider) if rider else r.named_label(query)
    hits = r.rerank(query, k, label=label)
    full = {c["chunk_id"]: c for c in r.chunks}
    return {"query": query, "rider_filter": label, "results": [_hit(full[h["chunk_id"]], h["score"]) for h in hits]}


def get_clause(label: str, clause: str) -> dict:
    r = retriever()
    parts = [c for c in r.chunks if c["label"] == label and c["clause"] == clause]
    if not parts:   # 조항 이름을 조금 다르게 줬으면 '제n조' 번호로 다시 찾는다
        m = re.match(r"\s*(제\s?\d+\s?조(?:의\s?\d+)?)", clause or "")
        if m:
            key = m.group(1).replace(" ", "")
            parts = [c for c in r.chunks if c["label"] == label and c["clause"].replace(" ", "").startswith(key)]
    if not parts:
        return {"found": False, "소속": label, "조항": clause}
    text = "\n".join(c["text"] for c in parts)
    return {"found": True, "chunk_id": parts[0]["chunk_id"], "소속": label, "조항": parts[0]["clause"],
            "쪽": f"{parts[0]['page']}" + (f"-{parts[-1]['page_end']}" if parts[-1]["page_end"] != parts[0]["page"] else ""),
            "원문": text[:TEXT_MAX], "잘림": len(text) > TEXT_MAX}


def get_contract(customer_id: str | None) -> dict:
    if not customer_id or customer_id not in CUSTOMERS:
        return {"found": False, "message": "상담 중인 고객이 선택되지 않았습니다."}
    return {"found": True, **CUSTOMERS[customer_id]}


if __name__ == "__main__":   # 도구만 단독 테스트: .\venv\Scripts\python.exe -m counsel.tools
    sys.stdout.reconfigure(encoding="utf-8")
    print("특약 enum:", list(rider_labels()))
    for q, rider in [("크라운 치료 보험금 지급 사유", "크라운치료보장특약A10"),
                     ("보험료를 안 내면 언제 계약이 해지되나요", None),
                     ("임플란트 보장 개시일은 언제부터인가요", None),
                     ("신용정보 정정 요구 처리 기한", None)]:
        res = search_policy(q, 3, rider)
        print(f"\n[search_policy] {q} | 필터: {res['rider_filter']}")
        for h in res["results"]:
            print(f"  {h['점수']:6.2f} p.{h['쪽']:7} {h['소속'][:22]} | {h['조항'][:30]} | {h['원문'][:50].replace(chr(10), ' ')}")
    top = search_policy("보험료를 안 내면 언제 계약이 해지되나요", 1)["results"][0]
    cl = get_clause(top["소속"], top["조항"])
    print(f"\n[get_clause] {cl['소속']} {cl['조항']} p.{cl['쪽']} {len(cl['원문'])}자 잘림={cl['잘림']}")
    print("[get_clause 번호만]", get_clause("제5관 보험료의 납입", "제26조")["조항"] if get_clause("제5관 보험료의 납입", "제26조")["found"] else "못 찾음")
    print("[get_contract]", get_contract("C002")["riders"], get_contract("X")["found"])
