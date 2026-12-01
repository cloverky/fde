"""벡터 검색. 사용: from search import vector_search; vector_search("스케일링 몇 번?", k=5)

반환: [{chunk_id, page, clause, text, score}]  (score = 코사인 유사도 = 1 - 코사인 거리, 높을수록 비슷)
"""
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION = "policy"
MODEL = "intfloat/multilingual-e5-small"

_model = None
_col = None


def _load():
    global _model, _col
    if _model is None:
        _model = SentenceTransformer(MODEL, device="cpu")
        _col = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)
    return _model, _col


def vector_search(query, k=5):
    model, col = _load()
    q = model.encode(["query: " + query], normalize_embeddings=True)[0].tolist()
    res = col.query(query_embeddings=[q], n_results=min(k, col.count()),
                    include=["documents", "metadatas", "distances"])
    return [{"chunk_id": cid, "page": md["page"], "clause": md["clause"], "text": doc,
             "score": round(1 - dist, 4)}
            for cid, doc, md, dist in zip(res["ids"][0], res["documents"][0],
                                          res["metadatas"][0], res["distances"][0])]


# ---------------- BM25 / 하이브리드 ----------------
import json
import re

CHUNKS_PATH = Path(__file__).resolve().parent / "chunks.jsonl"
CONTENT_TAGS = {"NNG", "NNP", "VV", "VA", "XR", "SL", "SN"}  # 일반·고유명사, 동사·형용사 어간, 어근, 외국어, 숫자
STOP = {"하", "있", "되", "않", "이", "그"}                    # 어느 문장에나 나오는 용언
RRF_K = 60
POOL = 20  # 하이브리드에서 각 검색이 넘기는 후보 수

_kiwi = None
_bm25 = None
_chunks = None


def tokenize(text):
    """kiwipiepy 형태소 분석 후 내용어만 남긴다 (조사·어미·의존명사 제외). '-R/-I' 같은 활용 표시는 뗀다."""
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return [t.form for t in _kiwi.tokenize(text)
            if t.tag.split("-")[0] in CONTENT_TAGS and t.form not in STOP]


def _load_bm25():
    global _bm25, _chunks
    if _bm25 is None:
        from rank_bm25 import BM25Okapi
        _chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8") if l.strip()]
        _bm25 = BM25Okapi([tokenize(c["text"]) for c in _chunks])
    return _bm25, _chunks


def _row(c, score):
    return {"chunk_id": c["chunk_id"], "page": c["page"], "clause": c["clause"], "text": c["text"], "score": score}


def bm25_search(query, k=5):
    """BM25 검색. score = BM25 점수(0보다 큰 것만 반환하므로 k개보다 적을 수 있다)."""
    bm25, chunks = _load_bm25()
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:k]
    return [_row(chunks[i], round(float(scores[i]), 4)) for i in order if scores[i] > 0]


def hybrid_search(query, k=5):
    """BM25 Top-20 + Vector Top-20을 RRF(k=60)로 합친다. score = RRF 점수 = Σ 1/(60+순위)."""
    _, chunks = _load_bm25()
    by_id = {c["chunk_id"]: c for c in chunks}
    rrf = {}
    for ranked in (vector_search(query, POOL), bm25_search(query, POOL)):
        for rank, r in enumerate(ranked, 1):
            rrf[r["chunk_id"]] = rrf.get(r["chunk_id"], 0) + 1 / (RRF_K + rank)
    top = sorted(rrf.items(), key=lambda x: -x[1])[:k]
    return [_row(by_id[cid], round(s, 6)) for cid, s in top]


# ---------------- 리랭킹 ----------------
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CANDIDATES = 20  # 리랭커에 넘기는 하이브리드 후보 수

_reranker = None


def _load_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL, device="cpu")
    return _reranker


def rerank(query, candidates, k=5):
    """(질문, 청크) 쌍을 cross-encoder로 다시 채점해 점수 순으로 k개. score = 리랭커 점수(로짓, 높을수록 관련)."""
    if not candidates:
        return []
    scores = _load_reranker().predict([(query, c["text"]) for c in candidates], show_progress_bar=False)
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])[:k]
    return [{**c, "score": round(float(s), 4)} for c, s in ranked]


def retrieve(query, k=5):
    """하이브리드 후보 20개 -> 리랭커 재채점 -> Top-k. 반환: chunk_id·page·clause·text·score(리랭커 점수)"""
    return rerank(query, hybrid_search(query, CANDIDATES), k)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for r in vector_search(" ".join(sys.argv[1:]) or "스케일링은 1년에 몇 번 받나요?", 3):
        print(r["score"], r["chunk_id"], r["clause"], "|", r["text"][:60].replace("\n", " "))
