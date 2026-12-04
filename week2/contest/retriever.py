"""대회용 검색기: 청크 파일 하나를 받아 Vector / BM25 / Hybrid(RRF) / Hybrid+Rerank 검색.

  임베딩  intfloat/multilingual-e5-small, 문서 'passage: '+embed_text, 질문 'query: ' (정규화, 코사인=내적)
  BM25    rank_bm25 BM25Okapi + kiwipiepy 내용어 (search.py와 같은 토큰화)
  RRF     k=60, 각 방식 Top-N 후보
  리랭커  cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (질문, embed_text)
임베딩은 청크 파일 옆에 .npy로 캐시한다. 반환: [{chunk_id, label, clause, page, text, score}]
"""
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
RERANK_N = int(os.environ.get("RERANK_N", "20"))   # 리랭커에 넘길 Hybrid 후보 수
TAGS = {"NNG", "NNP", "VV", "VA", "XR", "SL", "SN"}
STOP = {"하", "있", "되", "않", "이", "그"}
_models = {}


def _embedder():
    if "e" not in _models:
        from sentence_transformers import SentenceTransformer
        _models["e"] = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _models["e"]


def _kiwi():
    if "k" not in _models:
        from kiwipiepy import Kiwi
        _models["k"] = Kiwi()
    return _models["k"]


def tokenize(text):
    return [t.form for t in _kiwi().tokenize(text) if t.tag in TAGS and t.form not in STOP]


class Retriever:
    def __init__(self, chunks_path):
        self.path = Path(chunks_path)
        self.chunks = [json.loads(l) for l in open(self.path, encoding="utf-8")]
        cache = self.path.with_suffix(".e5.npy")
        if cache.exists() and np.load(cache).shape[0] == len(self.chunks):
            self.emb = np.load(cache)
        else:
            self.emb = _embedder().encode(["passage: " + c["embed_text"] for c in self.chunks],
                                          normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            np.save(cache, self.emb)
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in self.chunks])

    # ── 특약명 필터 (run2) ─────────────────────────────
    # 질문에 특약 이름이 있으면 그 특약 소속 청크만 후보로 쓴다 (대회: 특약 지정 질문은 그 특약 조항만 정답)
    ALIASES = {
        "보철치료보장특약": ["보철치료보장특약"],
        "크라운치료보장특약": ["크라운치료보장특약"],
        "특정임플란트치조골이식술치료보장특약": ["특정임플란트치조골이식술치료보장특약", "임플란트치조골이식술치료보장특약"],
        "보험금 대리청구 지정서비스특약": ["대리청구지정서비스특약", "대리청구서비스특약"],
        "신한단체취급보험료할인특약": ["단체취급보험료할인특약"],
        "장애인전용보험전환특약": ["장애인전용보험전환특약"],
        "특정신체부위·질병보장제한부 인수특약": ["특정신체부위질병보장제한부인수특약", "특정신체부위"],
        "표준하체인수특약": ["표준하체인수특약"],
    }

    def named_label(self, q):
        """질문에서 특약 이름을 찾아 해당 label(PDF 목차 이름)을 돌려준다. 없거나 둘 이상이면 None."""
        qn = q.replace(" ", "").replace("·", "")
        found = {k for k, al in self.ALIASES.items() if any(a.replace("·", "") in qn for a in al)}
        if len(found) != 1:
            return None
        key = found.pop().replace(" ", "").replace("·", "")
        labels = {c["label"] for c in self.chunks if c["label"].replace(" ", "").replace("·", "").startswith(key)}
        return labels.pop() if len(labels) == 1 else None

    def _mask(self, label):
        return None if label is None else np.array([c["label"] == label for c in self.chunks])

    def _out(self, idx, scores):
        return [{**{k: self.chunks[i][k] for k in ("chunk_id", "label", "clause", "page", "text")}, "score": float(s)}
                for i, s in zip(idx, scores)]

    def vector(self, q, k=5, label=None):
        qv = _embedder().encode(["query: " + q], normalize_embeddings=True)[0]
        s = self.emb @ qv
        m = self._mask(label)
        if m is not None:
            s = np.where(m, s, -np.inf)
        idx = [i for i in np.argsort(-s)[:k] if np.isfinite(s[i])]
        return self._out(idx, s[idx])

    def bm25_search(self, q, k=5, label=None):
        s = self.bm25.get_scores(tokenize(q))
        m = self._mask(label)
        if m is not None:
            s = np.where(m, s, -np.inf)
        idx = [i for i in np.argsort(-s)[:k] if np.isfinite(s[i])]
        return self._out(idx, s[idx])

    def rerank_named(self, q, k=5, n=None):
        """run2: 특약명이 있으면 그 특약 안에서만 Hybrid 후보를 뽑아 리랭킹, 없으면 rerank와 같다."""
        return self.rerank(q, k, n or RERANK_N, label=self.named_label(q))

    def hybrid(self, q, k=5, n=20, rrf_k=60, label=None):
        rank = {}
        for res in (self.vector(q, n, label), self.bm25_search(q, n, label)):
            for r, c in enumerate(res, 1):
                rank[c["chunk_id"]] = rank.get(c["chunk_id"], 0) + 1 / (rrf_k + r)
        ids = sorted(rank, key=rank.get, reverse=True)[:k]
        pos = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        return self._out([pos[i] for i in ids], [rank[i] for i in ids])

    def rerank(self, q, k=5, n=None, label=None):
        n = n or RERANK_N
        if "r" not in _models:
            from sentence_transformers import CrossEncoder
            _models["r"] = CrossEncoder(RERANK_MODEL, device="cpu", max_length=512)
        cand = self.hybrid(q, n, label=label)
        pos = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        s = _models["r"].predict([(q, self.chunks[pos[c["chunk_id"]]]["embed_text"]) for c in cand])
        order = np.argsort(-s)[:k]
        return [{**cand[i], "score": float(s[i])} for i in order]
