"""베이스라인 RAG 색인을 eval2/ 에 새로 만든다 (기존 chroma_db·chunks.jsonl은 건드리지 않음).

기존 방식 그대로:
  청킹   쪽 단위로 제n조에서 자른 뒤, 조 안에서 고정 길이 200자 / 겹침 40자 (chunk_compare.py의 함수 재사용)
  메타   page, section(PDF 목차의 관), clause(정규식). 쪽 맨 앞 본문은 '바로 앞 쪽이 표본에 있을 때만' 앞 쪽 마지막 조항을 이어받는다.
  임베딩 multilingual-e5-small (문서 'passage: '), Chroma 컬렉션 policy, 코사인 거리
이 색인은 문제 생성용 리프 청킹(leaf_chunks.jsonl)과 무관하다.

실행: .\\venv\\Scripts\\python.exe eval2\\build_rag.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import chromadb
from sentence_transformers import SentenceTransformer

import chunk_compare as cc  # headings, chunk_structure, fixed_windows, section_of, clause_at

MODEL = "intfloat/multilingual-e5-small"


def main():
    pages = json.load(open(HERE / "pages.json", encoding="utf-8"))["pages"]
    rows, carry, prev = [], "", None
    for p in pages:
        f = HERE / "md" / f"p{p:03d}.md"
        if not f.exists():
            continue
        text = cc.html.unescape(cc.re.sub(r"<!--.*?-->", "", f.read_text(encoding="utf-8"))).strip()
        if not text:
            continue
        if prev != p - 1:  # 앞 쪽이 표본에 없으면 이어받을 조항을 모른다
            carry = ""
        hs = cc.headings(text)
        n = 0
        for seg_start, seg in cc.chunk_structure(text):
            clause = cc.clause_at(hs, seg_start) or carry
            for _, c in cc.fixed_windows(seg):
                n += 1
                rows.append({"chunk_id": f"p{p:03d}-{n:03d}", "text": c.strip(), "page": p,
                             "section": cc.section_of(p), "clause": clause})
        carry = hs[-1][1] if hs else carry
        prev = p
    with open(HERE / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"청크 {len(rows)}개 ({len({r['page'] for r in rows})}쪽), clause 비어 있음 {sum(not r['clause'] for r in rows)}개")

    model = SentenceTransformer(MODEL, device="cpu")
    vecs = model.encode(["passage: " + r["text"] for r in rows], normalize_embeddings=True,
                        batch_size=16, show_progress_bar=False)
    client = chromadb.PersistentClient(path=str(HERE / "chroma_db"))
    if "policy" in [c.name for c in client.list_collections()]:
        client.delete_collection("policy")
    col = client.create_collection("policy", metadata={"hnsw:space": "cosine"})
    for i in range(0, len(rows), 500):  # Chroma 배치 한도 때문에 나눠서 넣는다
        part, v = rows[i:i + 500], vecs[i:i + 500]
        col.add(ids=[r["chunk_id"] for r in part], documents=[r["text"] for r in part], embeddings=v.tolist(),
                metadatas=[{"page": r["page"], "section": r["section"], "clause": r["clause"]} for r in part])
    print(f"저장: {HERE / 'chroma_db'} / policy {col.count()}개 (cosine)")


if __name__ == "__main__":
    main()
