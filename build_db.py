"""chunks.jsonl -> multilingual-e5-small 임베딩 -> Chroma(chroma_db, 컬렉션 policy, 코사인 거리)

실행: .\\venv\\Scripts\\python.exe build_db.py   (실행할 때마다 컬렉션을 새로 만든다)
규칙: 문서 임베딩에는 'passage: ' 접두어, 질문은 search.py에서 'query: ' 접두어.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
DB_DIR = ROOT / "chroma_db"
COLLECTION = "policy"
MODEL = "intfloat/multilingual-e5-small"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    rows = [json.loads(l) for l in open(ROOT / "chunks.jsonl", encoding="utf-8") if l.strip()]
    print(f"청크 {len(rows)}개 읽음")

    model = SentenceTransformer(MODEL, device="cpu")
    vecs = model.encode(["passage: " + r["text"] for r in rows], normalize_embeddings=True,
                        batch_size=16, show_progress_bar=False)
    print(f"임베딩 {vecs.shape} 완료 ({MODEL})")

    client = chromadb.PersistentClient(path=str(DB_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[r["chunk_id"] for r in rows],
        documents=[r["text"] for r in rows],  # 접두어 없는 원문을 저장
        embeddings=vecs.tolist(),
        metadatas=[{"page": r["page"], "section": r["section"], "clause": r["clause"]} for r in rows],
    )
    print(f"저장: {DB_DIR} / 컬렉션 '{COLLECTION}' {col.count()}개 (cosine)")


if __name__ == "__main__":
    main()
