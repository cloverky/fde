# fde — LLM·RAG 실습 모음

하이미디어 AI심화과정에서 진행한 LLM API·평가·RAG 실습 코드입니다. 모든 Claude API 호출은 `claude-haiku-5-5`를 사용합니다.

## 보험 약관 RAG 검색 대회 (`contest/`)

치아보험 약관 PDF(294쪽)에서 질문마다 근거 passage Top-5를 찾는 검색 대회. 주 지표 MRR@5.

```
Docling 파싱(CPU, OCR 없음) → 목차·빈 쪽 제거 → 조(제n조) 단위 500자 청킹(150자 미만 병합)
→ 특약명·조항 머리말은 임베딩용에만 → e5-small Vector + BM25(kiwipiepy) → RRF → Cross-encoder 리랭킹
→ 질문에 특약 이름이 있으면 그 특약 안에서만 검색
```

| Run | 바꾼 것 | 리더보드 MRR@5 / Hit@1 / Hit@5 |
|---|---|---|
| baseline | pymupdf4llm 500자 청킹 + Vector | 0.5321 / 0.440 / 0.680 |
| run1 | 조 단위 청킹 + Hybrid + 리랭커 | 0.7381 / 0.668 / 0.848 |

변경 내용과 로컬·리더보드 점수 전체는 [`contest/RUNS.md`](contest/RUNS.md).

| 파일 | 역할 |
|---|---|
| `parse_all.py` | 약관 전체를 쪽 단위 Markdown으로 파싱 |
| `build_chunks.py` | 조 단위 청킹 + 메타데이터(소속 관/특약, 조항, 쪽) |
| `retriever.py` | Vector / BM25 / Hybrid / Rerank / 특약명 필터 검색 |
| `make_eval.py` | 쪽 원문에서 자체 평가 질문 생성 (Haiku 5.5, 로컬 전용) |
| `local_eval.py` | 대회 채점 방식(근거 2-gram 70%)으로 로컬 채점 |
| `make_submission.py` | 제출 파일 생성 + 형식 검사 + 점검 페이지 |

대회 규칙에 따라 약관 PDF, 대회 평가 질문, 제출 파일, 자체 평가셋은 저장소에 넣지 않았습니다.

## 그 밖의 실습

| 경로 | 내용 |
|---|---|
| `pdf_parser_compare.py` | pymupdf4llm · Docling · MarkItDown 파서 비교 |
| `chunk_compare.py` | 고정 길이 · 재귀 분할 · 문서 구조 청킹 비교 |
| `search.py`, `server.py`, `search_demo.html` | Chroma 벡터 검색 + BM25 하이브리드 + 리랭킹, 검색 데모 |
| `answer.py` | 검색 근거로 답하는 답변기 (구조화 출력, 인용 검사, 보류 규칙) |
| `evaluate.py`, `eval2/` | Recall@5 · MRR · LLM-as-a-Judge 평가와 원인 분석 |
| `llm_*.py`, `eval/`, `devteam/` | 분류·추출·채점 프롬프트 실습과 평가 |
| `itdesk/` | IT 헬프데스크 에이전트 실습 |

## 실행

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install anthropic python-dotenv docling pymupdf pymupdf4llm chromadb sentence-transformers rank_bm25 kiwipiepy
# .env 에 ANTHROPIC_API_KEY=... (질문 생성·답변기에만 필요)
.\venv\Scripts\python.exe contest\parse_all.py
.\venv\Scripts\python.exe contest\build_chunks.py
.\venv\Scripts\python.exe contest\make_submission.py run2 contest\chunks_v1.jsonl rerank_named
```
