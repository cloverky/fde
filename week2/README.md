# 2주차 — RAG · 보험 약관 검색 대회 · 상담 RAG 챗봇

하이미디어 AI심화과정 2주차 실습과 과제. 모든 Claude API 호출은 `claude-haiku-5-5`.
아래 명령은 모두 `week2` 폴더에서 실행한다 (venv·`.env`는 저장소 최상위).

## 1. 보험 약관 RAG 검색 대회 (`contest/`)

치아보험 약관 PDF(294쪽)에서 질문마다 근거 passage Top-5를 찾는 검색 대회. 주 지표 MRR@5.

| Run | 바꾼 것 | 리더보드 MRR@5 / Hit@1 / Hit@5 |
|---|---|---|
| baseline | pymupdf4llm 500자 청킹 + Vector | 0.532 / 0.440 / 0.680 |
| run1 | Docling 파싱, 조(제n조) 단위 청킹 + Hybrid(Vector+BM25, RRF) + 리랭커 | 0.738 / 0.668 / 0.848 |
| run4 | 특약명 필터 + Haiku LLM 리랭킹(후보 30, 순서 섞어 3회 합산) | 0.881 / 0.860 / 0.904 |
| run7 | 목차로 잘못 버린 3~5쪽 복구 | 0.912 / 0.896 / 0.928 |
| run13 | 채점식 재현 → Haiku 근거 인용 + 250자 창 2개 이어붙이기 (인용 3회 합산) | 0.936 / 0.928 / 0.944 |
| **run16 (최종)** | 실패 문항 분석: 후보 소속 표시 + 일상어→약관 용어 재검색 | **0.975 / 0.968 / 0.984** |

변경 내용과 로컬·리더보드 점수 전체(run0~17)는 [`contest/RUNS.md`](contest/RUNS.md).

```powershell
..\venv\Scripts\python.exe contest\parse_all.py
..\venv\Scripts\python.exe contest\build_chunks.py
..\venv\Scripts\python.exe contest\make_submission.py run2 contest\chunks_v1.jsonl rerank_named
```

대회 규칙에 따라 약관 PDF, 대회 평가 질문, 제출 파일, 자체 평가셋, 약관 원문이 들어간 중간 산출물은 저장소에 넣지 않았다.

## 2. 상담 RAG 챗봇 (`counsel/`)

상담사가 통화 중에 질문하면 약관 조항·쪽을 인용해 답하는 멀티턴 RAG 웹 서비스. 대회 검색 엔진을 그대로 도구로 쓴다.
원칙: **약관에 근거가 없으면 답하지 않는다** (근거 판정 0점이면 보류, 인용은 서버가 원문과 대조해 검증).

| 평가 (12개 시나리오 × 3턴) | v1 | v4 |
|---|---|---|
| 정답 조항 인용 | 0.871 | 0.968 |
| 답변·되묻기·보류 판단 | 0.917 | 1.000 |
| 답변 점수 (0~2) | 1.03 | 1.45 |

```powershell
..\venv\Scripts\python.exe -m uvicorn counsel.main:app --port 8001
# http://localhost:8001 → 상담사 ID 1 또는 2로 로그인
```

자세한 구조와 개선 기록은 [`counsel/README.md`](counsel/README.md).

## 3. RAG 실습

| 파일 | 내용 |
|---|---|
| `pdf_parser_compare.py` | pymupdf4llm · Docling · MarkItDown 파서 비교 |
| `chunk_compare.py` | 고정 길이 · 재귀 분할 · 문서 구조 청킹 비교 |
| `build_db.py`, `search.py`, `server.py`, `search_demo.html` | Chroma 벡터 검색 + BM25 하이브리드 + 리랭킹, 검색 데모 |
| `hybrid_compare.py`, `rerank_compare.py` | 검색 방식·리랭킹 비교 |
| `answer.py`, `answer_review.py` | 검색 근거로 답하는 답변기 (구조화 출력, 인용 검사, 보류 규칙) |
| `build_eval_set.py`, `evaluate.py`, `eval_report.py`, `eval2/` | Recall@5 · MRR · LLM-as-a-Judge 평가와 원인 분석 |

## 준비물

**약관 PDF·대회 자료는 저장소에 없다.** 과정에서 받은 자료를 아래 위치에 둔다.

| 파일 | 위치 |
|---|---|
| 약관 PDF | `week2/policy.pdf` |
| 대회 질문 템플릿 | `week2/contest/dl/submission_template.json` |

venv와 `.env` 준비는 [저장소 최상위 README](../README.md) 참고.
