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
| run4 | 특약명 필터 + Haiku 5.5 LLM 리랭킹(후보 30) + passage 500자 확장 | 0.8807 / 0.860 / 0.904 |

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
| `itdesk/` | IT 헬프데스크 에이전트 웹 서비스 (1주차 과제, 아래 참고) |

## 1주차 과제: IT 헬프데스크 에이전트 (`itdesk/`)

사내 직원의 IT 문의를 받아 분류 → 정보 추출 → 긴급도 채점 → 답변(필요하면 자산 조회 도구 호출)까지 처리하는 웹 서비스.

```
웹 화면(static/) → FastAPI 백엔드(main.py, SSE 스트리밍) → agent.py
  ① 분류 ② 슬롯 추출 ③ 채점 ④ 답변 + Function calling(lookup_asset 자산 조회)
  · tools + system 프롬프트를 모든 단계에서 고정 → Prefix cache 재사용
  · 대화 상태(슬롯·최근 턴·확인된 사실)만 골라 user 메시지에 넣는 Context Engineering
```

- 프롬프트: `itdesk/prompts.py`, 모델: `claude-haiku-5-5`
- 평가: `eval/` (분류·추출·채점 평가셋과 실험 기록 `eval/results/experiments*.csv`), `devteam/` (개발팀 문의 분류 확장)
- 데이터: `itdesk/data/users.json`, `assets_db.json`은 실습용 가상 직원·자산 데이터이며 이름은 마스킹했습니다 (예: 김*준).

```powershell
.\venv\Scripts\python.exe -m uvicorn itdesk.main:app --port 8000
# 브라우저에서 http://localhost:8000
```

## 실행 준비

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install anthropic python-dotenv fastapi uvicorn docling pymupdf pymupdf4llm chromadb sentence-transformers rank_bm25 kiwipiepy
copy .env.example .env   # ANTHROPIC_API_KEY 값을 채운다. 키는 코드에 쓰지 않고 .env(커밋 제외)에서만 읽는다.
```

**약관 PDF·대회 자료는 저장소에 없습니다.** 과정에서 받은 대회 자료(약관 PDF, `rag_baseline.zip`, `submission_template.json`)를 받아 아래 위치에 둡니다.

| 파일 | 위치 |
|---|---|
| 약관 PDF | `policy.pdf` (저장소 최상위) |
| 대회 질문 템플릿 | `contest/dl/submission_template.json` |

## 대회 파이프라인 실행

```powershell
.\venv\Scripts\python.exe contest\parse_all.py
.\venv\Scripts\python.exe contest\build_chunks.py
.\venv\Scripts\python.exe contest\make_submission.py run2 contest\chunks_v1.jsonl rerank_named
```
