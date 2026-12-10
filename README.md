# fde — 하이미디어 AI심화과정 실습

모든 Claude API 호출은 `claude-haiku-5-5`를 사용합니다.

| 주차 | 폴더 | 내용 |
|---|---|---|
| 1주차 | [`week1/`](week1/) | LLM API · 프롬프트(분류·추출·채점) · 평가 · **IT 헬프데스크 에이전트** |
| 2주차 | [`week2/`](week2/) | RAG(파싱·청킹·하이브리드 검색·리랭킹·평가) · **보험 약관 검색 대회** · **상담 RAG 챗봇** |
| 3주차 | [`week3/`](week3/) | 숙제: **프로젝트·일정관리 업무의 Agent 기반 AI 전환** 기획 (기존 프로세스 정의 · Agent·Tool 설계) |

## 실행 준비 (공통)

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install anthropic python-dotenv fastapi uvicorn docling pymupdf pymupdf4llm chromadb sentence-transformers rank_bm25 kiwipiepy
copy .env.example .env   # ANTHROPIC_API_KEY 값을 채운다. 키는 코드에 쓰지 않고 .env(커밋 제외)에서만 읽는다.
```

`venv`와 `.env`는 저장소 최상위에 하나만 두고, 각 주차 폴더에서 `..\venv\Scripts\python.exe`로 실행합니다. 자세한 실행 방법은 주차별 README에 있습니다.
