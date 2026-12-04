# 1주차 — LLM API · 프롬프트 · 평가 · IT 헬프데스크 에이전트

하이미디어 AI심화과정 1주차 실습과 과제. 모든 Claude API 호출은 `claude-haiku-5-5`.

## 과제: IT 헬프데스크 에이전트 (`itdesk/`)

사내 직원의 IT 문의를 받아 분류 → 정보 추출 → 긴급도 채점 → 답변(필요하면 자산 조회 도구 호출)까지 처리하는 웹 서비스.

```
웹 화면(static/) → FastAPI 백엔드(main.py, SSE 스트리밍) → agent.py
  ① 분류 ② 슬롯 추출 ③ 채점 ④ 답변 + Function calling(lookup_asset 자산 조회)
  · tools + system 프롬프트를 모든 단계에서 고정 → Prefix cache 재사용
  · 대화 상태(슬롯·최근 턴·확인된 사실)만 골라 user 메시지에 넣는 Context Engineering
```

- 프롬프트: `itdesk/prompts.py`
- 평가: `eval/` (분류·추출·채점 평가셋과 실험 기록 `eval/results/experiments*.csv`), `devteam/` (개발팀 문의 분류 확장)
- 데이터: `itdesk/data/users.json`, `assets_db.json`은 실습용 가상 직원·자산 데이터이며 이름은 마스킹했습니다 (예: 김*준).

```powershell
cd week1
..\venv\Scripts\python.exe -m uvicorn itdesk.main:app --port 8000
# 브라우저에서 http://localhost:8000
```

## 실습

| 파일 | 내용 |
|---|---|
| `llm_api_test.py` | Claude API 첫 호출 |
| `llm_cls.py` → `_v2` → `_v3` | 문의 분류 프롬프트 개선 (Few-shot, 구조화 출력) |
| `llm_extract.py` → `_v2` | 정보 추출 (분류 결과를 이어받는 Prompt Chaining) |
| `llm_scoring.py` → `_v2` | 긴급도 채점 (Rubric) |
| `llm_fc.py` | 분류 → 추출 → 채점 → Function calling(`assets_db.json` 자산 조회) 연결 |
| `eval/` | 분류·추출·채점 평가셋, 실행기, 실험 기록 |
| `devteam/` | 개발팀 문의 분류로 확장한 평가 |

실행 준비(venv, `.env`)는 [저장소 최상위 README](../README.md) 참고.
