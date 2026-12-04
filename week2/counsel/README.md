# 약관 상담 도우미 — 보험 상담사용 멀티턴 RAG 챗봇 (2주차 추가 과제)

콜센터·지점 상담사가 고객과 통화하면서 질문하면, ThePride신한우리아이치아보험PlusⅢ 약관에서 조항을 찾아 **조항·페이지를 인용해** 답하는 웹 서비스.
핵심 원칙: **약관에 근거가 없으면 답하지 않는다.** 근거가 모자라면 되묻거나 보류한다.

## 실행

```powershell
cd week2   # 아래 명령은 모두 week2 폴더에서 실행 (venv·.env는 저장소 최상위)

# 최초 1회: 대회 파이프라인으로 청크와 임베딩을 만든다 (최상위 README '실행 준비' 참고)
..\venv\Scripts\python.exe contest\parse_all.py
..\venv\Scripts\python.exe contest\build_chunks.py
..\venv\Scripts\python.exe contest\build_chunks_v3.py

# 서버 (첫 실행 시 검색 모델 로드에 약 30초)
..\venv\Scripts\python.exe -m uvicorn counsel.main:app --port 8001
# http://localhost:8001  → 상담사 ID 1 또는 2로 로그인 → 왼쪽에서 상담 고객 선택
```

| 명령 | 용도 |
|---|---|
| `python -m counsel.tools` | 검색 도구 3개 단독 테스트 (LLM 없음) |
| `python -m counsel.cli_test C001 "질문1" "질문2"` | 서버 없이 한 대화 실행 |
| `python -m counsel.eval_counsel "메모"` | 멀티턴 평가 36턴 + 기록 (`eval/experiments.csv`) |

환경변수: `ANTHROPIC_API_KEY`(.env), `COUNSEL_EFFORT`(기본 medium), `COUNSEL_THINKING`(기본 off)

## 구조

```
static/ (HTML+JS) ──SSE── main.py (FastAPI: 로그인·고객 선택·세션·로그)
                              └─ agent.py  한 턴 처리
                                   ├─ prompts.py  system 프롬프트(4단계 규칙·Few-shot) + JSON Schema 3개
                                   └─ tools.py   search_policy / get_clause / get_contract
                                         └─ contest/retriever.py (대회 검색 시스템 그대로: chunks_v3 + Hybrid RRF + mmarco 리랭커 + 특약 필터)
```

### 한 턴 = 8단계

| # | 단계 | 구현 | 1주차 기법 |
|---|---|---|---|
| 01 | 입력 | `[상담 고객] [고객 계약] [대화 상태] [최근 대화 3턴] [현재 질문]` 블록으로 user 메시지 구성 | Context Engineering, Markdown 템플릿 |
| 02 | 재작성 | "그럼 2년 지나면요?" → 대화 상태로 생략을 채운 독립 질문 + 일상어→약관 용어 | Prompt Chaining |
| 03 | 의도 분류 | 보장여부·지급조건·면책·절차·계약관리·약관외·인사·불명확 + 되묻기 판단 (02와 한 호출) | Few-shot, Structured Outputs |
| 04 | 약관 검색 | LLM이 `search_policy`·`get_clause`·`get_contract` 호출 여부와 검색어를 정하고 앱이 실행 (최대 4라운드). 고객이 선택돼 있으면 계약은 서버가 반드시 조회 | Function calling |
| 05 | 근거 판정 | 조건별 충족/불충족/정보없음 대조 → 0·1·2점. 0점이면 판정이 준 검색어로 한 번 재검색, 그래도 0점이면 답변 생성 없이 보류 | Rubric, CoT, 정보 부족 처리 |
| 06 | 답변 생성 | 결론·근거(조항, p.쪽)·안내 포인트 마크다운 템플릿 | CoT, Markdown 템플릿 |
| 07 | 구조화 출력 | `{answer, answer_status, citations[{chunk_id, quote…}], state_update}` JSON Schema 고정. **서버가 인용 검증**: 이번 턴 근거의 chunk_id + 인용문 2-gram 90% 이상이 원문에 있어야 통과, 인용 없는 '답변'은 보류로 강등 | Structured Outputs |
| 08 | 화면 | 단계별 진행·도구 호출 표시, 답변 스트리밍, 인용 칩 클릭 → 오른쪽 근거 원문 하이라이트 | 스트리밍 응답(도전), 근거 하이라이트(도전) |

- **Prefix cache:** tools + system(약 6.2K 토큰)을 모든 단계·모든 턴이 공유. 단계마다 바뀌는 건 user 메시지·`tool_choice`·출력 스키마뿐. 평가 36턴 기준 입력의 약 73%를 캐시에서 읽음.
- **고객 범위:** `get_contract`는 입력이 없다. 어느 고객인지는 서버 세션이 정하므로 모델이 다른 고객을 조회할 수 없다. 고객을 바꾸면 대화가 초기화된다.
- **데이터:** `data/customers.json`(가상 고객 3명, 이름 마스킹), `data/counselors.json`(가상 상담사 2명).

## 모델·설정

| 항목 | 값 |
|---|---|
| LLM | `claude-haiku-5-5` (분석·검색·판정·답변 4단계 모두, 평가 채점도 같은 모델) |
| effort / thinking | medium / off (thinking on은 한 턴 38초 → off 16초, 품질 차이 없음) |
| 검색 | multilingual-e5-small + BM25(kiwipiepy) → RRF → mmarco-mMiniLMv2 리랭커, 특약명 필터 |
| 청크 | 대회 chunks_v3 (조 단위 500자, 648개) + 쪽 범위(끝 쪽) 계산 |

## 평가·개선 히스토리

시나리오 12개 × 3턴 = 36턴 (`eval/scenarios.json`): 크라운·임플란트·보철·부담보·미납/부활·청구·청약철회·대리청구·모호한 질문·약관 밖 질문·지시 주입.

| Run | 바꾼 것 | 상태 정확 | 정답 조항 인용 | 답변 점수(0~2) | 2점 비율 | 재작성 | 인용 검증 통과 | 평균 시간 |
|---|---|---|---|---|---|---|---|---|
| v1 | 기준선 (effort low) | 0.917 | 0.871 | 1.03 | 19% | 1.00 | 0.887 | 15.2s |
| v2 | 결론 미루지 않기, 근거 5줄, 날짜 계산 금지, 인사 의도, 인용 검증 완화 (+채점기 쪽번호 버그 수정) | 0.972 | 0.935 | 1.39 | 45% | 0.95 | 0.979 | 15.5s |
| v3 | 일상어→약관 용어 매핑, 계약 항상 조회, 판정에서 계약으로 판단 | 0.972 | 0.968 | 1.36 | 45% | 1.00 | 0.960 | 15.6s |
| **v4** | v3 + effort medium (현재 기본값) | **1.000** | **0.968** | **1.45** | **48%** | **1.00** | **0.982** | **15.2s** |

v2의 답변 점수 상승에는 채점기 수정(쪽 번호를 '지어낸 내용'으로 감점하던 버그) 효과가 섞여 있다. 같은 설정 재실행 흔들림은 ±0.05 정도로 본다.

남은 한계 (v4의 1점 답변들):
- 숫자·조건 일부 누락: 연간 한도, 예외 조건을 다 담지 못함 (근거 5줄 제한과의 트레이드오프)
- 청크의 조항 이름이 합쳐진 청크의 첫 조항이라, 다른 조 내용을 앞 조 이름으로 인용하는 경우
- 경계 날짜 계산 실수 (프롬프트로 금지했지만 가끔 계산함)
