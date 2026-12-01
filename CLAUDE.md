# 프로젝트 규칙

## LLM API 사용
- 개발 시 Claude API 호출은 전부 Haiku 5.5 모델(`claude-haiku-5-5`)만 사용한다.
- 다른 모델(Opus, Sonnet 등)로 바꾸지 않는다.
- API 키는 `.env`의 `ANTHROPIC_API_KEY`에서 읽는다. 코드에 직접 쓰지 않는다.
- Python 코드는 프로젝트의 `venv` 가상환경에서 실행한다.
