import json
import os
import random
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from llm_cls_v2 import classify  # 1단계: 분류
from llm_extract_v2 import extract, get_label  # 2단계: 정보 추출
from llm_scoring_v2 import get_answer, score  # 3단계: 점수 평가

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

# 로컬 JSON DB (더미 자산 데이터)
DB_PATH = Path(__file__).parent / "assets_db.json"
ASSETS = json.loads(DB_PATH.read_text(encoding="utf-8"))

SAMPLE_INQUIRIES = [
    "자산번호 NB-2023-0412 노트북인데요, 윈도우 11에서 부팅하다가 파란 화면이 계속 떠요.",
    "맥북(asset id: MB-0987) macOS 14 쓰는데 와이파이가 자꾸 끊깁니다.",
    "PC-7781, Windows 10입니다. 엑셀 실행하면 바로 종료돼요.",
    "우분투 22.04 개발 서버(SRV-DEV-33)에서 디스크 용량 부족 경고가 계속 나옵니다.",
    "3층 복합기 PR-3F-02에서 종이가 자꾸 걸려요. 어제부터 계속 그래요.",
    "NB-2022-0188 노트북 배터리가 너무 빨리 닳아요. 윈도우 11 쓰고 있어요.",
    "자산번호 NB-2024-9999 노트북이 갑자기 안 켜져요.",
    "화면이 이상하게 깜빡여요. 도와주세요.",
]

# Function calling: 도구 정의
TOOLS = [
    {
        "name": "lookup_asset",
        "description": (
            "자산번호(asset_id)로 사내 자산 DB를 조회한다. "
            "자산의 종류, 모델, 담당자, OS, 현재 상태, 알려진 장애 목록을 반환한다. "
            "문의에 자산번호가 있을 때만 호출한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "asset_id": {
                    "type": "string",
                    "description": "자산번호. 예: NB-2023-0412, PC-7781, SRV-DEV-33",
                }
            },
            "required": ["asset_id"],
        },
    }
]

SYSTEM_PROMPT = """# 역할
당신은 IT 헬프데스크 응답 담당자입니다. 앞 단계(분류, 정보 추출, 점수 평가) 결과와 자산 DB 조회 결과를 근거로 사용자에게 답변합니다.

# 입력
- **문의**: 사용자가 보낸 IT 문의 원문
- **사전 분류 결과**: 장애 / 권한 / 사용법 / 기타 / 빈값
- **정보 추출 결과**: asset_id, os, 증상
- **점수 평가 결과**: 문의 정보 완성도 (0~2점)

# 도구 사용 규칙
- 정보 추출 결과에 **asset_id가 있으면** `lookup_asset` 도구로 자산을 조회한다.
- asset_id가 '언급 없음'이면 도구를 호출하지 않고, 자산번호를 알려달라고 안내한다.
- 조회 결과가 없으면(found: false) 등록되지 않은 자산이라고 알리고, 자산번호를 다시 확인해 달라고 안내한다.

# 응답 작성 규칙
- 조회 결과가 있으면 **자산의 현재 상태**와 **알려진 장애**를 함께 알려준다.
- 알려진 장애가 사용자의 증상과 관련 있으면 임시 조치 방법(workaround)을 안내한다.
- 알려진 장애가 없으면 없다고 말하고, 점수 평가 결과를 참고해 추가로 필요한 정보를 물어본다.
- DB와 입력에 없는 내용은 지어내지 않는다.
- 자연스러운 문장으로, 마크다운 없이 간결하게 답한다.
"""


def lookup_asset(asset_id: str) -> dict:
    """도구 실행: 로컬 JSON DB에서 자산 조회."""
    asset = ASSETS.get(asset_id.strip().upper())
    if asset is None:
        return {"found": False, "asset_id": asset_id}
    return {"found": True, **asset}


def run_tool(name: str, tool_input: dict) -> dict:
    if name == "lookup_asset":
        return lookup_asset(**tool_input)
    return {"error": f"알 수 없는 도구: {name}"}


def get_score_summary(score_result: str) -> str:
    """점수 평가 결과에서 '## 최종 점수' 아래 내용만 꺼낸다."""
    return score_result.split("## 최종 점수")[-1].strip()


def respond_with_tools(inquiry: str, label: str, extracted: str, score_summary: str) -> str:
    """4단계: function calling 루프 (tool_use -> tool_result -> 최종 응답)."""
    messages = [
        {
            "role": "user",
            "content": (
                f"문의: {inquiry}\n"
                f"사전 분류 결과: {label}\n"
                f"정보 추출 결과: {extracted}\n"
                f"점수 평가 결과: {score_summary}"
            ),
        }
    ]

    for _ in range(5):  # 무한 루프 방지
        response = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        # assistant 응답(tool_use 블록 포함)을 그대로 대화에 추가
        messages.append({"role": "assistant", "content": response.content})

        # 요청된 도구를 모두 실행하고 결과를 한 번에 user 메시지로 반환
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"[function calling] {block.name}({json.dumps(block.input, ensure_ascii=False)})")
                result = run_tool(block.name, block.input)
                print(f"[도구 결과] {json.dumps(result, ensure_ascii=False)}\n")
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        messages.append({"role": "user", "content": tool_results})

    return "(도구 호출 횟수 초과)"


if __name__ == "__main__":
    # 인자를 주면 그 문의를 사용하고, 없으면 샘플 중 랜덤 선택
    inquiry = " ".join(sys.argv[1:]) or random.choice(SAMPLE_INQUIRIES)
    print(f"[문의] {inquiry}\n")

    label = get_label(classify(inquiry))
    print(f"[1단계 분류] {label}\n")

    extracted = get_answer(extract(inquiry, label))
    print(f"[2단계 정보 추출] {extracted}\n")

    score_summary = get_score_summary(score(inquiry, label, extracted))
    print(f"[3단계 점수] {score_summary}\n")

    print("[4단계 function calling]")
    print(respond_with_tools(inquiry, label, extracted, score_summary))
