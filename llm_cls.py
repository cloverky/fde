import os
import random

import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

SYSTEM_PROMPT = (
    "당신은 IT 헬프데스크 문의 분류 담당자입니다. "
    "사용자가 보낸 IT 문의가 '장애', '권한', '사용법', '기타' 중 어떤 유형인지 판별하세요. "
    "장애는 시스템이나 장비가 오작동하거나 접속이 안 되는 경우, "
    "권한은 계정, 접근 권한, 승인 요청에 관한 경우, "
    "사용법은 도구나 기능을 어떻게 쓰는지 묻는 경우, "
    "기타는 위 세 가지에 해당하지 않는 경우입니다. "
    "응답은 특별한 형식 없이 자연스러운 문장으로, 분류 결과와 그렇게 판단한 이유를 짧게 말해주세요."
)

SAMPLE_INQUIRIES = [
    "오늘 아침부터 사내 VPN에 접속이 안 돼요. 계속 타임아웃이 나옵니다.",
    "이번에 새 프로젝트에 투입됐는데 공유 드라이브 폴더 접근 권한을 받을 수 있을까요?",
    "구글 캘린더에서 회의실 예약하는 방법을 알려주세요.",
    "회사 메일이 어제부터 전송은 되는데 수신이 전혀 안 됩니다.",
    "퇴사자 계정 대신 팀 공용 계정을 새로 만들고 싶은데 관리자 승인이 필요한가요?",
    "엑셀에서 피벗 테이블 만드는 방법이 궁금합니다.",
    "점심시간에 사무실 와이파이 비밀번호를 바꾸신다고 들었는데 일정이 어떻게 되나요?",
    "노트북 화면이 갑자기 깜빡이고 켜지지 않아요.",
]


def classify(inquiry: str) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": inquiry}],
    )
    return "".join(b.text for b in response.content if b.type == "text")


if __name__ == "__main__":
    inquiry = random.choice(SAMPLE_INQUIRIES)
    print(f"[문의] {inquiry}")
    print(f"[응답] {classify(inquiry)}")
