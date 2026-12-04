import os
import random

import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

SAMPLE_INQUIRIES = [
    "안 돼요",
    "엑셀이 이상해요. 도와주세요.",
    "VPN 접속이 안 됩니다. 오늘 아침부터 계속 타임아웃이 나요.",
    "윈도우 11 노트북에서 사내 VPN(GlobalProtect) 접속 시 '연결 시간 초과' 오류가 나옵니다. "
    "어제 오후 3시까지는 정상이었고, 집 와이파이와 모바일 핫스팟 둘 다 동일합니다. 재부팅은 해봤습니다.",
    "메일 설정 어떻게 하나요?",
    "공유 드라이브 접근 권한 신청합니다. 마케팅팀 홍길동, 신규 캠페인 프로젝트 자료 열람 목적이며 팀장 승인 완료했습니다.",
    "프린터가 안 나와요",
    "슬랙에서 특정 채널 알림만 끄고 싶은데 방법이 있나요?",
]


def score(inquiry: str) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"다음 문의의 정보 완성도를 0~2점으로 판정해줘.\n\n{inquiry}",
            }
        ],
    )
    return "".join(b.text for b in response.content if b.type == "text")


if __name__ == "__main__":
    inquiry = random.choice(SAMPLE_INQUIRIES)
    print(f"[문의] {inquiry}")
    print(f"[결과] {score(inquiry)}")
