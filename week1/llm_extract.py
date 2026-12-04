import os
import random

import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

SAMPLE_INQUIRIES = [
    "자산번호 NB-2023-0412 노트북인데요, 윈도우 11에서 부팅하다가 파란 화면이 계속 떠요.",
    "맥북(asset id: MB-0987) macOS 14 쓰는데 와이파이가 자꾸 끊깁니다.",
    "프린터가 안 나와요. 어제부터 그래요.",
    "PC-7781, Windows 10입니다. 엑셀 실행하면 바로 종료돼요.",
    "우분투 22.04 개발 서버(SRV-DEV-33)에서 디스크 용량 부족 경고가 계속 나옵니다.",
    "VPN 접속이 안 돼요. OS는 윈도우인데 버전은 잘 모르겠어요.",
]


def extract(inquiry: str) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=1024,
        system="IT 문의에서 asset_id, os, 증상을 추출해서 자연어로 알려주세요. 문의에 없는 정보는 '언급 없음'이라고 하세요.",
        messages=[{"role": "user", "content": inquiry}],
    )
    return "".join(b.text for b in response.content if b.type == "text")


if __name__ == "__main__":
    inquiry = random.choice(SAMPLE_INQUIRIES)
    print(f"[문의] {inquiry}")
    print(f"[결과] {extract(inquiry)}")
