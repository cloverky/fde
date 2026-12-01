import os

import anthropic
from dotenv import load_dotenv

# .env 파일의 ANTHROPIC_API_KEY 를 읽어옵니다.
load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=1024,
    messages=[{"role": "user", "content": "안녕하세요"}],
)

for block in response.content:
    if block.type == "text":
        print(block.text)
