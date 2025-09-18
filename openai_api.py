### 1. 필요한 라이브러리 / 함수 임폴트
import os
from dotenv import load_dotenv
from openai import OpenAI


### 2. 환경 설정 

# .env file에서 환경 변수 불러오기
load_dotenv()

# API Key 불러오기
openai_api_key = os.getenv('OPENAI_API_KEY')


### 3. OpenAI api 함수 호출 -> client 생성
client = OpenAI(api_key=openai_api_key)
# print(client)


### 4. 채팅 완성 기능 api 호출
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {'role':'system', 'content':'당신은 친절하고 정확한 답변을 제공하는 AI 비서입니다'},
        {"role": "user", "content": "대규모 언어 모델에 대해서 알려주세요. 답변은 반드시 최대 50 토큰를 넘으면 안됩니다."},
    ],
    max_tokens=200
)

print(f'응답 확인 : \n{response}')

print('-'*80)

### 5. 생성된 텍스트 추출
text= response.choices[0].message.content
print(text)