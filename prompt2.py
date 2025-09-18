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


### 4. openai api 실행 함수 정의
def get_completion(prompt, model="gpt-4o-mini"):
    
    messages = [
        {'role':'system', 'content':'당신은 사용자의 요청에 충실하고 정확한 답변을 제공하는 AI 비서입니다'},
        {"role": "user", "content": prompt}
    ]
    
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0
    )
    return response.choices[0].message.content


### 5. 프롬프트 작성 방법2 : 구조화된 결과물 요청하기 

"""
# 목표: 결과물을 json 문자열로 생성하기
"""

# 사용자 프롬프트 생성
user_prompt = """
3개의 가상의 책 제목, 저자, 장르를 생성해 주세요.
아래 키를 사용하여 JSON 형식으로 제공해 주세요:
book_id, title, author, genre.
"""

### 6. openai api 실행
response = get_completion(user_prompt)
print(response)
