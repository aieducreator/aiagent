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
def get_completion(prompt):
    messages = [{"role": "system", "content": "당신은 한글로 된 고객 리뷰에 대한 감성 분석 전문가 입니다."},
     {"role": "user", "content": prompt}]
    response = client.chat.completions.create(
        model='gpt-3.5-turbo',
        messages=messages,
        temperature=0.3,
    )
    return response.choices[0].message.content


### 5. 고객 리뷰 텍스트 생성
customer_review = f"""
바지 밑위가 길고 제 허벅지는 터져나가서 상의를 넣어 입고 가만있을 때 정면모습이 쪼금 애매한 주름이 지네요
그래도 착용감은 편안하고 밝은 바지인데도 부한 느낌도 없어서 마음에 들어요
크림진이 하나도 없어서 고민고민하다 구매했는데 이정도면 만족입니다
다만 허리에 있는 가죽패치가 검정이라 세탁시 이염될까봐 무서운거랑 바지밑단 주름이 좀 자글자글하게 지는 단점은 있어요!
"""


### 6. 사용자 prompt 생성(1) 및 실행

# user_prompt 생성
user_prompt1 = f"""triple backticks로 처리된 한글 text를 분석해서 정답 예시처럼 긍정인지 부정인지를 json 형식으로 제시해 주세요.

정답 예시 :
{{"감성 분석 결과" : "긍정" 또는 "부정"}}

text: ```{customer_review}```
"""

# openai api 함수 실행
response1 = get_completion(user_prompt1)
print(response1)

print('-'*80)


### 7. 사용자 prompt 생성(2) 및 실행

# prompt 생성
user_prompt2 = f"""
다음 고객 리뷰의 내용을 분석하여 긍정 또는 부정으로 감성 분류하고, 해당 분류의
판단 근거가 되는 핵심 키워드들을 추출하여 JSON 형식으로 제시해 주세요

고객 리뷰:
{customer_review}

출력 형식:
아래 JSON 형식을 엄격하게 준수하여 결과를 생성해야 합니다.
{{
  "감성 분석 결과": "긍정" 또는 "부정",
  "판단 근거 키워드": {{
    "긍정": ["키워드1", "키워드2", ...],
    "부정": ["키워드1", "키워드2", ...]
  }}
}}
"""

# openai api 함수 실행
response2 = get_completion(user_prompt2)
print(response2)