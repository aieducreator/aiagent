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
        {'role':'system', 'content':'당신은 길고 장황한 텍스트를 핵심 내용으로 요약하는 전문가이며, 답변은 항상 정확해야 합니다'},
        {"role": "user", "content": prompt}
    ]
    
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0
    )
    return response.choices[0].message.content


### 5. 프롬프트 작성 방법1 : 구분 기호 사용하기 

"""
# 구분 기호는 ```, < >와 같이 다양할 수 있음
# 목표: 문단 내용 요약
# 실습 내용: 구분 기호를 사용하지 않는 경우와 사용하는 경우의 결과 값의 차이 확인
"""

## 5.1 텍스트 데이터 생성
text = """
모델에게 원하는 것을 가능한 한 명확하고 구체적으로 지시하여 표현해야 합니다.
이렇게 하면 모델이 원하는 결과물을 도출하도록 안내하고, 관련 없거나 잘못된 응답을 
받을 가능성을 줄일 수 있습니다.명확한 프롬프트를 작성하는 것과 짧은 프롬프트를 
작성하는 것을 혼동하지 마세요. 많은 경우, 더 긴 프롬프트가 모델에게 더 많은 명확성과 
맥락을 제공하여 더 상세하고 적절한 결과물을 도출할 수 있습니다.
"""

## 5.2 case1 : 문단 내용 요약 - 구분 기호 사용(X)

# 프롬프트 생성
prompt1 = f"""
텍스트를 한 문장으로 요약하세요.
{text}
"""

# openai api 실행
response1 = get_completion(prompt1)
print(response1)

print('-'*80)

## 5.3 case2 : 문단 내용 요약 - 구분 기호 사용(O)

# 프롬프트 생성
prompt2 = f"""
트리플 백틱으로 구분된 텍스트를 하나의 문장으로 요약합니다.
```{text}```
"""

# openai api 실행
response2 = get_completion(prompt2)
print(response2)

print('-'*80)

## 5.4 case3 : 문단 내용 요약 - 구분 기호 사용(O)

# 프롬프트 생성
prompt3 = f"""
괄호로 묶인 텍스트를 한 문장으로 요약하세요.
<{text}>
"""

# openai api 실행
response3 = get_completion(prompt3)
print(response3)