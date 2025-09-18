### 1. 필요한 모듈 / 함수 임포트
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


### 2. 환경 설정 

# .env file에서 환경 변수 불러오기 
load_dotenv()

# ### API Key 불러오기 (선택 사항)
# 아래 주석을 해제하여 API 키를 직접 변수에 할당할 수도 있습니다.
# openai_api_key = os.getenv("OPENAI_API_KEY")


### 3. chain 생성

# llm 모델 생성
llm = ChatOpenAI(
    model="gpt-4o-mini", 
    temperature=0.7,
    # 아래와 같이 명시적으로 api_key를 전달할 수 있습니다.
    # api_key=openai_api_key
)
# print(llm)

# 프롬프트 생성

'''
# 한글로 작성된 고객 리뷰의 감성을 긍정 또는 부정 또는 중립으로 분석
'''

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "당신은 한글로 작성된 고객 리뷰의 감성을 긍정 또는 부정 또는 중립으로 분석하는 뛰어난 분석가 입니다."),
        ("human", """다음 한글로 작성된 고객 리뷰의 감성을 분석해서 결과를 긍정 또는 부정 또는 중립으로 제시해 주세요.
        고객 리뷰: {review}.""")
    ]
)

# print(prompt)

# 출력 형식 정의: 문자열로 결과 받기
output_parser = StrOutputParser()

# chain 생성: LCEL 방식
sentiment_chain = prompt | llm | output_parser
# print(chain)

# chain 실행: invoke() 함수 사용
response = sentiment_chain.invoke({
    "review":"""귀여워요 근데 발목 개두꺼워 보여요 그래서 살짝 통짜인간 같긴한데 뭐 원래 다리가 얇지가 않아서..
    암튼 길이도 생각보다 많이 길었고 두꺼워서 따뜻함 스타킹 신었음에도 흘러내림"""
})

# 결과 확인
print(response)

