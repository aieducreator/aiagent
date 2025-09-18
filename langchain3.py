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

## 3.1 llm 모델 생성
llm = ChatOpenAI(
    model="gpt-4o-mini", 
    temperature=0.7,
    # 아래와 같이 명시적으로 api_key를 전달할 수 있습니다.
    # api_key=openai_api_key
)


## 3.2 프롬프트 생성

'''
# 사용자의 주요 경험과 지원하는 회사/직무를 입력받아 자기소개서의 강점 초안을 작성
'''

# 사용자 프롬프트 생성
user_prompt = """다음 정보를 바탕으로 [회사명]의 [채용 포지션]에 지원하는 자기소개서의 핵심 강점 문단을 작성해주세요.
    강조해야 할 내용은 지원자의 핵심 역량과 성과입니다. 긍정적이고 자신감 있는 어조로 작성해주세요.

    [회사명]: {company_name}
    [채용 포지션]: {position}
    [주요 경험 및 역량]:
    {experience}

    [작성 가이드라인]:
    - 200자 내외로 작성
    - 지원자의 강점이 잘 드러나도록 작성
    - 채용 담당자가 매력을 느낄 수 있도록 작성

    자기소개서 강점 문단:
    """

# 전체 프롬프트 생성
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "당신은 뛰어난 채용 컨설턴트입니다."),
        ("human", user_prompt)
    ]
)

# print(prompt)

## 3.3 출력 형식 정의: 문자열로 결과 받기
output_parser = StrOutputParser()

## 3.4 chain 생성: LCEL 방식
cover_letter_chain = prompt | llm | output_parser
# print(chain)

## 3.5 chain 실행: invoke() 함수 사용

# 사용자 프롬프트 변수 값 설정
user_company = "네이버클라우드"
user_position = "AI 엔지니어"
user_experience = """
- LangChain과 OpenAI API를 활용한 챗봇 개발 프로젝트 참여 (3개월)
- 고객 VOC 데이터 분석 및 자연어 처리 모델 구축 경험 (정확도 90% 달성)
- Python, LangChain, LangGraph, MCP 능숙
"""

# chain 실행: invoke() 함수 사용
response_cover_letter = cover_letter_chain.invoke({
    "company_name": user_company,
    "position": user_position,
    "experience": user_experience
})

# 결과 확인
print(f"생성된 자기소개서 :\n{response_cover_letter}")

