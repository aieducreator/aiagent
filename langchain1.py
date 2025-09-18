### 필요한 모듈 / 함수 임포트
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


### .env file에서 환경 변수 불러오기
load_dotenv()


# ### API Key 불러오기 (선택 사항)
# 아래 주석을 해제하여 API 키를 직접 변수에 할당할 수도 있습니다.
# openai_api_key = os.getenv("OPENAI_API_KEY")


### chain 생성

# llm 모델 생성
llm = ChatOpenAI(
    model="gpt-4o-mini",
    # 아래와 같이 명시적으로 api_key를 전달할 수 있습니다.
    # api_key=openai_api_key
)
# print(llm)

# 프롬프트 생성
prompt = ChatPromptTemplate.from_messages(
    [
        ("system","당신은 LLM 전문가 입니다. 사용자의 질문에 100글자 이내로 정확하고 간결하게 답변해야 합니다."),
        ("human","{topic}에 대해서 설명해 주세요.")
    ]
)

# 출력 형식 정의: 문자열로 결과 받기
output_parser = StrOutputParser()

# chain 생성: LCEL 방식
chain = prompt | llm | output_parser
# print(chain)

# chain 실행: invoke() 함수 사용
response = chain.invoke({"topic":"양자 컴퓨터"})

# 결과 확인
print(response)

