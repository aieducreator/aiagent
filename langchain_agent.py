### 1. 필요한 라이브러리 / 함수 임폴트
import os
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_tavily import TavilySearch
from langchain.tools import tool
from dotenv import load_dotenv


### 2. 환경 설정 

# .env file에서 환경 변수 불러오기
load_dotenv()

# ### API Key 불러오기 (선택 사항)
# 아래 주석을 해제하여 API 키를 직접 변수에 할당할 수도 있습니다.
# tavily_api_key = os.getenv("TAVILY_API_KEY")
# openai_api_key = os.getenv("OPENAI_API_KEY")


### 3. LLM 생성 
llm = ChatOpenAI(
    model="gpt-4o-mini",  
    temperature=0,
    # 아래와 같이 명시적으로 api_key를 전달할 수 있습니다.
    # api_key=openai_api_key  
)


### 4. 검색 도구(Tools) 정의 
search_tool = TavilySearch(
    max_results=3,
    # 아래와 같이 명시적으로 api_key를 전달할 수 있습니다.
    # tavily_api_key=tavily_api_key
)


### 5. 계산을 위한 파이썬 실행 도구 정의
@tool
def python_calculator(code: str) -> str:
    """
    주어진 파이썬 코드를 실행하고 그 결과를 반환합니다.
    간단한 수학 계산이나 코드 실행에 사용하세요.    
    """
    try:        
        return str(eval(code))
    except Exception as e:
        return f"Error: {e}"


### 6. 사용할 도구 목록 생성: 웹 검색과 계산기만 포함하여 에이전트의 선택을 돕습니다.
tools = [search_tool, python_calculator]


### 7. 프롬프트 템플릿 정의 

""" 
# 이 프롬프트는 LLM에게 어떻게 생각하고 행동(도구 사용)할지 지시하는 내용이 포함되어 있습니다.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use the available tools to answer questions. The answer must be in Korean."),
    ("user", "{input}"),
    ("placeholder", "{agent_scratchpad}") # 에이전트의 중간 생각 및 행동 저장용 플레이스홀더
])


### 8. 에이전트 생성 
agent = create_openai_tools_agent(llm, tools, prompt)


### 9. 에이전트 실행기(AgentExecutor) 생성 및 실행 

# 에이전트 실행기(AgentExecutor) 생성 
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    # 파싱 에러가 반복될 경우를 대비해 최대 반복 횟수를 조정할 수 있습니다.
    max_iterations=10
)

# 사용자 질문 생성
input_question = (
    "2025년도 양재 꽃시장에서 장미 한 단의 가격은 얼마인가요\n"
    "그리고 이 가격에 마진을 5%를 추가하려면 최종 판매 가격을 얼마로 책정해야 합니까?"
)

# 에이전트 실행
result = agent_executor.invoke({"input": input_question})

# 결과 출력
print("\n--- 최종 결과 ---")
print(result['output'])
