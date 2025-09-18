### 1. 필요한 함수 임포트
from dotenv import load_dotenv
from langchain_tavily import TavilySearch


### 2. API Key 가져오기
load_dotenv()


### 3. 검색 모델 생성
search_tool = TavilySearch(max_results=3)


### 4. 검색 실행

# 검색 쿼리 생성
query="2025년 양재동 꽃시장 장미 1단 가격"

# 결과 확인
results = search_tool.invoke(query)
print(results)
