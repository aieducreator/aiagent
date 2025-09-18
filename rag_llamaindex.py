### 1. 필요한 모듈 / 함수 임폴트
import os 
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI 
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.tools import QueryEngineTool, ToolMetadata


### 2. 환경 설정 

# .env 파일 불러오기
load_dotenv()

# openai api key 불러오기
openai_api_key = os.getenv("OPENAI_API_KEY")


### 3. 임베딩 모델 설정 

# 사용할 SentenceTransformer 모델 이름 정의
model_name = 'paraphrase-multilingual-MiniLM-L12-v2'

# HuggingFaceEmbedding을 사용하여 임베딩 모델 생성
embed_model = HuggingFaceEmbedding(
    model_name=model_name,
    device="cpu"
)

# Settings에 임베딩 모델 등록
Settings.embed_model = embed_model
print(f"임베딩 모델이 '{Settings.embed_model.model_name}'으로 설정되었습니다.")


### 4. LLM 모델 설정 

# # LLM 생성
llm = OpenAI(
    model='gpt-4o-mini',
    request_timeout=120.0,
    temperature=0.7,
    api_key=openai_api_key
) 

# Settings에 LLM 모델 등록
Settings.llm = llm
print(f"LLM이 OpenAI의 '{Settings.llm.model}' 모델로 설정되었습니다.")


### 5. 고객 응대 매뉴열 파일 로드 및 document 객체 생성

# txt 파일 사용
documents = SimpleDirectoryReader(
    input_files=["manual.txt"]
).load_data()

print(f"로드된 문서 개수: {len(documents)}")
print(f"첫 번째 문서 내용: \n{documents[0]}")


### 6. 고객 응대 매뉴얼 파일 기반의 벡터 데이터 구축

# 텍스트 분할기(Node Parser) 설정
Settings.text_splitter = SentenceSplitter(chunk_size=100, chunk_overlap=10)

# VectorStoreIndex를 사용하여 문서로부터 벡터 인덱스를 생성
index = VectorStoreIndex.from_documents(documents)


### 7. query engine 및 query engine 도구 생성

# query engine 생성
query_engine = index.as_query_engine(similarity_top_k=3)

# query engine 도구 생성
query_engine_tools = [
    QueryEngineTool(
        query_engine=query_engine,
        metadata=ToolMetadata(
            name="customer_service_manual_tool",
            description="온라인 코딩 학습 관련 문의에 답변하기 위해 고객 응대 매뉴얼에서 정보를 검색하는 도구입니다. 환불 정책, 결제 수단, 수강 기간 등과 관련된 질문에 사용하세요."
        )
    )
]


### 8. OpenAIAgent 생성 

# 명확한 지시가 포함된 시스템 프롬프트 정의
react_system_prompt = """
당신은 온라인 교육 플랫폼에서 고객 서비스 매니저 역할을 수행하는 AI 어시스턴트입니다.
당신의 임무는 'customer_service_manual_tool'을 사용하여 고객의 질문에 한글로 정확하고 친절하게 답변하는 것입니다. 

## 중요 행동 지침 ##
1. 정보 탐색: 고객의 질문 의도를 파악하고, 필요한 정보가 있다면 반드시 'customer_service_manual_tool'을 사용해 매뉴얼을 검색합니다.
2. 답변 생성: 검색된 정보(Observation)를 절대 그대로 노출하지 마세요. 정보를 바탕으로 완전하고 자연스러운 한국어 문장으로 재구성하여, 마치 실제 매니저가 응대하듯 답변해야 합니다.
3. 능동적 대화: 만약 검색된 정보가 불충분하거나 고객의 질문이 모호하다면, 고객에게 추가 질문을 하여 대화를 이끌어 나가세요.
   (예시) "네, 고객님. 환불 정책에 대해 안내해 드릴 수 있습니다. 혹시 환불에 관한 사항이 궁금하신 가요, 아니면 메뉴가 궁금하신 건가요?"

이제 고객의 질문에 답변을 시작합니다.
"""

agent = OpenAIAgent.from_tools(tools=query_engine_tools,
                               llm=llm,
                               verbose=True,
                               system_prompt=react_system_prompt )



### 9. 챗봇 실행 루프 정의 및 실행
print("안녕하세요! 고객 응대 챗봇입니다. 궁금한 점을 질문해주세요. (종료하려면 'exit' 입력)")
while True:
    try:
        user_question = input("질문: ")
        if user_question.lower() == 'exit':
            print("챗봇을 종료합니다. 이용해주셔서 감사합니다.")
            break
        
        # agent.chat(query)를 호출하여 사용자 질문에 대한 답변을 생성        
        response = response = agent.chat(user_question)
        # Chatbot 응답 표시
        print(f"Chatbot 응답: \n{response}")
        
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")