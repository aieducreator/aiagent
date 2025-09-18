### 1. 필요한 함수 임폴트
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


### 2. 환경 설정: OpenAI API 키 불러오기 
load_dotenv() 


### 3. 데이터 전처리 및 임베딩 
 
## 3-1. 데이터 로딩
"""
1. TextLoader 클래스
   1) LangChain에서 제공하는 문서 로더 중 하나
   2) 텍스트 파일을 Document 자료형으로 변환
2. Document 자료형: 
   1) 텍스트 -> 텍스트 내용(page_content) + 메타데이터(meatdata)
   2) 텍스트 데이터에 대한 LangChain의 기본 자료형  
3. load() 함수
   1) TextLoader 클래스의 전용 함수
   2) TextLoader에 의해 지정된 파일을, 지정된 encoding 방식으로 읽고 Document 자료형으로 변환
4. 파이썬 with 구문의 open() 함수와 read() 함수 대체
""" 

loader = TextLoader("manual.txt", encoding="utf-8")
documents = loader.load()


## 3-2. 텍스트 분할
"""
1. LLM이 한 번에 처리할 수 있는 입력 길이 제한을 고려하여 긴 문서를 작은 조각(chunk)로 분할
2. CharacterTextSplitter 클래스: 특정 문자열을 구분자(separator)로 사용하여 텍스트를 분할
3. 매개 변수 정리
   1) 구분자(separator): 분할의 기준 문자열, 예) separator="\n\n", 문단 단위 분할
   2) chunk_size: 각 청크의 최대 문자 수
   3) chunk_overlap: 인접한 청크 간의 중복 문자 수
4.split_documents() 함수:
   1) CharacterTextSPlitter 클래스의 전용 함수
   2) 입력된 Document 자료형 데이터를 설정 기준(separator, chunk_size, chunk_overlap)에 따라 분할
"""
text_splitter = CharacterTextSplitter(separator="\n\n", chunk_size=200, chunk_overlap=0)
# 분할된 원본 문서 조각 생성
docs = text_splitter.split_documents(documents)
# print(docs)
# print('-'*80)


## 3-3. 임베딩 모델 설정
"""
1. HuggingFaceEmbeddings 클래스: SentenceTransformer 모델을 LangChain에서 사용할 수 있도록 래핑
2. 매개 변수 정리
   1) model_name: 사전 학습된 모델의 이름 지정
   2) model_kwargs: 임베딩 모델을 로드하고 연산을 수행할 장치를 지정 
   3) encode_kwargs
      - encode()함수를 이용하여 임베딩 벡터를 생성할 때 적용되는 설정 
      - normalize_embeddings: 전체 임베딩 벡터의 길이를 1로 동일하게 조정할 지 여부 지정, 코사인 유사도 계산 시 유용, 성능 향상에 기여 
"""

model_name = "paraphrase-multilingual-MiniLM-L12-v2"
model_kwargs = {'device': 'cpu'} 
encode_kwargs = {'normalize_embeddings': True} 
embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)



### 4. 벡터 저장소 구축 및 RAG 시스템 구성 

## 4-1. 벡터 저장소(VectorStore) 및 리트리버(Retriever) 생성
"""
# 1. FAISS(Facebook AI Similarity Search): 임베딩된 벡터를 효율적으로 저장하고 검색할 수 있는 기능 제공 라이브러리
# 2. from_documents() 함수
     - docs (분할된 문서 조각, chunk)와 embeddings (임베딩 모델) 사용, 각 docs를 임베딩하고 메모리에 저장 -> 결과물: 벡터 저장소(vectorstore)
     - rag_openai.py의 DataFrame 생성, 임베딩 벡터 생성 및 저장 부분을 대체
# 3. as_retriever() 함수 
     - chain 구성 후 invoke 함수를 통해서 사용자 질문 입력
     - 사용자 질문을 받을 경우, 벡터 저장소에 저장된 docs 중에서 사용자의 질문과 가장 유사한 docs를 찾아주는 역할 수행 
     - rag_openai.py의 cos_sim() 함수와 create_context() 함수의 핵심 기능을 수행   
     - search_kwargs={'k': 1} -> 사용자 질문과 가장 유사도가 높은 단 1개의 문서만 가져오도록 설정   
"""

vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={'k': 1})


## 4-2. 프롬프트 템플릿 정의

"""
1. ChatPromptTemplate 클래스: 역할(system, user, ai)에 따른 메시지 구성을 체계적으로 관리
2. from_template() 함수
   1) ChatPromptTemplate 클래스의 전용 함수
   2) 단일 문자열 템플릿을 입력하면 자동으로 human(사용자) message 생성
3. template(변수)
   1) LLM에게 전달될 프롬프트의 실제 내용
   2) f-string 방식이 아니라 format string(str.format()) 방식 적용
   3) chain 구성 후 플레이스홀더(placeholder)에 필요한 값 생성 및 입력
   4) {context}: 검색된 관련 문서 내용이 삽입될 플레이스홀더
   5) {question}: 사용자의 질문이 삽입될 플레이스홀더
"""

template = """
당신은 친절한 온라인 교육 플랫폼 직원입니다. 주어진 컨텍스트 정보를 바탕으로 고객의 질문에 정중하게 답변해주세요. 
주어진 컨텍스트 정보는 고객의 질문에 대한 답변입니다. 컨텍스트를 그대로 사용하여 답변하거나, 
컨텍스트의 내용을 바탕으로 자연스럽게 답변을 재구성해주세요. 
답변을 할 때는 '답변:"이라는 표현을 사용하지 말아야 하며, 컨텍스트에 질문에 대한 정보가 없다면, 
'죄송하지만 문의하신 내용에 대해서는 아는 바가 없습니다.'라고 답변해주세요.

컨텍스트:
{context}

질문:
{question}
"""
prompt = ChatPromptTemplate.from_template(template)


## 4-3. LLM 모델 설정

# LangChain의 ChatOpenAI 클래스를 사용하여 OpenAI의 챗봇 모델을 지정한다
llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)


## 4-4.  RAG 체인(Chain) 구성 (LangChain Expression Language, LCEL 사용)
"""
1. LangChain Expression Language(LCEL) 사용
   1) LCEL은 파이프(|) 연산자를 사용하여 각 컴포넌트를 연결하는 직관적인 방법 제공
   2) RAG 시스템의 전체 흐름(검색 -> 프롬프트 구성 -> LLM 호출 -> 결과 파싱)을 LCEL를 사용하여 하나의 파이프라인으로 연결
2. {"context": retriever, "question": RunnablePassthrough()}: 체인의 첫 번째 단계, 입력 딕셔너리 생성
   1) retriever: invoke 함수를 통해서 사용자 질문이 들어오면 retriever가 해당 질문과 관련된 문서를 검색하여 context 키에 할당 -> prompt에 전달  
   2) RunnablePassthrough() 함수: invoke 함수를 통해서 사용자 질문이 들어오면 사용자 질문을 변경 없이 그대로 question 키에 할당 -> prompt에 전달 
3. prompt: 이전 단계에서 준비된 context와 question을 prompt 템플릿에 주입하여 LLM이 이해할 수 있는 형태로 프롬프트 구성
4. llm: 구성된 프롬프트를 llm (gpt-4o-mini)에 전달하여 답변을 생성하도록 호출
5. StrOutputParser(): LLM의 응답은 복잡한 형태로 반환되므로, 이를 사람이 읽을 수 있는 단순한 문자열로 파싱(변환)

"""

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)



### 5. Chatbot 상호작용 구현  

# 챗봇 실행 루프 정의 및 실행
print("안녕하세요! 고객 응대 챗봇입니다. 궁금한 점을 질문해주세요. (종료하려면 'exit' 입력)")
while True:
    try:
        user_question = input("질문: ")
        if user_question.lower() == 'exit':
            print("챗봇을 종료합니다. 이용해주셔서 감사합니다.")
            break
        
        # rag_chain.invoke()를 호출하여 사용자 질문에 대한 답변을 생성
        # 체인 내부적으로 리트리버가 유사 문서를 찾고, 프롬프트에 삽입하여 LLM을 호출한 후, 결과 문자열을 반환합니다.
        response = rag_chain.invoke(user_question)
        # Chatbot 응답 표시
        print(f"Chatbot 응답: \n{response}")
        
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")