### 1. 필요한 라이브러리 / 모듈 / 함수 임포트
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI
import pandas as pd
import numpy as np
import os


### 2. 환경 설정 

# .env file에서 환경 변수 불러오기
load_dotenv()

#. openai api key 불러오기
openai_api_key = os.getenv("OPENAI_API_KEY")

# openai api를 사용하기 위한 객체 생성
client = OpenAI(api_key=openai_api_key)


### 3. 데이터 전처리 및 임베딩 

## 2-1. 데이터 전처리

# 파일 경로 설정
file_path='manual.txt'

# 텍스트를 저장할 빈 목록 만들기
texts = []

# 지정된 파일(data_file)을 읽어들여 변수 'file'에 저장
with open(file_path, 'r', encoding="utf-8") as file:
    # 파일 내용을 하나의 문자열로 불러오기
    full_text = file.read()
    # print(text)
    # 문단('\n\n') 단위로 분할하여 각 Q&A 블록을 얻기
    qa_blocks = full_text.split('\n\n')
    # print(qa_blocks)
    # 각 Q&A 블록에 대해 처리하기
    for block in qa_blocks:
        # 단일 block의 질문과 답변을 줄 바꿈으로 나누기
        lines_in_block = block.split('\n')
        # print(lines_in_block)
        # print('-'*80)
        # 현재 block에서 추출할 질문과 답변을 저장할 변수 설정 및 값 초기화
        question = ""
        answer_lines = [] 
        for line in lines_in_block:
            # 현재 line이 "질문:"으로 시작하는지 확인
            if line.startswith("질문:"):
                # "질문:"으로 시작하면, 해당 접두사를 제거하고 양쪽 끝의 공백을 없앤 후 question 변수에 저장
                question = line.replace("질문:", "").strip()
            # 현재 line이 "답변:"으로 시작하는지 확인
            elif line.startswith("답변:"):
                # "답변:"으로 시작하면, 해당 접두사를 제거하고 양쪽 끝의 공백을 없앤 후 answer_lines 
                # 리스트에 첫 번째 답변 줄로 추가
                answer_lines.append(line.replace("답변:", "").strip())
            # 답변 내용이 여러 줄일 경우, 두번째 줄부터는 "질문:"으로도, "답변:"으로도 시작하지 않는 상태
            else:
                # 해당 line은 답변의 연속이라고 간주하고 answer_lines 리스트에 추가
                if answer_lines: 
                    answer_lines.append(line.strip())

        # 질문과 답변이 모두 추출된 경우에만 실행
        if question and answer_lines:
            # 여러 줄의 답변을 다시 하나의 문자열로 결합
            answer = "\n".join(answer_lines).strip()
            texts.append([question, answer])

# 결과 확인하기
print(texts)

print('-'*80)

## 2-2. 전처리가 완료된 데이터를 데이터프레임으로 변환

# 컬럼 이름은 'question'과 'answer'로 변경 
df = pd.DataFrame(data=texts, columns=['question','answer'])
print(df)

print('-'*80)

## 2-3. 고객 응대 매뉴얼 텍스트에 대한 임베딩

# 사전 학습된 모델 다운로드
model_name='paraphrase-multilingual-MiniLM-L12-v2'
model = SentenceTransformer(model_name)

# 임베딩할 텍스트 데이터 생성: 'answer' 컬럼의 텍스트를 리스트로 변환
embedding_input_text = df.loc[:, 'answer'].to_list()

# 텍스트 별 임베딩 벡터 생성하기
embeddings = []
for text in embedding_input_text:
    embedding = model.encode(text)
    embeddings.append(embedding)

print(f'첫번째 고객 응대 매뉴얼 텍스트에 대한 임베딩 결과: \n{embeddings[0][:10]}')

print('-'*80)

# 임베딩의 결과 저장: 새로운 컬럼 추가 -> 값 : 임베딩 벡터
df.loc[:, 'embeddings'] = embeddings
print(f"임베딩 벡터가 추가된 DataFrame \n{df}")

print('-'*80)


### 3. RAG 기반 질의응답 시스템 구축 

## 3-1. 사용자 정의 함수 생성(1)

'''
### 기능 : 사용자 질문과 임베딩한 고객 응대 매뉴얼 데이터간의 코사인 유사도 측정
'''

def cos_sim(A, B):
    return np.dot(A, B) / (np.linalg.norm(A)*np.linalg.norm(B))


## 3-2. 사용자 정의 함수 생성(2)

'''
### 기능 : 사용자 질문과 임베딩한 'answer' 컬럼 데이터를 비교하여 context를 만드는 함수
'''

def create_context(question, df):
    # 사용자 질문을 임베딩 벡터로 변환
    q_embedding = model.encode(question)

    # 사용자 질문과 임베딩한 'answer' 컬럼 데이터간의 코사인 유사도 측정 
    scores=[]
    for embedding in df.loc[:, 'embeddings']:
        sim = cos_sim(q_embedding, embedding)
        scores.append(sim)

    # scores 컬럼 생성 --> 코사인 유사도 측정 값 저장 
    df.loc[:, 'scores'] = scores

    # context를 저장하기 위한 리스트 생성
    returns = []

    # 코사인 유사도 값 최대인 인덱스 추출
    idx = df.loc[:, 'scores'].idxmax()

    # 해당 인덱스의 'answer' 텍스트 추출
    text = df.iloc[idx,1]
    returns.append(text)

    return returns


## 3-3. 사용자 정의 함수 생성(3)

'''
### 기능 : 임베딩한 고객 응대 매뉴얼에 따라 사용자 질문에 답하는 기능 구현
'''

def question_answer(question, conversation_history):
    
    # 사용자 질문과 고객 응대 매뉴얼 데이터를 비교, context 생성
    context = create_context(question,df)
    # print(context)
    # print('-'*80)

    # 사용자 prompt 생성, LLM이 컨텍스트가 답변임을 알 수 있도록 명확하게 요청
    prompt = f"""주어진 컨텍스트 정보를 바탕으로 고객의 질문에 답변해야 합니다. 주어진 컨텍스트 정보는 고객의 질문에 대한 답변입니다. 
    컨텍스트를 그대로 사용하여 답변하거나, 컨텍스트의 내용을 바탕으로 자연스럽게 답변을 재구성해주세요. 
    답변을 할 때는 '답변:"이라는 표현을 사용하지 말아야 하며, 컨텍스트에 질문에 대한 정보가 없다면, 
    '죄송하지만 문의하신 내용에 대해서는 아는 바가 없습니다.'라고 답변해주세요. \n\n컨텍스트: {context} \n\n질문: {question}:"""

    # 사용자 prompt를 대화 기록에 추가
    conversation_history.append({'role':'user','content':prompt})

    # 답변 생성 및 추출
    try:
        # openai api에서 답변 생성
        response = client.chat.completions.create(
            model = 'gpt-4o-mini',
            messages = conversation_history,
            temperature = 0.7
        )
        # openai api에서 답변 추출 및 종료
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        # 오류가 발생하면 에러 메세지 출력
        print(f"API 호출 시 에러 발생: {e}")
        return "죄송합니다. 서비스 처리 중 오류가 발생했습니다."



### 4. Chatbot 상호작용 구현 

print("안녕하세요! 고객 응대 챗봇입니다. 궁금한 점을 질문해주세요. (종료하려면 'exit' 입력)")

# 대화 기록을 저장하는 리스트 생성 --> 시스템 메시지로 시작 --> 챗봇의 전체 대화 세션 동안 유지
conversation_history=[{'role':'system', 'content':'당신은 친절한 온라인 교육 플랫폼 직원입니다. 고객의 질문에 정중하게 답변해 주세요.'}]

# 챗봇 실행 루프 정의 및 실행
while True:
    # 사용자가 입력한 텍스트를 user_prompt 변수에 저장
    user_prompt = input("질문: ")

    # 종료 조건 설정 : 사용자가 입력한 문자가 exit인 경우 종료
    if user_prompt=='exit':
        print("챗봇을 종료합니다. 이용해주셔서 감사합니다.")
        break

    # question_answer 함수 실행, 대화 기록을 argument(인자)로 전달 
    # 함수 내부에서 사용자 질문이 conversation_history에 추가   
    response = question_answer(user_prompt, conversation_history)

    # Chatbot 응답 표시
    print(f"Chatbot 응답: \n{response}")

    # LLM의 응답을 대화 기록에 'assistant' 역할로 추가
    conversation_history.append({'role':'assistant','content':response})    