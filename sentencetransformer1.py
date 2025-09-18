### 1. 필요한 함수 임폴트
from sentence_transformers import SentenceTransformer


### 2.영어 문장 유사도 측정

# 유사도 측정을 할 텍스트 데이터 생성
en_sentences = ["What should I do to be a great scientist?",
                "How can I be a good scientist?"]

# 사전 학습된 SentenceTransformers 영어 모델 생성
model_name='all-MiniLM-L12-v2'
model_eng = SentenceTransformer(model_name)

# 문장 임베딩 행렬 생성
embeddings = model_eng.encode(en_sentences)

# 결과 확인
print(f'영어 텍스트의 임베딩 행렬의 모양 : {embeddings.shape}')
print('-'*80)
print(f'첫번째 영어 문장의 임베딩 벡터 : \n{embeddings[0, :]}')

print('-'*80)

# 코사인 유사도 측정

'''
### 입력 데이터 : 임베딩 행렬(embeddings)
### model.similarity(embeddings, embeddings)
'''

sim = model_eng.similarity(embeddings, embeddings)
print(f'영어 문장 간의 코사인 유사도 : \n{sim}')
