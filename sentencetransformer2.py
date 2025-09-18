### 1. 필요한 함수 임폴트
from sentence_transformers import SentenceTransformer


### 2.한글 문장 유사도 측정

## 2.1 유사도 측정을 할 텍스트 데이터 생성

# 매우 유사한 두 문장
ko_sentences1 = ["직원이 무단 퇴사를 했는데 손해 배상 청구할 수 있나요?",
                "무단 퇴사한 직원에 대한 손해 배상 청구가 가능한가요?"]

# 서로 무관한 두 문장
ko_sentences2 = ["직원이 무단 퇴사를 했는데 손해 배상 청구할 수 있나요?",
                 "오늘도 날씨가 매우 덥고 소나기가 내리는 등 동남아 날씨같아요."]


## 2.2 사전 학습된 다국어 SentenceTransformer 모델 생성
model_name='paraphrase-multilingual-MiniLM-L12-v2'
model_multi = SentenceTransformer(model_name)


## 2.3 문장 임베딩 행렬 생성

# 매우 유사한 두 문장에 대한 임베딩 행렬 생성
embeddings1 = model_multi.encode(ko_sentences1)

# 서로 무관한 두 문장에 대한 임베딩 행렬 생성
embeddings2 = model_multi.encode(ko_sentences2)

# 결과 확인
print(f'매우 유사한 두 문장에 대한 임베딩 행렬의 모양 : {embeddings1.shape}')
print('-'*80)
print(f'서로 무관한 두 문장에 대한 임베딩 행렬의 모양 : {embeddings2.shape}')

print('-'*80)

## 2.4 코사인 유사도 측정

# 매우 유사한 두 문장간의 코사인 유사도
sim1 = model_multi.similarity(embeddings1, embeddings1)
print(f'매우 유사한 두 문장간의 코사인 유사도 : \n{sim1}')

print('-'*80)

# 서로 무관한 두 문장간의 코사인 유사도
sim2 = model_multi.similarity(embeddings2, embeddings2)
print(f'서로 무관한 두 문장간의 코사인 유사도 : \n{sim2}')

print('-'*80)

## 2.5 한국어 데이터로 파인 튜닝된 SentenceTransformer 모델 생성
model_name='ddobokki/klue-roberta-base-nli-sts'
model_kor = SentenceTransformer(model_name)


## 2.6 문장 임베딩 행렬 생성

# 매우 유사한 두 문장에 대한 임베딩 행렬 생성
embeddings1 = model_kor.encode(ko_sentences1)

# 서로 무관한 두 문장에 대한 임베딩 행렬 생성
embeddings2 = model_kor.encode(ko_sentences2)

# 결과 확인
print(f'매우 유사한 두 문장에 대한 임베딩 행렬의 모양 : {embeddings1.shape}')
print('-'*80)
print(f'서로 무관한 두 문장에 대한 임베딩 행렬의 모양 : {embeddings2.shape}')


## 2.7 코사인 유사도 측정

# 매우 유사한 두 문장간의 코사인 유사도
sim1 = model_kor.similarity(embeddings1, embeddings1)
print(f'매우 유사한 두 문장간의 코사인 유사도 : \n{sim1}')

print('-'*80)

# 서로 무관한 두 문장간의 코사인 유사도
sim2 = model_kor.similarity(embeddings2, embeddings2)
print(f'서로 무관한 두 문장간의 코사인 유사도 : \n{sim2}')