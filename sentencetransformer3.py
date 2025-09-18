### 1. 필요한 함수 임폴트
from sentence_transformers import SentenceTransformer


### 2. 영어 / 한글 문장 유사도 측정

# 유사도 측정을 위한 텍스트 데이터 생성
sentences = ['What should I do to be a great scientist?',
             '훌륭한 과학자가 되려면 어떻게 해야 할까요?']

# 사전 학습된 다국어 SentenceTransformer 모델 생성
model_name='paraphrase-multilingual-MiniLM-L12-v2'
model_multi = SentenceTransformer(model_name)

# 문장 임베딩 행렬 생성
embeddings = model_multi.encode(sentences)
print(f'임베딩 행렬의 모양 : {embeddings.shape}')


print('-'*80)

# 코사인 유사도 측정
sim = model_multi.similarity(embeddings, embeddings)
print(f'영어와 한글 텍스트에 대한 코사인 유사도 : \n{sim}')
