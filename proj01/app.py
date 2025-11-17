import torch
import chromadb
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

# ChromaDB 설정(로컬테스트)
client = chromadb.PersistentClient(path="./chromaDB")
collection = client.get_or_create_collection("data01")


##############################################################
#                Streamlit UI 탭 설정                         #
##############################################################
st.set_page_config(page_title="RAG 기반 QA 시스템", layout='wide')
tab1, tab2 = st.tabs(["데이터 저장", "무엇이든 물어보세요."])




##############################################################
#                       모델 준비                         
##############################################################
# 문장 임베딩
@st.cache_resource
def load_ebd_model():
  model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
  return model

embedding_model = load_ebd_model()

# QA 모델( 질문/답변 )
@st.cache_resource
def load_qa_model():
  model_name = "monologg/koelectra-base-v3-finetuned-korquad"
  tokenizer = AutoTokenizer.from_pretrained(model_name)
  model = AutoModelForQuestionAnswering.from_pretrained(model_name)
  return tokenizer, model

qa_tokenizer, qa_model = load_qa_model()



#-------------------------------------------
# 탭 1: 데이터 저장 
#-------------------------------------------
with tab1:
  st.header("CSV 파일 업로드 및 저장")

  # CSV 파일 업로드
  upload_file = st.file_uploader("CSV 파일을 업로드 하세요", type=["csv"])
  
  if upload_file is not None:
    df = pd.read_csv(upload_file, encoding='utf8')

    if "text" not in df.columns:
      st.error("csv 파일에 text 컬럼이 없습니다.")
    else:
      sc_list = df['text'].tolist()
      
      # 데이터 저장 버튼
      if st.button("데이터 저장"):
        ids_list = []
        ebd_list = []
        txt_list = []
        
        for ith, sc in enumerate(sc_list):
          idx = f"doc{ith+1}"
          ids_list.append(idx)
          txt_list.append({"text": sc})
          embedding = embedding_model.encode(sc).tolist()
          ebd_list.append(embedding)

        #chromaDB에 데이터추가
        collection.add(
          ids = ids_list,
          embeddings=ebd_list,
          metadatas=txt_list
        )
        
        st.success("데이터가 chromadb에 저장되었습니다.")


#-------------------------------------------
# 탭 2: 무엇이든 물어보세요.
#-------------------------------------------
with tab2:
  st.header("무엇이든 물어보세요")

  # 사용자 질문 입력
  question = st.text_input("질문을 입력하세요: ")

  if st.button("분석 시작"):
    if not question.strip():
      st.warning("질문을 입력해주세요")

    else:
      # 1. 입력된 질문을 벡터로 변환
      query_ebd = [embedding_model.encode(question).tolist()]

      # 2. ChromaDB에서 유사한 문장 검색
      result = collection.query(query_embeddings=query_ebd, n_results=1)

      if result['metadatas']:
        best_context = result['metadatas'][0][0]['text']

        # 3. 트랜스포머 모델을 사용해 답변 생성
        inputs = qa_tokenizer(question, best_context, return_tensors="pt")

        with torch.no_grad():
          outputs = qa_model(**inputs)

        start_idx = torch.argmax(outputs.start_logits)
        end_idx = torch.argmax(outputs.end_logits) + 1
        answer = qa_tokenizer.decode(inputs["input_ids"][0][start_idx:end_idx], skip_special_token=True)

        # 4. 결과 출력
        st.subheader("검색된 문서 내용")
        st.write(f"{best_context}")
        st.subheader("답변")
        st.write(f"{answer}")














