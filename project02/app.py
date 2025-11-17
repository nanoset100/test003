import streamlit as st
import pandas as pd
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline

# Streamlit UI 설정
st.set_page_config(page_title="RAG QA 시스템", layout='wide')
tab1, tab2 = st.tabs(["데이터 저장", "질문하기"])

# 1. 모델 및 임베딩 로딩
@st.cache_resource
def load_models():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    
    model_id = "monologg/koelectra-base-v3-finetuned-korquad"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForQuestionAnswering.from_pretrained(model_id)
    
    qa_pipeline = pipeline(
        "question-answering",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        max_length=512,
        do_sample=False,
        temperature=0.1,
        truncation=True
    )
    return embedding_model, tokenizer, qa_pipeline

embedding_model, qa_tokenizer, text_gen = load_models()


# 2. 탭 1: 데이터 저장
with tab1:
    st.header("CSV 문서 업로드 및 ChromaDB 저장")
    uploaded_file = st.file_uploader("CSV 파일 업로드", type="csv")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file, encoding='utf-8')
        if "text" not in df.columns:
            st.error("'text' 컬럼이 포함되어야 합니다.")
        else:
            docs = [Document(page_content=text) for text in df["text"].tolist()]
            if st.button("Chroma에 저장"):
                Chroma.from_documents(
                    documents=docs,
                    embedding=embedding_model,
                    persist_directory="./chromaDB"
                )
                st.success("문서가 ChromaDB에 저장되었습니다.")

# 3. 탭 2: 질문 응답
with tab2:
    st.header("질문을 입력하고 응답을 확인하세요.")
    question = st.text_input("질문을 입력하세요:")

    if st.button("답변 생성"):
        
        if not question:
            st.warning("질문을 입력하세요.")
        else:
            retriever = Chroma(
                persist_directory="./chromaDB",
                embedding_function=embedding_model
            ).as_retriever(search_kwargs={"k": 3})
            docs = retriever.invoke(question)

            if not docs:
                st.error("유사 문서를 찾지 못했습니다.")
            else:
                best_context = docs[0].page_content
                result = text_gen(question=question, context=best_context)

                st.subheader("정답")
                st.write(result["answer"])

                st.subheader("참고 문서 (Top 3)")
                for i, doc in enumerate(docs):
                    st.markdown(f"**{i+1}.** {doc.page_content}")
