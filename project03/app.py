import pandas as pd
import streamlit as st
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline

# 1. 페이지 설정
st.set_page_config(page_title="멀티턴 RAG QA 시스템", layout="wide")
st.sidebar.header("사이드바 메뉴")
mode = st.sidebar.radio("모드를 선택하세요", ["데이터 저장", "질문하기"])

# 2. 임베딩 및 QA 모델 준비
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_resource
def load_qa_model():
    model_id = "monologg/koelectra-base-v3-finetuned-korquad"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForQuestionAnswering.from_pretrained(model_id)
    pipe = pipeline(
        "question-answering",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        max_length=512,
        do_sample=False,
        temperature=0.1,
        truncation=True
    )
    return pipe

embedding_model = load_embedding_model()
text_gen = load_qa_model()


# 3. 탭 1: 데이터 저장
if mode=="데이터 저장":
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

# 4. 탭 2: 질문 응답
elif mode=="질문하기":
    st.header("질문을 입력하고 대화를 이어가보세요!")

    # 벡터 DB 불러오기
    @st.cache_resource
    def get_retriever():
        res = Chroma( persist_directory="./chromaDB",
                embedding_function=embedding_model
        ).as_retriever(search_kwargs={"k": 3})
        return res

    # 세션 상태 초기화
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_contexts" not in st.session_state:
        st.session_state.last_contexts = []

    # 기존 대화 내용 출력
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 채팅 입력창
    user_input = st.chat_input("질문을 입력하세요:")

    if user_input:
        # 사용자 메시지 기록
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # 1. 참고 문서 요청 여부
        if "참고문서" in user_input or "참고 문서" in user_input:
            if st.session_state.last_contexts:
                ref_response = "### 참고 문서\n" + "\n".join(
                    f"{i+1}. {ctx}" for i, ctx in enumerate(st.session_state.last_contexts)
                )
            else:
                ref_response = "참고 문서가 없습니다. 먼저 질문을 해주세요."

            st.session_state.messages.append({"role": "assistant", "content": ref_response})
            with st.chat_message("assistant"):
                st.markdown(ref_response)

        # 2. 일반 질문 처리
        else:
            # 문서 검색
            retriever = get_retriever()
            docs = retriever.invoke(user_input)
            top_docs = docs[:3]
            best_contexts = [doc.page_content for doc in top_docs]
            st.session_state.last_contexts = best_contexts
            combined_context = "\n".join(best_contexts)

            # QA 실행
            result = text_gen(question=user_input, context=combined_context)
            answer = result["answer"]

            # 챗봇 응답 기록 및 출력
            bot_response = f"답변: {answer}"
            st.session_state.messages.append({"role": "assistant", "content": bot_response})
            with st.chat_message("assistant"):
                st.markdown(bot_response)
