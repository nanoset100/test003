import pandas as pd
import streamlit as st
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, END
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline

# 페이지 설정
st.set_page_config(page_title="LangGraph를 활용한 멀티턴 RAG QA 시스템", layout="wide")
st.sidebar.header("사이드바 메뉴")
mode = st.sidebar.radio("모드를 선택하세요", ["데이터 저장", "질문하기"])

# 모델 로딩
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

# ---------------------------
# 그래프 생성 함수
# ---------------------------
def build_graph(retriever):
    def ask_question(state):
        question = state["question"]
        docs = retriever.invoke(question)
        top_docs = docs[:3]
        best_contexts = [doc.page_content for doc in top_docs]
        combined_context = "\n".join(best_contexts)
        result = text_gen(question=question, context=combined_context)
        return {
            **state,
            "answer": result["answer"],
            "context": best_contexts
        }

    def get_answer(state):
        return state

    def ask_reference(state):
        state["show_reference"] = "참고문서" in state.get("question", "")
        return state

    def get_reference(state):
        return state

    def ask_continue(state):
        state["continue"] = False  # 단발성 처리
        return state

    def should_show_reference(state):
        return "get_reference" if state.get("show_reference") else "ask_continue"

    def should_continue(state):
        return "ask_question" if state.get("continue") else END

    graph = StateGraph(dict)
    graph.add_node("ask_question", ask_question)
    graph.add_node("get_answer", get_answer)
    graph.add_node("ask_reference", ask_reference)
    graph.add_node("get_reference", get_reference)
    graph.add_node("ask_continue", ask_continue)

    graph.set_entry_point("ask_question")
    graph.add_edge("ask_question", "get_answer")
    graph.add_edge("get_answer", "ask_reference")
    graph.add_conditional_edges("ask_reference", should_show_reference, {
        "get_reference": "get_reference",
        "ask_continue": "ask_continue"
    })
    graph.add_edge("get_reference", "ask_continue")
    graph.add_conditional_edges("ask_continue", should_continue, {
        "ask_question": "ask_question",
        END: END
    })

    return graph.compile()


# 탭 1: 데이터 저장
if mode == "데이터 저장":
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

# 탭 2: 질의 응답
elif mode == "질문하기":
    st.title("LangGraph 기반 RAG QA 시스템")

    @st.cache_resource
    def get_retriever():
        return Chroma(
            persist_directory="./chromaDB",
            embedding_function=embedding_model
        ).as_retriever(search_kwargs={"k": 3})

    retriever = get_retriever()
    app = build_graph(retriever)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("질문을 입력하세요:")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        result = app.invoke({"question": user_input})

        response = f"**답변:** {result['answer']}"
        st.session_state.messages.append({"role": "assistant", "content": response})

        with st.chat_message("assistant"):
            st.markdown(response)
            with st.expander("참고 문서 보기"):
                for i, ctx in enumerate(result["context"], 1):
                    st.markdown(f"{i}. {ctx}")
