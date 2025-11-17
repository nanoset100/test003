import streamlit as st

# 대화 이력 저장 세션 상태 초기화
if "messages" not in st.session_state:
  st.session_state.messages = []

st.title("에이전트 데모")
st.write("대화형 챗봇 입니다.")

# 기존 메시지 출력
for msg in st.session_state.messages:
  with st.chat_message(msg["role"]):
    st.markdown(msg["content"])

# 사용자 입력
user_input = st.chat_input("메시지를 입력하세요")

if user_input:
  # 사용자 메시지를 추가 및 출력
  st.session_state.messages.append({"role":"user", "content":user_input})
  with st.chat_message("user"):
    st.markdown(user_input)

  
  # 챗봇 응답
  bot_response = f"저도 따라할래요 '{user_input}'"

  st.session_state.messages.append({"role":"assistant", "content":bot_response})
  with st.chat_message("assistant"):
    st.markdown(bot_response)