import streamlit as st

st.header("3. 버튼 및 이벤트")

if st.button("클릭하세요"):
  st.write("버튼이 클릭되었습니다.")

toggle_state = st.toggle("토글 스위치")
st.write(f"토글 상태: {toggle_state}")