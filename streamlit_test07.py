import streamlit as st

st.sidebar.header("사이드바 메뉴")
page = st.sidebar.radio("이동할 페이지 선택", ["홈", "데이터", "설정"])
st.write(f"현재 페이지: {page}")