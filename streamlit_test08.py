import streamlit as st

st.header("6. 파일 업로드 및 다운로드")

uploaded_file = st.file_uploader("파일을 업로드 하세요.", type=["csv", "txt", "png", "jpg"])
if uploaded_file is not None:
  st.write("업로드한 파일 이름", uploaded_file.name)

st.download_button(label="샘플 다운로드", data="Hello world", file_name="sample.txt")