import streamlit as st

st.header('2. 사용자 입력 받기')

name = st.text_input("이름을 입력하세요.")
st.write(f"입력한 이름: {name}")

sop = st.text_area("자기소개를 입력하세요: ")
st.write(f"자기소개: {sop}")

age = st.number_input("나이를 입력하세요.: ", min_value=0, max_value=100, step=1)
st.write(f"나이: {age}")

birth = st.date_input("생년월일을 선택하세요")
st.write(f"선택한 날짜: {birth}")

my_color = st.selectbox("좋아하는 색상을 선택하세요.:", ["빨강", "파랑", "노랑", "초록"])
st.write(f"선택한 색상: {my_color}")

hobby = st.multiselect("취미를 선택하세요", ['독서', '운동', '요리'])
st.write(f"선택한 취미: {hobby}")

gender = st.radio("성별을 선택하세요: ", ["남성", "여성", "비공개"])
st.write(f"선택한 성별: {gender}")

agree = st.checkbox("이용 약관에 동의합니다.")
if agree:
  st.write("약관에 동의하셨습니다.")

score = st.slider("점수를 입력하세요", min_value=0, max_value=100)
st.write(f"선택한 점수: {score}")