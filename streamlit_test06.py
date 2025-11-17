import streamlit as st
import numpy as np
import pandas as pd

st.header("4. 데이터 시각화")

df = pd.DataFrame(np.random.randn(5, 3), columns=["A", "B", "C"])

st.write(df)

st.dataframe(df)

col1, col2 = st.columns(2)
with col1:
  st.write(df)
with col2:
  st.write(df)

st.line_chart(df)
st.bar_chart(df)