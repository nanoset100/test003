import streamlit as st
import torch
from transformers import AutoTokenizer,  AutoModelForQuestionAnswering

# 모델과 토크나이저 로드
model_name = "monologg/koelectra-base-v3-finetuned-korquad"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

# 예제 문서 데이터
documents = [
  "우리 회사는 인공지능 연구를 하고 있습니다.",
  "우리 제품은 2023년에 출시되었습니다."
]

def select_best_context(documents, question):
  result = []
  for doc in documents:
    doc_bool = []
    for word in question.split():
      doc_bool.append(word in doc)
    doc_score = sum(doc_bool)
    result.append(doc_score)
  best_context_inx = result.index(max(result))
  best_context = documents[best_context_inx]
  return best_context


def get_answer(question):
  best_context = select_best_context(documents, question)
  inputs = tokenizer(question, best_context, return_tensors="pt")

  with torch.no_grad():
    outputs = model(**inputs)

  start_index = torch.argmax(outputs.start_logits)
  end_index = torch.argmax(outputs.end_logits) + 1
  answer = tokenizer.decode(inputs["input_ids"][0][start_index:end_index], skip_special_tokens=True)
  return best_context, answer

def main():
  st.title("질문 답변 시스템")
  st.write("질문을 입력하고 '분석'버튼을 눌러보세요.")

  # 사용자 입력
  question = st.text_input("질문을 입력하세요.")

  if st.button("분석"):
    if question:
      best_context, answer = get_answer(question)
      st.write(f"**선택된 문서:** {best_context}")
      st.write(f"**질문:**, {question}")
      st.write(f"**정답:**, {answer}")

if __name__ == "__main__":
  main()