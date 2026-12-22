"""Step 10, lesson 2: a chat page in the browser.

Concepts: Streamlit turns a Python script into a web page. It runs the whole script
again after every message, so the chat is kept in st.session_state.
Run: streamlit run 02_streamlit_chat.py      (not "python"; stop it with Ctrl+C)
"""
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from config import MODEL

st.title("My local chatbot")

# 1) The first run creates the history. Later runs find it already there.
if "history" not in st.session_state:
    st.session_state.history = []
history = st.session_state.history

# 2) Draw the old messages again. message.type is "human" or "ai".
for message in history:
    with st.chat_message(message.type):
        st.write(message.content)

chain = ChatOllama(model=MODEL, temperature=0, reasoning=False) | StrOutputParser()

# 3) The text box at the bottom. question is None until you send something.
question = st.chat_input("Ask something")
if question:
    history.append(HumanMessage(question))
    with st.chat_message("human"):
        st.write(question)

    # 4) Show the answer while it is being written, then save it.
    with st.chat_message("ai"):
        answer = st.write_stream(chain.stream(history))
    history.append(AIMessage(answer))
