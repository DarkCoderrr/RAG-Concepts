"""Lesson 1: talk to a chat model.

Concepts: chat models, messages (system / human / AI), invoke vs stream.
Run: python 01_chat.py
"""
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from config import MODEL

# reasoning=False keeps the model's "thinking" out of the answer text.
llm = ChatOllama(model=MODEL, temperature=0.3, reasoning=False)

# 1) Simplest call: a plain string in, an AIMessage out.
reply = llm.invoke("In one sentence, what is LangChain?")
print("Answer:", reply.content)

# 2) A list of messages lets you set the model's role with a system message.
messages = [
    SystemMessage("You are a patient teacher. Answer in 2 short bullet points."),
    HumanMessage("What is a vector database?"),
]
print("\nTeacher says:\n", llm.invoke(messages).content)

# 3) Streaming: print tokens as they arrive (how chat UIs feel fast).
print("\nStreaming: ", end="")
for chunk in llm.stream("Name three uses of LLMs in industry, comma separated."):
    print(chunk.content, end="", flush=True)
print()
