"""Step 5, lesson 1: chat history by hand.

Concepts: the model remembers nothing between calls. "Memory" is a list of old
messages that you keep and send again with every new question.
Run: python 01_manual_history.py
"""
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import MODEL

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)

# 1) No history: the second call knows nothing about the first one.
llm.invoke("My name is K.")
print("1) Without history:", llm.invoke("What is my name?").content)

# 2) With history: MessagesPlaceholder is the empty slot where the old messages go.
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer in one short sentence."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
chain = prompt | llm | StrOutputParser()

history = []


def chat(question):
    answer = chain.invoke({"history": history, "question": question})
    history.append(HumanMessage(question))
    history.append(AIMessage(answer))
    return answer


print("2)", chat("My name is K."))
print("   With history:", chat("What is my name?"))
print("   Messages saved:", len(history))
