"""Step 5, lesson 2: a separate history for each user.

Concepts: a session id is a name for one conversation. Each session id gets its
own list of messages, so two users never see each other's chat.
Run: python 02_message_history.py
"""
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import MODEL

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer in one short sentence."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
chain = prompt | llm | StrOutputParser()

histories = {}   # session id -> list of messages


def chat(session_id, question):
    if session_id not in histories:
        histories[session_id] = []          # first message from this user
    history = histories[session_id]
    answer = chain.invoke({"history": history, "question": question})
    history.append(HumanMessage(question))
    history.append(AIMessage(answer))
    return answer


chat("user-1", "My name is Asha.")
chat("user-2", "My name is Ben.")
print("user-1:", chat("user-1", "What is my name?"))
print("user-2:", chat("user-2", "What is my name?"))

# Older code does this with a class called RunnableWithMessageHistory. LangChain
# has deprecated it (it will be removed in version 2.0). Its replacement is
# LangGraph's built-in memory, which comes in step 9.
