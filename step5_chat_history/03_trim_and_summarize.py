"""Step 5, lesson 3: keep a long history short.

Concepts: a model can only read a limited amount of text at once (its context
window), so a long chat has to be made shorter. Trimming drops the oldest
messages. Summarizing replaces them with a short summary.
Run: python 03_trim_and_summarize.py
"""
from langchain_ollama import ChatOllama
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    get_buffer_string,
    trim_messages,
)

from config import MODEL

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)

history = [
    HumanMessage("My name is K."),
    AIMessage("Nice to meet you, K."),
    HumanMessage("I am learning LangChain."),
    AIMessage("Great choice!"),
    HumanMessage("I finished the lesson on streaming."),
    AIMessage("Well done!"),
]
question = HumanMessage("What is my name?")

# 1) Trim: keep only the last 4 messages. The name is in the dropped part.
#    token_counter=len counts messages. Use "approximate" to count tokens instead.
recent = trim_messages(
    history,
    max_tokens=4,
    token_counter=len,
    strategy="last",
    start_on="human",
)
print("1) Kept", len(recent), "of", len(history), "messages")
print("   Answer after trimming:", llm.invoke(recent + [question]).content)

# 2) Summarize: turn the old messages into a short text and keep the newest 2 as they are.
old, newest = history[:-2], history[-2:]
summary = llm.invoke(
    "Summarize this chat in one sentence. Keep names and facts.\n\n" + get_buffer_string(old)
).content
print("2) Summary:", summary)
short_history = [SystemMessage("Summary of the earlier chat: " + summary)] + newest
print("   Answer after summarizing:", llm.invoke(short_history + [question]).content)
