"""Step 3, lesson 1: what a Runnable is.

Concepts: every piece of a chain (prompt, model, parser, your own function) is a
Runnable with the same methods: invoke, batch, stream. RunnableLambda wraps your
own function. RunnablePassthrough passes the input on unchanged. .assign() adds
new keys to a dict while keeping the old ones.
Run: python 01_runnables.py
"""
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from config import MODEL

llm = ChatOllama(model=MODEL, temperature=0.3, reasoning=False)

# 1) Your own function as a Runnable. No model involved.
shout = RunnableLambda(lambda text: text.upper() + "!")
print("1)", shout.invoke("hello"))
print("   batch:", shout.batch(["a", "b"]))

# 2) Runnables join with | . The output of one is the input of the next.
count_chars = RunnableLambda(lambda text: len(text))
print("2)", (shout | count_chars).invoke("hello"))   # "HELLO!" -> 6

# 3) RunnablePassthrough gives back exactly what it got.
print("3)", RunnablePassthrough().invoke({"topic": "LCEL"}))

# 4) .assign() keeps the input dict and adds new keys computed from it.
add_length = RunnablePassthrough.assign(length=lambda d: len(d["topic"]))
print("4)", add_length.invoke({"topic": "LCEL"}))    # {'topic': 'LCEL', 'length': 4}

# 5) The same idea with a model: keep the topic, add the model's answer next to it.
prompt = ChatPromptTemplate.from_template("Explain {topic} in one sentence.")
explain = prompt | llm | StrOutputParser()

chain = RunnablePassthrough.assign(answer=explain) | RunnablePassthrough.assign(
    words=lambda d: len(d["answer"].split())
)
result = chain.invoke({"topic": "a Runnable in LangChain"})
print("5)", result)
