"""Step 10, lesson 3: record every run in LangSmith.

Concepts: with 2 settings in .env, LangChain sends each step of a chain (input, output,
time, tokens) to the LangSmith website. The chain's code does not change.
Your questions and answers leave your PC, so don't trace private data.
Before running: put LANGSMITH_TRACING=true and LANGSMITH_API_KEY=... in .env.
Run: python 03_langsmith_tracing.py
"""
import os

from dotenv import load_dotenv

load_dotenv()   # reads .env into environment variables, before LangSmith looks for them

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langsmith import traceable

from config import MODEL

print("Tracing on:", os.getenv("LANGSMITH_TRACING"))

prompt = ChatPromptTemplate.from_template("Explain {topic} in 2 short sentences.")
llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
chain = prompt | llm | StrOutputParser()

# 1) A chain is traced by itself: you get one trace with the prompt, model and parser inside.
print("1)", chain.invoke({"topic": "embeddings"}))


# 2) Your own function is not LangChain code, so @traceable adds it to the trace.
@traceable
def explain_and_count(topic):
    answer = chain.invoke({"topic": topic})
    return {"answer": answer, "words": len(answer.split())}


print("2)", explain_and_count("vector stores"))
print("Open https://smith.langchain.com to see both traces.")
