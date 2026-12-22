"""Step 7, lesson 4: two ways to find chunks that plain vector search misses.

Concepts: vector search compares meaning, keyword search (BM25) compares exact words.
Hybrid search uses both. Multi-query asks the same question in several ways.
Run: python 04_better_retrieval.py
"""
import re

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import MODEL
from shop_docs import load_chunks


def show(title, docs):
    print(f"\n{title}")
    for doc in docs:
        print("  -", doc.page_content.replace("\n", " ")[:90])


def to_words(text):
    # "Error E42: stuck" -> ["error", "e42", "stuck"], so "E42?" also matches "E42:".
    return re.findall(r"\w+", text.lower())


chunks = load_chunks()

# 1) Vector search, keyword search, and both together.
vector = Chroma.from_documents(chunks, OllamaEmbeddings(model="nomic-embed-text")).as_retriever(
    search_kwargs={"k": 3}
)
keyword = BM25Retriever.from_documents(chunks, preprocess_func=to_words, k=3)
hybrid = EnsembleRetriever(retrievers=[vector, keyword], weights=[0.5, 0.5])

# The first question has an exact code in it, the second one is only about the meaning.
for question in ["What does E42 mean?", "I want a cold fruit drink"]:
    print("\n=====", question)
    show("Vector search", vector.invoke(question)[:2])
    show("Keyword search", keyword.invoke(question)[:2])
    show("Hybrid search", hybrid.invoke(question)[:2])

# 2) Multi-query: the model writes the question in 3 other ways, and we search with each one.
llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
prompt = ChatPromptTemplate.from_template(
    "Write this question for an online shop in 3 other ways. "
    "Put one question on each line, with no numbers.\n\n{question}"
)
rephrase = prompt | llm | StrOutputParser()

question = "My kettle came smashed, what now?"
print("\n=====", question)
show("Vector search, question as typed", vector.invoke(question))

questions = [question]
for line in rephrase.invoke({"question": question}).splitlines():
    if line.strip():
        questions.append(line.strip())

found = {}   # text -> Document, so a chunk found twice is kept once
for q in questions:
    print("\nSearching:", q)
    for doc in vector.invoke(q):
        found[doc.page_content] = doc
show("Multi-query, all chunks found", found.values())
