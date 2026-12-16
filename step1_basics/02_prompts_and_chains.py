"""Lesson 2: prompt templates and chains (LCEL).

Concepts: ChatPromptTemplate, output parsers, the | (pipe) operator,
batch calls, and chaining two steps together.
Run: python 02_prompts_and_chains.py
"""
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import MODEL

llm = ChatOllama(model=MODEL, temperature=0.3, reasoning=False)

# A template with placeholders, filled in at run time.
explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You explain tech topics to a {audience} in under 80 words."),
    ("human", "Explain: {topic}"),
])

# prompt -> model -> parser. StrOutputParser turns the AIMessage into plain text.
explain_chain = explain_prompt | llm | StrOutputParser()

print(explain_chain.invoke({"audience": "10 year old", "topic": "embeddings"}))

# batch() runs several inputs (in parallel where possible).
results = explain_chain.batch([
    {"audience": "manager", "topic": "RAG"},
    {"audience": "developer", "topic": "RAG"},
])
for r in results:
    print("\n---\n" + r)

# Chaining two steps: explain, then turn the explanation into a quiz question.
quiz_prompt = ChatPromptTemplate.from_template(
    "Write one multiple-choice question (A-D, mark the answer) based on:\n{text}"
)
full_chain = explain_chain | (lambda text: {"text": text}) | quiz_prompt | llm | StrOutputParser()

print("\n=== Quiz ===\n" + full_chain.invoke({"audience": "student", "topic": "tokenization"}))
