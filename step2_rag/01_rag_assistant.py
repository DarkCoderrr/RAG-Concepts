"""Step 2: a small RAG assistant over LangChain's public docs.

Concepts: load -> split -> embed -> store (Chroma) -> retrieve -> answer with sources.
Run: python 01_rag_assistant.py
"""
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import MODEL

URLS = ["https://docs.langchain.com/oss/python/langchain/knowledge-base"]

# 1) Load: download the web page(s) as Document objects.
docs = WebBaseLoader(URLS).load()

# 2) Split: cut the pages into chunks of about 1000 characters.
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(f"Loaded {len(docs)} page(s), made {len(chunks)} chunks.")

# 3) Embed and store: each chunk becomes a vector, kept in Chroma (in memory).
embeddings = OllamaEmbeddings(model="nomic-embed-text")
store = Chroma.from_documents(chunks, embeddings)
retriever = store.as_retriever(search_kwargs={"k": 3})

# 4) Answer: put the retrieved chunks into the prompt, then ask the model.
llm = ChatOllama(model=MODEL, temperature=0.2, reasoning=False)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If the answer is not in it, say you don't know.\n\nContext:\n{context}"),
    ("human", "{question}"),
])
answer_chain = prompt | llm | StrOutputParser()


def ask(question):
    found = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in found)
    answer = answer_chain.invoke({"context": context, "question": question})
    print(f"\nQ: {question}\nA: {answer}")
    print("Sources:", sorted({doc.metadata.get("source") for doc in found}))


ask("What is a vector store used for?")
ask("How do I split documents into chunks?")
