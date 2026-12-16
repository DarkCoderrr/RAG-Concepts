"""Step 2c: the chat assistant from 02, now reading several LangChain doc pages.

New vs 02: (1) URLS has 5 pages, so it can answer about RAG, retrieval, models,
structured output and messages. (2) Its own store folder, chroma_db_multi.
(3) k=4 chunks per question, and each source is shown with how many chunks came from it.
Run: python 03_rag_multi_docs.py   (type "exit" to quit)
Delete the chroma_db_multi folder to rebuild it, e.g. after changing URLS.
"""
from collections import Counter

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import MODEL

BASE = "https://docs.langchain.com/oss/python/langchain/"
URLS = [BASE + page for page in ["rag", "retrieval", "models", "structured-output", "messages"]]
DB_FOLDER = "chroma_db_multi"

# 1) Open the saved store (empty the first time).
embeddings = OllamaEmbeddings(model="nomic-embed-text")
store = Chroma(persist_directory=DB_FOLDER, embedding_function=embeddings)

# 2) Only on the first run: load all pages, split, add (saved automatically).
if not store.get(limit=1)["ids"]:
    docs = WebBaseLoader(URLS).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    store.add_documents(chunks)
    print(f"First run: loaded {len(docs)} pages, saved {len(chunks)} chunks to {DB_FOLDER}/")
else:
    print(f"Loaded saved store from {DB_FOLDER}/")

retriever = store.as_retriever(search_kwargs={"k": 4})

# 3) Same answer chain as before.
llm = ChatOllama(model=MODEL, temperature=0.2, reasoning=False)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If the answer is not in it, say you don't know.\n\nContext:\n{context}"),
    ("human", "{question}"),
])
answer_chain = prompt | llm | StrOutputParser()

# 4) Chat loop.
while True:
    question = input("\nYour question (or exit): ").strip()
    if question.lower() in ("exit", "quit", ""):
        break
    found = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in found)
    answer = answer_chain.invoke({"context": context, "question": question})
    print(f"A: {answer}")
    # Counter counts how many of the found chunks came from each page.
    for source, count in Counter(doc.metadata.get("source") for doc in found).items():
        print(f"  source: {source}  ({count} chunk(s))")
