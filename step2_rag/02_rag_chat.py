"""Step 2b: chat with the RAG assistant, with the vector store saved to disk.

New vs 01: (1) Chroma is saved in the folder chroma_db, so the pages are
downloaded and embedded only on the first run. (2) You type your own questions.
Run: python 02_rag_chat.py   (type "exit" to quit)
Delete the chroma_db folder to rebuild it, e.g. after changing URLS.
"""
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import MODEL

URLS = ["https://docs.langchain.com/oss/python/langchain/knowledge-base"]
DB_FOLDER = "chroma_db"

# 1) Open the saved store (an empty one is created if the folder is new).
embeddings = OllamaEmbeddings(model="nomic-embed-text")
store = Chroma(persist_directory=DB_FOLDER, embedding_function=embeddings)

# 2) Only on the first run: load, split and add the chunks (saved automatically).
if not store.get(limit=1)["ids"]:
    docs = WebBaseLoader(URLS).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    store.add_documents(chunks)
    print(f"First run: saved {len(chunks)} chunks to {DB_FOLDER}/")
else:
    print(f"Loaded saved store from {DB_FOLDER}/ (no download, no re-embedding)")

retriever = store.as_retriever(search_kwargs={"k": 3})

# 3) Same answer chain as 01.
llm = ChatOllama(model=MODEL, temperature=0.2, reasoning=False)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If the answer is not in it, say you don't know.\n\nContext:\n{context}"),
    ("human", "{question}"),
])
answer_chain = prompt | llm | StrOutputParser()

# 4) Chat loop: keep asking until the user types exit.
while True:
    question = input("\nYour question (or exit): ").strip()
    if question.lower() in ("exit", "quit", ""):
        break
    found = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in found)
    answer = answer_chain.invoke({"context": context, "question": question})
    print(f"A: {answer}")
    print("Sources:", sorted({doc.metadata.get("source") for doc in found}))
