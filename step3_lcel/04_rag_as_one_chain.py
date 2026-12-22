"""Step 3, lesson 4: the step 2 RAG assistant as one LCEL chain.

In step2_rag/01_rag_assistant.py, ask() did retrieve -> join -> prompt -> model
in plain Python. Here the same steps are one chain, so it also gets batch(),
stream() and everything else a Runnable has.
Run: python 04_rag_as_one_chain.py
"""
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import MODEL

URLS = ["https://docs.langchain.com/oss/python/langchain/knowledge-base"]

# Same setup as step 2: load, split, embed into an in-memory Chroma.
docs = WebBaseLoader(URLS).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
store = Chroma.from_documents(chunks, OllamaEmbeddings(model="nomic-embed-text"))
retriever = store.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model=MODEL, temperature=0.2, reasoning=False)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If the answer is not in it, say you don't know.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def join_docs(found):
    return "\n\n".join(doc.page_content for doc in found)


# Input: {"question": "..."}
# Step A: add "docs" (the retriever runs on the question).
# Step B: add "answer" (docs are joined into context, then prompt | llm | parser).
rag_chain = (
    RunnablePassthrough.assign(docs=lambda d: retriever.invoke(d["question"]))
    | RunnablePassthrough.assign(
        answer=(
            {"context": lambda d: join_docs(d["docs"]), "question": lambda d: d["question"]}
            | prompt | llm | StrOutputParser()
        )
    )
)

# One question.
result = rag_chain.invoke({"question": "What is a vector store used for?"})
print(f"Q: {result['question']}\nA: {result['answer']}")
print("Sources:", sorted({doc.metadata.get("source") for doc in result["docs"]}))

# Two questions at once, because the chain is a Runnable.
for r in rag_chain.batch([
    {"question": "How do I split documents into chunks?"},
    {"question": "What does a retriever return?"},
]):
    print(f"\nQ: {r['question']}\nA: {r['answer']}")

# Try it: add a third .assign() step that counts the words in the answer.
