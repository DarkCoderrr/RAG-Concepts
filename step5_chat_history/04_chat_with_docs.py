"""Step 5, lesson 4: RAG that understands follow-up questions.

Concepts: "How do I create one?" means nothing to a document search. So the model
first rewrites it as a full question using the history, and we search with that.
Run: python 04_chat_with_docs.py
"""
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import MODEL

URLS = ["https://docs.langchain.com/oss/python/langchain/knowledge-base"]

# Same setup as step 2: load, split, embed into an in-memory Chroma.
docs = WebBaseLoader(URLS).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
store = Chroma.from_documents(chunks, OllamaEmbeddings(model="nomic-embed-text"))
retriever = store.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)

# Chain 1: history + follow-up question -> a full question.
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's last question so it makes sense without the chat. "
               "Do not answer it. Return only the question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
rewrite_chain = rewrite_prompt | llm | StrOutputParser()

# Chain 2: context + history + question -> the answer.
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If the answer is not in it, say you don't know.\n\nContext:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
answer_chain = answer_prompt | llm | StrOutputParser()

history = []


def ask(question):
    search_question = question
    if history:   # the first question has nothing before it, so no rewrite
        search_question = rewrite_chain.invoke({"history": history, "question": question})
    found = retriever.invoke(search_question)
    context = "\n\n".join(doc.page_content for doc in found)
    answer = answer_chain.invoke({"context": context, "history": history, "question": question})
    history.append(HumanMessage(question))
    history.append(AIMessage(answer))
    print(f"\nQ: {question}\nSearched for: {search_question}\nA: {answer}")


ask("What is a vector store?")
ask("How do I create one?")
