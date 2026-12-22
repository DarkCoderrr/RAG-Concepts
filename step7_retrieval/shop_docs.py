"""Loads and splits the files in data/. Lessons 3, 4 and 5 import this."""
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_chunks(chunk_size=200):
    policy = PyPDFLoader("data/shop_policy.pdf").load()
    products = CSVLoader("data/products.csv", encoding="utf-8").load()
    faq = TextLoader("data/faq.txt", encoding="utf-8").load()
    machine_help = TextLoader("data/coffee_machine_help.txt", encoding="utf-8").load()

    # Our own metadata: a label we can filter on in lesson 3.
    for doc in products:
        doc.metadata["kind"] = "product"
    for doc in policy + faq + machine_help:
        doc.metadata["kind"] = "text"

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=0)
    return splitter.split_documents(policy + products + faq + machine_help)
