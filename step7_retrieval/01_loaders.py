"""Step 7, lesson 1: load different kinds of files.

Concepts: every loader gives back the same thing, a list of Documents.
A Document has page_content (the text) and metadata (where the text came from).
No model is used in this script.
Run: python 01_loaders.py
"""
from langchain_community.document_loaders import CSVLoader, DirectoryLoader, PyPDFLoader, TextLoader


def show(title, docs):
    print(f"\n{title}: {len(docs)} Document(s)")
    print("  page_content:", repr(docs[0].page_content[:80]))
    print("  metadata:    ", docs[0].metadata)


# 1) Text file: the whole file becomes 1 Document.
text_docs = TextLoader("data/faq.txt", encoding="utf-8").load()
show("Text file", text_docs)

# 2) PDF: 1 Document per page. The metadata has the page number (it starts at 0).
pdf_docs = PyPDFLoader("data/shop_policy.pdf").load()
show("PDF", pdf_docs)

# 3) CSV: 1 Document per row.
csv_docs = CSVLoader("data/products.csv", encoding="utf-8").load()
show("CSV", csv_docs)

# 4) Folder: every .txt file in data/, each one loaded with TextLoader.
folder_docs = DirectoryLoader(
    "data", glob="*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
).load()
show("Folder", folder_docs)

# Try it: put a PDF of your own in data/ and load it.
