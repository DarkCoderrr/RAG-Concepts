"""Step 8, part 1: read your PDFs and save them in Chroma.

You build: load -> split -> embed -> store on disk.
Same idea as: step2_rag/01_rag_assistant.py (step 7 covers loaders and splitters).
Run:   python part1_index.py
Check: python check.py 1
"""
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

PDF_FOLDER = "pdfs"        # put your own PDFs in here
DB_FOLDER = "chroma_db"    # delete this folder after you add or change a PDF

embeddings = OllamaEmbeddings(model="nomic-embed-text")


def load_chunks():
    """Read every PDF in PDF_FOLDER and return a list of small chunks."""
    docs = []
    for name in os.listdir(PDF_FOLDER):
        if name.lower().endswith(".pdf"):
            path = os.path.join(PDF_FOLDER, name)
            # TODO 1a: load this PDF with PyPDFLoader(path).load() and add its pages to docs.
            #          Hint: docs.extend(a_list) adds every item of a list.
            raise NotImplementedError("TODO 1a in part1_index.py")

    # TODO 1b: split docs into chunks (size 1000, overlap 200) and return them.
    raise NotImplementedError("TODO 1b in part1_index.py")


def get_store():
    """Open the saved store, or build it the first time."""
    if os.path.exists(DB_FOLDER):
        return Chroma(persist_directory=DB_FOLDER, embedding_function=embeddings)

    # TODO 1c: build the store with Chroma.from_documents(...) and return it.
    #          Give it persist_directory=DB_FOLDER too, so it is saved on disk.
    raise NotImplementedError("TODO 1c in part1_index.py")


# This part runs only with "python part1_index.py", not when another file imports this one.
if __name__ == "__main__":
    store = get_store()
    for doc in store.similarity_search("How often should I water a Moonleaf?", k=2):
        print(doc.metadata["source"], "page", doc.metadata["page"] + 1)
        print("  ", doc.page_content[:100])
