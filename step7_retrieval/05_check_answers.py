"""Step 7, lesson 5: measure the search instead of guessing.

Concepts: write questions whose right chunk you already know, run the search,
and count how often the right chunk was found. Change one setting, run again, compare.
Run: python 05_check_answers.py
"""
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from shop_docs import load_chunks

# (question, words that must be in one of the chunks found)
TESTS = [
    ("How long do I have to return something?", "within 30 days"),
    ("When do I get my money back?", "up to 5 working days"),
    ("Is the machine covered if I drop it?", "2 year warranty"),
    ("How fast is express delivery?", "next working day"),
    ("Can I pay with cash?", "do not take cash"),
    ("What does E42 mean?", "E42"),
    ("My coffee tastes like water", "finer grind"),
    ("What can I use to make a cold fruit drink?", "Smoothie blender"),
]

embeddings = OllamaEmbeddings(model="nomic-embed-text")


def check(name, chunk_size, k):
    # Each setup gets its own collection, so the chunks don't mix.
    store = Chroma.from_documents(load_chunks(chunk_size), embeddings, collection_name=name)
    retriever = store.as_retriever(search_kwargs={"k": k})
    passed = 0
    print(f"\n{name}: chunk_size={chunk_size}, k={k}")
    for question, must_have in TESTS:
        docs = retriever.invoke(question)
        ok = any(must_have in doc.page_content.replace("\n", " ") for doc in docs)
        passed += ok   # True counts as 1, False as 0
        print("  ok  " if ok else "  MISS", question)
    print(f"  Score: {passed}/{len(TESTS)}")


check("small-k1", chunk_size=200, k=1)
check("small-k3", chunk_size=200, k=3)
check("big-k1", chunk_size=600, k=1)

# Try it: add a question of your own, or test the hybrid search from lesson 4.
