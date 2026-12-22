"""Step 7, lesson 3: four ways to search the same vector store.

Concepts: plain similarity, MMR (less repetition), a minimum score, and a metadata filter.
Only the embedding model is used. No answer is written, we just look at what was found.
Run: python 03_retrievers.py
"""
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from shop_docs import load_chunks

# "cosine" makes the scores in part 3 easy to read: close to 1 = very similar.
store = Chroma.from_documents(
    load_chunks(),
    OllamaEmbeddings(model="nomic-embed-text"),
    collection_configuration={"hnsw": {"space": "cosine"}},
)


def show(title, docs):
    print(f"\n{title}: {len(docs)} chunk(s)")
    for doc in docs:
        print("  -", doc.page_content.replace("\n", " ")[:90])


question = "What can go wrong with the coffee machine?"

# 1) Similarity (the default): the k closest chunks. They can say nearly the same thing.
similar = store.as_retriever(search_kwargs={"k": 3})
show("1) Similarity", similar.invoke(question))

# 2) MMR: takes the 6 closest chunks, then picks 3 that are not too much alike.
mmr = store.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 6})
show("2) MMR", mmr.invoke(question))

# 3) Minimum score: weak matches are dropped, so you can get fewer than k, or none.
# Scores depend on the embedding model: look at the printed ones, then set LIMIT between them.
LIMIT = 0.6
strict = store.as_retriever(
    search_type="similarity_score_threshold", search_kwargs={"k": 3, "score_threshold": LIMIT}
)
for q in ["How much does shipping cost?", "Who won the football match?"]:
    best, score = store.similarity_search_with_relevance_scores(q, k=1)[0]
    print(f"\n3) {q} Best score: {score:.2f}")
    show(f"   Kept with limit {LIMIT}", strict.invoke(q))

# 4) Metadata filter: search only the chunks with this label.
products_only = store.as_retriever(search_kwargs={"k": 1, "filter": {"kind": "product"}})
show("4) Products only", products_only.invoke(question))
