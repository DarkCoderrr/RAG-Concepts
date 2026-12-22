"""Step 8, part 2: answer questions from the PDFs, with memory, streaming and sources.

You build: rewrite the question -> search -> stream the answer -> show the sources.
Same idea as: step5_chat_history/04_chat_with_docs.py and step4_parsers_streaming/02_streaming.py
Run:   python part2_answer.py
Check: python check.py 2
"""
import os

from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import MODEL
from part1_index import get_store

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
retriever = get_store().as_retriever(search_kwargs={"k": 3})


def rewrite_question(question, history):
    """Turn a follow-up like "How often should I water it?" into a full question."""
    if not history:   # first question: nothing to add
        return question
    # TODO 2a: build the rewrite chain (prompt | llm | StrOutputParser()) and return its answer.
    raise NotImplementedError("TODO 2a in part2_answer.py")


def get_sources(found):
    """Turn the found chunks into a list like ["moonleaf_notes.pdf, page 2"]."""
    sources = []
    for doc in found:
        # TODO 2b: make the text "file name, page number" and add it if it is not in the list yet.
        #          Hint: os.path.basename("pdfs/a.pdf") gives "a.pdf".
        #          Hint: doc.metadata["page"] starts at 0, and people count from 1.
        raise NotImplementedError("TODO 2b in part2_answer.py")
    return sources


def ask(question, history):
    """Print the answer while it is written, then the sources. Return the answer."""
    found = retriever.invoke(rewrite_question(question, history))
    context = "\n\n".join(doc.page_content for doc in found)

    answer = ""
    # TODO 2c: build the answer chain: system message with {context}, then the history,
    #          then the question. Tell the model to answer only from the context.
    # TODO 2d: use a for loop over chain.stream({...}). Print each piece and add it to answer.
    # TODO 2e: after the loop, add the question and the answer to history as two messages.
    raise NotImplementedError("TODO 2c, 2d, 2e in part2_answer.py")

    print("\nSources:", get_sources(found))
    return answer


if __name__ == "__main__":
    history = []
    for question in ["What is a Moonleaf?", "How often should I water it?"]:
        print("\nQ:", question)
        ask(question, history)
