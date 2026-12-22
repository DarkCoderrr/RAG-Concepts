"""Step 3, lesson 2: run chains side by side, or pick one by the input.

Concepts: RunnableParallel runs several Runnables on the same input and returns
a dict of their outputs. A plain dict inside a chain means the same thing.
RunnableBranch checks conditions in order and runs the first one that is True.
Run: python 02_parallel_and_branch.py
"""
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch

from config import MODEL

llm = ChatOllama(model=MODEL, temperature=0.3, reasoning=False)


def make_chain(template):
    return ChatPromptTemplate.from_template(template) | llm | StrOutputParser()


# 1) Parallel: two chains get the same {"topic"} input at the same time.
pros = make_chain("List 2 pros of {topic}, one line each.")
cons = make_chain("List 2 cons of {topic}, one line each.")

both = RunnableParallel(pros=pros, cons=cons)
result = both.invoke({"topic": "running LLMs locally"})
print("PROS:\n" + result["pros"])
print("CONS:\n" + result["cons"])

# A dict does the same: {"pros": pros, "cons": cons} becomes a RunnableParallel
# when it is joined with | to other Runnables.

# 2) Branch: pick a route by looking at the input.
classify = make_chain(
    "Is this question about code or about something else? "
    "Answer with one word: code or other.\n\nQuestion: {question}"
)
code_answer = make_chain("You are a senior Python developer. Answer briefly: {question}")
other_answer = make_chain("Answer briefly and simply: {question}")

route = RunnableBranch(
    (lambda d: "code" in d["kind"].lower(), code_answer),
    other_answer,   # the default, used when no condition is True
)

# First add "kind" to the input (classify runs on the question), then branch on it.
chain = {"kind": classify, "question": lambda d: d["question"]} | route

for q in ["How do I reverse a list in Python?", "Why is the sky blue?"]:
    print(f"\nQ: {q}")
    print("A:", chain.invoke({"question": q}))
