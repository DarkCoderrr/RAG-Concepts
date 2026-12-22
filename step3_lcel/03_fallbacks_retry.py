"""Step 3, lesson 3: what to do when a step fails.

Concepts: .with_fallbacks() tries another Runnable if the first one raises an
error. .with_retry() runs the same Runnable again a few times. .with_config()
attaches settings (a name, tags) that travel with every call.
Run: python 03_fallbacks_retry.py
"""
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from config import MODEL

prompt = ChatPromptTemplate.from_template("In one sentence: what is {topic}?")

# 1) Fallbacks: the first model does not exist, so Ollama returns an error
#    and LangChain moves on to the real model.
broken_llm = ChatOllama(model="no-such-model", reasoning=False)
good_llm = ChatOllama(model=MODEL, temperature=0.3, reasoning=False)

safe_llm = broken_llm.with_fallbacks([good_llm])
chain = prompt | safe_llm | StrOutputParser()
print("1)", chain.invoke({"topic": "a fallback"}))

# 2) Retry: a function that fails the first 2 times, then works.
attempts = {"n": 0}


def flaky(text):
    attempts["n"] += 1
    print(f"   attempt {attempts['n']}")
    if attempts["n"] < 3:
        raise ConnectionError("pretend the network dropped")
    return text + " (got through)"


flaky_step = RunnableLambda(flaky).with_retry(stop_after_attempt=3)
print("2)", flaky_step.invoke("hello"))

# 3) Config: give the chain a name and tags. You will see these in traces
#    (LangSmith, callbacks in step 4). max_concurrency limits batch() to 1 at a time.
named = chain.with_config(run_name="what_is_chain", tags=["step3", "demo"])
print("3)")
answers = named.batch(
    [{"topic": "retry"}, {"topic": "config"}],
    config={"max_concurrency": 1},
)
for a in answers:
    print("  -", a)
