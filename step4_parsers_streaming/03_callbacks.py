"""Step 4, lesson 3: callbacks.

Concepts: a callback handler is a class whose methods LangChain calls for you
when something happens: a step starts, a step ends, the model answers. Used for
logging, timing and counting tokens without changing the chain itself.
Run: python 03_callbacks.py
"""
import time

from langchain_ollama import ChatOllama
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import MODEL


class StepLogger(BaseCallbackHandler):
    """Prints when each step starts and ends, and how long the model took."""

    def __init__(self):
        self.names = {}         # run_id -> step name
        self.model_start = {}   # run_id -> time the model started

    # The chain itself and its prompt and parser steps.
    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        self.names[run_id] = kwargs.get("name")
        print("[start]", self.names[run_id])

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        print("[end]  ", self.names[run_id])

    # The chat model.
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.model_start[run_id] = time.perf_counter()
        print("[start] model")

    def on_llm_end(self, response, *, run_id, **kwargs):
        seconds = time.perf_counter() - self.model_start[run_id]
        usage = response.generations[0][0].message.usage_metadata
        print(f"[end]   model, {seconds:.1f} s, {usage['output_tokens']} tokens written")


llm = ChatOllama(model=MODEL, temperature=0.3, reasoning=False)
prompt = ChatPromptTemplate.from_template("In one sentence: what is {topic}?")
chain = prompt | llm | StrOutputParser()

# 1) Pass the handler in the config of one call.
answer = chain.invoke({"topic": "a callback"}, config={"callbacks": [StepLogger()]})
print("1)", answer)

# 2) Or attach it to the chain, so every call uses it.
logged_chain = chain.with_config(run_name="my_chain", callbacks=[StepLogger()])
print("2)", logged_chain.invoke({"topic": "a trace"}))
