"""Step 4, lesson 2: streaming.

Concepts: stream() gives the answer in small pieces while the model is still
writing. astream() is the async version, used in web servers. astream_events()
also reports every step inside the chain (prompt, model, parser).
Run: python 02_streaming.py
"""
import asyncio

from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import MODEL

llm = ChatOllama(model=MODEL, temperature=0.3, reasoning=False)
prompt = ChatPromptTemplate.from_template("Explain {topic} in two sentences.")
chain = prompt | llm | StrOutputParser()

# 1) stream() on the whole chain. Each piece is a short string.
print("1) stream")
for piece in chain.stream({"topic": "streaming"}):
    print(piece, end="", flush=True)
print()


# 2) astream(): the same thing, but Python can do other work between the pieces.
async def show_astream():
    async for piece in chain.astream({"topic": "async code"}):
        print(piece, end="", flush=True)
    print()


# 3) astream_events(): one dict per event. We count the text pieces
#    instead of printing them, so the start and end of each step is easy to see.
async def show_events():
    pieces = 0
    async for event in chain.astream_events({"topic": "events"}, version="v2"):
        if event["event"] == "on_chat_model_stream":
            pieces += 1
        elif event["event"].endswith(("_start", "_end")):
            print("  ", event["event"], "|", event["name"])
    print("   pieces of text from the model:", pieces)


print("2) astream")
asyncio.run(show_astream())
print("3) astream_events")
asyncio.run(show_events())
