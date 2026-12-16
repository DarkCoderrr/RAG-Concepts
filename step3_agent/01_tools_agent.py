"""Step 3, lesson 1: an agent that decides which tool to use.

Concepts: @tool turns a Python function into a tool the model can call.
create_agent builds a loop: model -> (tool call -> tool result -> model)* -> final answer.
The model chooses the tools; your code never says "now call multiply".
Run: python 01_tools_agent.py   (needs step2_rag/03_rag_multi_docs.py to have run once)
"""
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

from config import MODEL

# The saved store from Step 2 (5 LangChain doc pages), reused as a search tool.
DB_FOLDER = Path(__file__).parent.parent / "step2_rag" / "chroma_db_multi"
store = Chroma(persist_directory=str(DB_FOLDER), embedding_function=OllamaEmbeddings(model="nomic-embed-text"))
retriever = store.as_retriever(search_kwargs={"k": 3})


# 1) Tools: normal functions + @tool. The docstring tells the model what the tool does.
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


@tool
def search_langchain_docs(query: str) -> str:
    """Search the LangChain documentation. Use it for any question about LangChain."""
    found = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in found)


# 2) The agent: a model + a list of tools + instructions.
llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
agent = create_agent(
    model=llm,
    tools=[multiply, word_count, search_langchain_docs],
    system_prompt="You are a helpful assistant. Use the tools when they help. Answer briefly.",
)


# 3) Ask, then show every step the agent took.
def ask(question):
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(f"\n=== {question}")
    for msg in result["messages"][1:]:          # [1:] skips our own question
        if msg.type == "ai" and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"  model calls tool: {call['name']}({call['args']})")
        elif msg.type == "tool":
            print(f"  tool {msg.name} returned: {msg.content[:80]!r}")
        elif msg.type == "ai":
            print(f"  final answer: {msg.content}")


ask("What is 12.5 times 8?")
ask("How many words are in 'LangChain makes building LLM apps easier'?")
ask("What does with_structured_output do in LangChain?")
ask("Hi, who are you?")
