"""Step 6, lesson 2: tell the model about the tool.

Concepts: bind_tools() sends the tool's label along with every question.
The model never runs the tool. It only replies "please run this tool with these
arguments", and that request is in reply.tool_calls.
Run: python 02_bind_tools.py
"""
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

from config import MODEL

ORDERS = {101: "shipped, arrives Friday", 102: "waiting for payment"}


@tool
def get_order_status(order_id: int) -> str:
    """Get the delivery status of a customer's order."""
    return ORDERS.get(order_id, "order not found")


llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
llm_with_tools = llm.bind_tools([get_order_status])

# 1) This question needs the tool, so the model should ask for it.
reply = llm_with_tools.invoke("Where is my order 101?")
print("1) Text:      ", repr(reply.content))
print("   Tool calls:", reply.tool_calls)

# 2) This one doesn't, so the model should just answer. tool_calls is then an empty list.
reply = llm_with_tools.invoke("Say hello in one short sentence.")
print("2) Text:      ", repr(reply.content))
print("   Tool calls:", reply.tool_calls)
