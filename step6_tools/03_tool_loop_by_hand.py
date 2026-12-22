"""Step 6, lesson 3: run the tool and give the result back to the model.

Concepts: the model asks for a tool, our code runs it, and the result goes back
as a ToolMessage. We repeat this until the model answers without asking for a tool.
An agent (step 9) is this same loop, written for you.
Run: python 03_tool_loop_by_hand.py
"""
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from config import MODEL

ORDERS = {101: "shipped, arrives Friday", 102: "waiting for payment"}


@tool
def get_order_status(order_id: int) -> str:
    """Get the delivery status of a customer's order."""
    return ORDERS.get(order_id, "order not found")


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


# Tool name -> tool, so we can find the one the model asked for.
tools = {"get_order_status": get_order_status, "multiply": multiply}

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
llm_with_tools = llm.bind_tools(list(tools.values()))


def ask(question):
    print("\nQ:", question)
    messages = [HumanMessage(question)]
    for _ in range(5):   # at most 5 rounds, so it can never run forever
        reply = llm_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:   # no tool wanted: this is the final answer
            print("A:", reply.content)
            return
        for call in reply.tool_calls:
            result = tools[call["name"]].invoke(call)   # gives a ToolMessage
            print("   Tool:", call["name"], call["args"], "->", result.content)
            messages.append(result)
    print("Stopped after 5 rounds without a final answer.")


ask("Where is my order 101?")
ask("What is 37.5 times 12?")
ask("Say hello in one short sentence.")
