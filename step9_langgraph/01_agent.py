"""Step 9, lesson 1: an agent, the step 6 loop written for you.

Concepts: create_agent() takes a model and a list of tools. It runs the loop we wrote
by hand in step 6: the model asks for a tool, the tool runs, the result goes back,
until the model answers.
Run: python 01_agent.py
"""
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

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


# 1) Build the agent. No bind_tools and no loop: create_agent does both.
llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
agent = create_agent(
    model=llm,
    tools=[get_order_status, multiply],
    system_prompt="You are a shop assistant. Answer in one short sentence.",
)


# 2) Ask. The result is a dict, and result["messages"] is the whole conversation.
def ask(question):
    print("\nQ:", question)
    result = agent.invoke({"messages": [HumanMessage(question)]})
    for message in result["messages"]:
        # type is "human", "ai" or "tool". Only an AI message has tool_calls.
        print("  ", message.type, "|", message.content, getattr(message, "tool_calls", ""))
    print("A:", result["messages"][-1].content)   # the last message is the answer


ask("Where is my order 101?")
ask("What is 37.5 times 12?")
ask("Say hello.")
