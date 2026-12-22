"""Step 9, lesson 2: an agent that remembers the conversation.

Concepts: a checkpointer saves the messages after each step. The thread_id says which
conversation they belong to. This does the job of our histories dict from step 5.
Run: python 02_agent_memory.py
"""
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from config import MODEL

ORDERS = {101: "shipped, arrives Friday", 102: "waiting for payment"}


@tool
def get_order_status(order_id: int) -> str:
    """Get the delivery status of a customer's order."""
    return ORDERS.get(order_id, "order not found")


llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
agent = create_agent(
    model=llm,
    tools=[get_order_status],
    system_prompt="You are a shop assistant. Answer in one short sentence.",
    checkpointer=InMemorySaver(),   # the only new line. Kept in RAM: gone when the script ends.
)


def chat(thread_id, question):
    config = {"configurable": {"thread_id": thread_id}}
    # We send only the new message. The agent adds the old ones of this thread itself.
    result = agent.invoke({"messages": [HumanMessage(question)]}, config=config)
    print(f"\n[{thread_id}] Q: {question}")
    print("A:", result["messages"][-1].content)
    print("Messages saved in this thread:", len(result["messages"]))


chat("user-1", "Hi, I am Sam and my order number is 101.")
chat("user-1", "Where is my order?")   # remembers 101
chat("user-2", "What is my name?")     # another thread, so it doesn't know
