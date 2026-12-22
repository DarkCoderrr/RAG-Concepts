"""Step 9, lesson 3: ask a person before a risky tool runs.

Concepts: the agent stops before cancel_order and waits for your yes or no.
Command(resume=...) sends your answer and the agent continues from where it stopped.
It needs a checkpointer, because that is where the stopped agent is saved.
Run: python 03_human_approval.py   (run it twice: answer y, then n)
"""
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from config import MODEL

ORDERS = {101: "shipped, arrives Friday", 102: "waiting for payment"}


@tool
def get_order_status(order_id: int) -> str:
    """Get the delivery status of a customer's order."""
    return ORDERS.get(order_id, "order not found")


@tool
def cancel_order(order_id: int) -> str:
    """Cancel a customer's order."""
    if order_id not in ORDERS:
        return "order not found"
    ORDERS[order_id] = "cancelled"
    return f"order {order_id} is cancelled"


llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
agent = create_agent(
    model=llm,
    tools=[get_order_status, cancel_order],
    system_prompt="You are a shop assistant. When asked to cancel an order, call cancel_order "
                  "right away. The app asks for confirmation, so you don't have to.",
    # Only cancel_order needs a yes. get_order_status just reads, so it runs freely.
    middleware=[HumanInTheLoopMiddleware(
        interrupt_on={"cancel_order": {"allowed_decisions": ["approve", "reject"]}}
    )],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "user-1"}}

# 1) Ask. If the model wants cancel_order, the agent stops and invoke() returns early.
result = agent.invoke({"messages": [HumanMessage("Please cancel my order 102.")]}, config=config)

# 2) "__interrupt__" is in the result only when the agent is waiting for us.
while "__interrupt__" in result:
    decisions = []
    for request in result["__interrupt__"][0].value["action_requests"]:
        print("The agent wants to run:", request["name"], request["args"])
        if input("Allow it? (y/n): ").strip().lower() == "y":
            decisions.append({"type": "approve"})
        else:
            decisions.append({"type": "reject", "message": "The user said no. Do not try again."})
    # 3) Continue the same thread with our decisions.
    result = agent.invoke(Command(resume={"decisions": decisions}), config=config)

print("A:", result["messages"][-1].content)
print("Order 102 is now:", ORDERS[102])   # proof: did the tool really run?
