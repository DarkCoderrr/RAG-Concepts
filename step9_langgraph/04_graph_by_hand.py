"""Step 9, lesson 4: build the agent of lesson 1 yourself, as a graph.

Concepts: LangGraph describes an app as a graph. State = the data passed around,
node = a function that does one job, edge = which node comes next.
create_agent builds a graph like this one for you.
Run: python 04_graph_by_hand.py
"""
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from config import MODEL

ORDERS = {101: "shipped, arrives Friday", 102: "waiting for payment"}


@tool
def get_order_status(order_id: int) -> str:
    """Get the delivery status of a customer's order."""
    return ORDERS.get(order_id, "order not found")


llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
llm_with_tools = llm.bind_tools([get_order_status])


# 1) Node: gets the state (a dict with "messages"), returns what to add to it.
def call_model(state):
    print("   node: model")
    reply = llm_with_tools.invoke(state["messages"])
    return {"messages": [reply]}   # MessagesState adds this to the list, it doesn't replace it


# 2) Decision: after the model, run the tool or stop?
def next_step(state):
    if state["messages"][-1].tool_calls:
        return "tools"
    return END


# 3) Build the graph: the nodes first, then the edges between them.
builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_node("tools", ToolNode([get_order_status]))   # ready-made node that runs the tools
builder.add_edge(START, "model")
builder.add_conditional_edges("model", next_step, ["tools", END])
builder.add_edge("tools", "model")   # this edge back to the model makes the loop
graph = builder.compile()

# 4) Use it exactly like the agent in lesson 1.
for question in ["Where is my order 101?", "Say hello in one short sentence."]:
    print("\nQ:", question)
    result = graph.invoke({"messages": [HumanMessage(question)]})
    print("A:", result["messages"][-1].content)
