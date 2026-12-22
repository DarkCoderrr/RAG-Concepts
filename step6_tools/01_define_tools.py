"""Step 6, lesson 1: turn a Python function into a tool.

Concepts: a tool is a normal function plus a label that the model can read.
The label is made from the function's name, its docstring and its argument types.
No model is used in this script.
Run: python 01_define_tools.py
"""
from langchain_core.tools import tool

# Pretend database: order number -> status.
ORDERS = {101: "shipped, arrives Friday", 102: "waiting for payment"}


@tool
def get_order_status(order_id: int) -> str:
    """Get the delivery status of a customer's order."""
    return ORDERS.get(order_id, "order not found")


# 1) The label: this is what the model will see. It never sees the code inside.
print("1) Name:       ", get_order_status.name)
print("   Description:", get_order_status.description)
print("   Arguments:  ", get_order_status.args)

# 2) Run the tool ourselves. The arguments go in as a dict.
print("2) Result:", get_order_status.invoke({"order_id": 101}))
