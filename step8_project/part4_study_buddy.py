"""Step 8, part 4: the finished study buddy.

You build: two tools, and the code that runs the one the model picks.
Same idea as: step6_tools/02_bind_tools.py and 03_tool_loop_by_hand.py
Run:   python part4_study_buddy.py
Check: python check.py 4
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from part2_answer import ask, llm
from part3_quiz import make_quiz, run_quiz

history = []

RULES = SystemMessage(
    "You are a study buddy for the user's PDFs. "
    "Use answer_question for every question, and copy the user's words exactly. "
    "Use start_quiz when the user wants a quiz or a test. "
    "For a greeting or thanks, just reply."
)


@tool
def answer_question(question: str) -> str:
    """Answer a question from the user's PDFs."""
    return ask(question, history)


# TODO 4a: write a second tool, start_quiz(topic: str) -> str.
#          It calls run_quiz(make_quiz(topic)) and returns "Quiz finished."
#          Don't forget @tool and the docstring: the model reads it.

# TODO 4b: put both tools in this dict: tool name -> tool.
tools = {"answer_question": answer_question}


def pick_tool(message):
    """Send the message to the model with the tools. Return its reply (an AIMessage)."""
    # TODO 4c: bind the tools to llm, then invoke it with [RULES, HumanMessage(message)].
    raise NotImplementedError("TODO 4c in part4_study_buddy.py")


def handle(message):
    """Run the tool the model picked, or print its reply if it picked none."""
    reply = pick_tool(message)
    # TODO 4d: if reply.tool_calls is empty, print reply.content.
    #          Otherwise run each call: tools[call["name"]].invoke(call["args"])
    #          The tools print for themselves, so the result does not go back to the model here.
    raise NotImplementedError("TODO 4d in part4_study_buddy.py")


if __name__ == "__main__":
    print('Ask about your PDFs, say "quiz me on ...", or type exit.')
    while True:
        message = input("\nYou: ").strip()
        if message.lower() == "exit":
            break
        if message:
            handle(message)
