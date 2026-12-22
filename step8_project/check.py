"""Checks your work, one part at a time. You don't change this file.

Run: python check.py 1     (then 2, 3 and 4)
The checks use pdfs/moonleaf_notes.pdf. The Moonleaf is a made-up plant, so a
right answer must come from the PDF and not from what the model already knows.
"""
import sys


def check(name, passed, hint):
    print("PASS " if passed else "FAIL ", name)
    if not passed:
        print("      Hint:", hint)


def check_1():
    from part1_index import get_store, load_chunks
    chunks = load_chunks()
    check("load_chunks returns chunks", bool(chunks), "is there a PDF in pdfs/?")
    check("no chunk is longer than 1000", all(len(c.page_content) <= 1000 for c in chunks),
          "split the docs before you return them")
    found = get_store().similarity_search("How often should I water a Moonleaf?", k=3)
    check("the store finds the watering page", any("9 days" in d.page_content for d in found),
          "delete the chroma_db folder and run this again")


def check_2():
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage, HumanMessage
    from part2_answer import ask, get_sources, rewrite_question
    chat = [HumanMessage("What is a Moonleaf?"), AIMessage("A made-up house plant.")]
    full = rewrite_question("How often should I water it?", chat)
    print("      Rewritten question:", full)
    check("the rewritten question names the plant", "moonleaf" in full.lower(),
          "is the history in the rewrite prompt?")
    page = Document(page_content="x", metadata={"source": "pdfs/a.pdf", "page": 1})
    check("get_sources gives the name and page once", get_sources([page, page]) == ["a.pdf, page 2"],
          'it should return ["a.pdf, page 2"] here')
    history = []
    answer = ask("How often should I water a Moonleaf?", history)
    check("the answer comes from the PDF", "9" in answer or "nine" in answer.lower(),
          "is {context} in the answer prompt?")
    check("history got 2 new messages", len(history) == 2, "append a HumanMessage and an AIMessage")


def check_3():
    from part3_quiz import Quiz, make_quiz
    check("Quiz has a questions field", "questions" in Quiz.model_fields, "see TODO 3a")
    quiz = make_quiz("watering a Moonleaf")
    check("make_quiz returns a Quiz", isinstance(quiz, Quiz), "use with_structured_output(Quiz)")
    check("the quiz has 3 questions", len(quiz.questions) == 3, "ask for exactly 3 in the prompt")
    print("      First question:", quiz.questions[0].question if quiz.questions else "none")


def check_4():
    import part4_study_buddy as buddy
    for message, wanted in [("How often should I water a Moonleaf?", "answer_question"),
                            ("Quiz me on watering", "start_quiz")]:
        names = [call["name"] for call in buddy.pick_tool(message).tool_calls]
        check(f"{message!r} picks {wanted}", names == [wanted],
              f"it picked {names}; look at the tools and their docstrings")
    check("both tools are in the dict", set(buddy.tools) == {"answer_question", "start_quiz"}, "see TODO 4b")
    buddy.handle("How often should I water a Moonleaf?")
    check("handle ran the tool", len(buddy.history) == 2, "see TODO 4d")


checks = {"1": check_1, "2": check_2, "3": check_3, "4": check_4}

if len(sys.argv) != 2 or sys.argv[1] not in checks:
    print("Run it with a part number, for example: python check.py 1")
else:
    try:
        checks[sys.argv[1]]()
    except NotImplementedError as todo:
        print("NEXT ", todo)
