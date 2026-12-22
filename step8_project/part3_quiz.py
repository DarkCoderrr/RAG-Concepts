"""Step 8, part 3: make a quiz from the PDFs.

You build: a class for the quiz, and a chain that fills it in.
Same idea as: step1_basics/03_structured_output.py
Run:   python part3_quiz.py
Check: python check.py 3
"""
from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from part2_answer import llm, retriever


class QuizQuestion(BaseModel):
    """One multiple-choice question."""
    question: str = Field(description="The question")
    a: str = Field(description="Option A")
    b: str = Field(description="Option B")
    c: str = Field(description="Option C")
    correct: Literal["a", "b", "c"] = Field(description="Letter of the correct option")


class Quiz(BaseModel):
    """A short quiz."""
    # TODO 3a: add one field called questions. Its type is list[QuizQuestion].


def make_quiz(topic):
    """Return a Quiz with 3 questions about the topic, made only from the PDFs."""
    # TODO 3b: search with the retriever and join the chunks into one context string (as in part 2).
    # TODO 3c: build prompt | llm.with_structured_output(Quiz), invoke it and return the quiz.
    raise NotImplementedError("TODO 3b, 3c in part3_quiz.py")


def run_quiz(quiz):
    """Ask each question in the terminal and count the points. Ready to use."""
    score = 0
    for q in quiz.questions:
        print(f"\n{q.question}\n  a) {q.a}\n  b) {q.b}\n  c) {q.c}")
        if input("Your answer: ").strip().lower() == q.correct:
            print("Correct!")
            score += 1
        else:
            print("No, it was", q.correct)
    print(f"\nScore: {score} of {len(quiz.questions)}")


if __name__ == "__main__":
    run_quiz(make_quiz("watering a Moonleaf"))
