"""Step 10, lesson 1: a crew of two agents that work one after the other.

Concepts: an Agent is a role for the model, a Task is one job for one agent, and a
Crew runs the tasks in order. The first task's answer is passed to the second task.
CrewAI is a separate library, so it uses its own LLM class instead of ChatOllama.
Run: python 01_crew.py
"""
import os

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"   # don't send usage data to CrewAI

from crewai import LLM, Agent, Crew, Task

from config import MODEL

# "ollama/" tells CrewAI to use the local Ollama. reasoning_effort="none" turns thinking off.
llm = LLM(model="ollama/" + MODEL, temperature=0, reasoning_effort="none")

# 1) Two agents: the same model, but each gets its own role.
teacher = Agent(
    role="Teacher",
    goal="Explain a topic in simple words",
    backstory="You teach beginners and keep explanations short.",
    llm=llm,
)
quiz_maker = Agent(
    role="Quiz maker",
    goal="Write quiz questions from an explanation",
    backstory="You write short, clear questions for beginners.",
    llm=llm,
)

# 2) Two tasks: what to do, what the answer should look like, and who does it.
explain_task = Task(
    description="Explain this topic: {topic}",
    expected_output="An explanation in 3 sentences.",
    agent=teacher,
)
quiz_task = Task(
    description="Write a quiz about the explanation you were given.",
    expected_output="2 questions, each with its answer.",
    agent=quiz_maker,
)

# 3) The crew runs the tasks in list order. tracing=False: don't send runs to CrewAI's website.
crew = Crew(agents=[teacher, quiz_maker], tasks=[explain_task, quiz_task], tracing=False)
result = crew.kickoff(inputs={"topic": "What is a vector store?"})

# 4) One output per task. result.raw is the last task's answer.
print("1) Teacher:\n", result.tasks_output[0].raw)
print("\n2) Quiz maker:\n", result.raw)
