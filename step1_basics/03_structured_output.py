"""Lesson 3: structured output.

Concepts: getting typed data (not free text) back from a model with a
Pydantic schema. This is how real apps extract fields from emails,
tickets, invoices and reviews.
Run: python 03_structured_output.py
"""
from typing import Literal

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from config import MODEL


class SupportTicket(BaseModel):
    """Key facts pulled out of a customer message."""
    category: Literal["billing", "bug", "feature_request", "other"]
    urgency: int = Field(description="1 (low) to 5 (critical)", ge=1, le=5)
    product: str = Field(description="Product or feature mentioned")
    summary: str = Field(description="One-sentence summary")


llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)
extractor = (
    ChatPromptTemplate.from_messages([
        ("system", "Extract ticket details from the customer message."),
        ("human", "{message}"),
    ])
    | llm.with_structured_output(SupportTicket)
)

emails = [
    "Hi, I was charged twice for my Pro plan this month. Please refund ASAP!",
    "The export-to-PDF button crashes the app every time on Windows 11.",
    "Would love a dark mode in the mobile app someday :)",
]

for email in emails:
    ticket = extractor.invoke({"message": email})
    print(ticket.model_dump())
