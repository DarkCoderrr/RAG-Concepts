"""Step 4, lesson 1: output parsers.

Concepts: a parser is the last step of a chain. It turns the model's reply
(an AIMessage) into something Python can use: a string, a dict or your own
class. Format instructions are the text that tells the model which JSON to write.
Run: python 01_parsers.py
"""
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import (
    JsonOutputParser,
    PydanticOutputParser,
    StrOutputParser,
)
from langchain_core.prompts import ChatPromptTemplate

from config import MODEL


class Book(BaseModel):
    """Facts about one book."""
    title: str = Field(description="Title of the book")
    author: str = Field(description="Full name of the author")
    year: int = Field(description="Year it was first published")


llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)

# 1) StrOutputParser: AIMessage in, string out.
reply = llm.invoke("Name one famous novel. Only the title.")
text = StrOutputParser().invoke(reply)
print("1)", type(reply).__name__, "-> string:", text)

# 2) JsonOutputParser: JSON text in, dict out.
#    get_format_instructions() returns text that describes the JSON we want.
json_parser = JsonOutputParser(pydantic_object=Book)
prompt = ChatPromptTemplate.from_template(
    "Give me facts about the book {book}.\n{format_instructions}"
)
json_prompt = prompt.partial(format_instructions=json_parser.get_format_instructions())
book_dict = (json_prompt | llm | json_parser).invoke({"book": "Dracula"})
print("2)", type(book_dict).__name__, ":", book_dict)

# 3) PydanticOutputParser: JSON text in, Book object out. It also checks the types.
book_parser = PydanticOutputParser(pydantic_object=Book)
book_prompt = prompt.partial(format_instructions=book_parser.get_format_instructions())
book = (book_prompt | llm | book_parser).invoke({"book": "Dracula"})
print("3)", type(book).__name__, ":", book.title, "|", book.author, "|", book.year)

# 4) A bad reply. We write it ourselves, so it fails the same way every time.
bad_reply = '{"title": "Dracula", "author": "Bram Stoker", "year": "long ago"}'
print("4) JsonOutputParser accepts it:", json_parser.invoke(bad_reply))
try:
    book_parser.invoke(bad_reply)
except OutputParserException as error:
    print("   PydanticOutputParser rejects it:", type(error).__name__)

# 5) with_structured_output (step 1): no parser and no format instructions needed.
#    The Book schema is sent to Ollama, which forces the reply to match it.
book = llm.with_structured_output(Book).invoke("Give me facts about the book Dracula.")
print("5)", type(book).__name__, ":", book)
