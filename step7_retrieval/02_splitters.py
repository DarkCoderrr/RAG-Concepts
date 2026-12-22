"""Step 7, lesson 2: cut text into chunks, and see what each setting does.

Concepts: chunk_size is the most characters a chunk may have.
chunk_overlap repeats the end of one chunk at the start of the next one.
No model is used in this script.
Run: python 02_splitters.py
"""
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

TEXT = (
    "You can send any item back within 30 days of delivery. "
    "The item must be unused and in its original box. "
    "We refund the money to the card you paid with. "
    "This takes up to 5 working days after the item reaches us."
)


def show(title, chunks):
    print(f"\n{title}: {len(chunks)} chunk(s)")
    for chunk in chunks:
        print(f"  [{len(chunk)}] {chunk}")


# 1) Small chunks and big chunks.
small = RecursiveCharacterTextSplitter(chunk_size=60, chunk_overlap=0)
show("Size 60", small.split_text(TEXT))
big = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=0)
show("Size 120", big.split_text(TEXT))

# 2) Overlap: the last words of a chunk are repeated in the next chunk.
overlap = RecursiveCharacterTextSplitter(chunk_size=60, chunk_overlap=20)
show("Size 60, overlap 20", overlap.split_text(TEXT))

# 3) The simple splitter cuts only at one separator (a blank line by default).
# TEXT has no blank line, so it stays in one piece, longer than chunk_size.
simple = CharacterTextSplitter(chunk_size=60, chunk_overlap=0)
show("CharacterTextSplitter, size 60", simple.split_text(TEXT))

# Try it: change chunk_size to 200 and see how many chunks you get.
