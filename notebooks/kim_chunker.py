from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

print("Reading text...")

with open(
    "kim_text.txt",
    "r",
    encoding="utf-8"
) as f:
    text = f.read()

print("Creating chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_text(text)

print("Total Chunks:", len(chunks))

print("\nFirst Chunk:\n")
print(chunks[0])

print("\nLength of First Chunk:")
print(len(chunks[0]))