from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("sid_text.txt", "r", encoding="utf-8") as f:
    text = f.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_text(text)

print("Total Chunks:", len(chunks))

with open("chunks.txt", "w", encoding="utf-8") as f:
    for i, chunk in enumerate(chunks):
        f.write(f"\n{'='*50}\n")
        f.write(f"CHUNK {i}\n")
        f.write(f"{'='*50}\n")
        f.write(chunk)
        f.write("\n")