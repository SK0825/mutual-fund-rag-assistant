import os
import pickle
import fitz
import numpy as np
import faiss

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


SID_FOLDER = "../data/SID"
KIM_FOLDER = "../data/KIM"

VECTOR_STORE_FOLDER = "../vector_store"

INDEX_PATH = os.path.join(
    VECTOR_STORE_FOLDER,
    "all_funds_index.faiss"
)

DOCUMENTS_PATH = os.path.join(
    VECTOR_STORE_FOLDER,
    "all_funds_documents.pkl"
)


def clean_fund_name(filename):
    name = filename.replace(".pdf", "")
    name = name.replace("_SID", "")
    name = name.replace("_KIM", "")
    name = name.replace("_", " ")
    return name


def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)

    text = ""

    for page in doc:
        text += page.get_text()

    return text


def process_folder(folder_path, document_type):
    documents = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    pdf_files = [
        file
        for file in os.listdir(folder_path)
        if file.lower().endswith(".pdf")
    ]

    for file in pdf_files:

        print(f"Processing {document_type}: {file}")

        pdf_path = os.path.join(
            folder_path,
            file
        )

        fund_name = clean_fund_name(file)

        text = extract_text_from_pdf(pdf_path)

        chunks = splitter.split_text(text)

        print(f"Chunks created: {len(chunks)}")

        for i, chunk in enumerate(chunks):

            documents.append(
                {
                    "text": chunk,
                    "metadata": {
                        "fund_name": fund_name,
                        "document_type": document_type,
                        "source_file": file,
                        "chunk_id": i
                    }
                }
            )

    return documents


print("Processing SID documents...")

sid_documents = process_folder(
    SID_FOLDER,
    "SID"
)

print("Processing KIM documents...")

kim_documents = process_folder(
    KIM_FOLDER,
    "KIM"
)

all_documents = sid_documents + kim_documents

print("Total documents:", len(all_documents))

print("Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

texts = [
    doc["text"]
    for doc in all_documents
]

print("Generating embeddings...")

embeddings = model.encode(texts)

embeddings = np.array(
    embeddings
).astype("float32")

print("Building FAISS index...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(embeddings)

print("Saving FAISS index...")

faiss.write_index(
    index,
    INDEX_PATH
)

print("Saving documents...")

with open(
    DOCUMENTS_PATH,
    "wb"
) as f:
    pickle.dump(
        all_documents,
        f
    )

print("Done!")
print("Index saved at:", INDEX_PATH)
print("Documents saved at:", DOCUMENTS_PATH)