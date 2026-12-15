
import os
import time
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


# 1. Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")


# 2. Load PDF and Word documents
documents_folder = Path("data/documents")
all_documents = []

for file_path in documents_folder.iterdir():

    if file_path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(file_path))

    elif file_path.suffix.lower() == ".docx":
        loader = Docx2txtLoader(str(file_path))

    else:
        continue

    documents = loader.load()

    for document in documents:
        document.metadata["source_file"] = file_path.name

    all_documents.extend(documents)


# 3. Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(all_documents)


# 4. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)


# 5. Remove old collection
old_store = Chroma(
    collection_name="employee_project",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

old_store.delete_collection()


# 6. Create a fresh collection
vector_store = Chroma(
    collection_name="employee_project",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# 7. Add chunks in batches
batch_size = 80

for start in range(0, len(chunks), batch_size):

    batch = chunks[start:start + batch_size]

    print(
        f"\nAdding chunks {start + 1} "
        f"to {start + len(batch)}..."
    )

    vector_store.add_documents(batch)

    print("Batch stored successfully!")

    if start + batch_size < len(chunks):
        print("Waiting 65 seconds for API quota...")
        time.sleep(65)


# 8. Display results
print("\nVector database updated successfully!")
print("Total documents/pages/sections:", len(all_documents))
print("Total chunks stored:", len(chunks))
