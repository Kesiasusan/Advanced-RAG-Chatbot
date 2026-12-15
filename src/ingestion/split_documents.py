
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Locate documents folder
documents_folder = Path("data/documents")

# 2. Store all documents
all_documents = []

# 3. Load PDF and Word documents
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


# 4. Initialize text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# 5. Split all documents
chunks = text_splitter.split_documents(all_documents)


# 6. Display results
print("Document splitting completed!")

print("Total documents/pages/sections:", len(all_documents))
print("Total chunks created:", len(chunks))

for i, chunk in enumerate(chunks[:5]):
    print(f"\nChunk {i + 1}")
    print("Source:", chunk.metadata["source_file"])
    print("Content:", chunk.page_content[:200])
    print("-" * 50)
