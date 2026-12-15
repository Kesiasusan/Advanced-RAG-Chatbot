
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader
)

# 1. Locate the documents folder
documents_folder = Path("data/documents")

# 2. Create an empty list
all_documents = []

# 3. Read every supported document
for file_path in documents_folder.iterdir():

    if file_path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(file_path))

    elif file_path.suffix.lower() == ".docx":
        loader = Docx2txtLoader(str(file_path))

    else:
        continue

    # 4. Extract document content
    loaded_documents = loader.load()

    # 5. Store original filename in metadata
    for document in loaded_documents:
        document.metadata["source_file"] = file_path.name

    all_documents.extend(loaded_documents)

# 6. Display results
print("Documents loaded successfully!")

print("Total document pages/sections:", len(all_documents))

for document in all_documents:
    print("\nSource:", document.metadata["source_file"])
    print("Content preview:", document.page_content[:200])
    print("-" * 50)
