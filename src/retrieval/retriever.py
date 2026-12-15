
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# 1. Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# 2. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)

# 3. Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="employee_project",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 4. Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# 5. Ask a test question
query = "How does an employee mark attendance?"

# 6. Retrieve relevant document chunks
results = retriever.invoke(query)

# 7. Display results
print("Question:", query)
print("\nRelevant information:\n")

for i, document in enumerate(results):
    print(f"Result {i + 1}:")
    print(document.page_content)
    print("Page:", document.metadata.get("page"))
    print("-" * 50)
