
import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# 2. Load PDF
loader = PyPDFLoader("data/documents/ai_notes.pdf")
documents = loader.load()

# 3. Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

# 4. Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=api_key
)

# 5. Extract text from chunks
chunk_texts = [chunk.page_content for chunk in chunks]

# 6. Convert all chunks into vectors
vectors = embeddings.embed_documents(chunk_texts)

# 7. Display results
print("Embeddings created successfully!")
print("Total chunks:", len(chunks))
print("Total vectors:", len(vectors))
print("Vector dimensions:", len(vectors[0]))
print("First 5 values:", vectors[0][:5])
