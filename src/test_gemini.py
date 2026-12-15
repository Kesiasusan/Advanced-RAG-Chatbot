# Step 1: Import required libraries
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Step 2: Load environment variables
load_dotenv()

# Step 3: Retrieve Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

# Step 4: Check whether API key exists
if not api_key:
    raise ValueError("Gemini API key not found!")


# Step 5: Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key,
    temperature=0.2
)


# Step 6: Send a question to Gemini
response = llm.invoke("Explain RAG in two simple sentences.")

# Step 7: Display the response
print(response.content)
