
import os
from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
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


# 4. Query routing
def get_retriever(question):

    question = question.lower()

    ai_keywords = [
        "adversarial",
        "minimax",
        "game",
        "search",
        "artificial intelligence",
        "ai",
        "heuristic",
        "pruning",
        "algorithm"
    ]

    employee_keywords = [
        "employee",
        "attendance",
        "leave",
        "admin",
        "check-in",
        "check-out",
        "salary",
        "staff"
    ]

    is_ai_question = any(
        keyword in question for keyword in ai_keywords
    )

    is_employee_question = any(
        keyword in question for keyword in employee_keywords
    )

    metadata_filter = None

    if is_ai_question and not is_employee_question:

        metadata_filter = {
            "source_file": "ai_module-3notes.docx"
        }

        print("\nRouting: AI Module 3 notes")

    elif is_employee_question and not is_ai_question:

        metadata_filter = {
            "source_file": "ai_notes.pdf"
        }

        print("\nRouting: Employee project report")

    else:

        print("\nRouting: Searching all documents")

    search_kwargs = {
        "k": 4,
        "fetch_k": 12,
        "lambda_mult": 0.7
    }

    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs
    )


# 5. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)


# 6. Initialize conversation memory
chat_history = []


# 7. Start interactive chatbot
print("\nEmployee Assistant Chatbot")
print("Type 'exit' to stop the chatbot.\n")

print("Knowledge sources:")
print("- ai_notes.pdf")
print("- ai_module-3notes.docx\n")


while True:

    # Get question from user
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    if not question:
        continue

    # 8. Retrieve relevant document chunks
    retriever = get_retriever(question)

    documents = retriever.invoke(question)

    context = "\n\n".join(
        document.page_content for document in documents
    )

    # 9. Convert previous conversation into text
    history = ""

    for message in chat_history:
        history += f"{message['role']}: {message['content']}\n"

    # 10. Prepare prompt
    prompt = f"""
You are an assistant for an Employee Attendance
and Leave Management System.

Use the conversation history to understand follow-up questions.
Answer using ONLY the retrieved context.
Do not invent information.
If information is unavailable, say so clearly.

Conversation history:
{history}

Retrieved context:
{context}

Current question:
{question}

Answer:
"""

    # 11. Generate answer using Gemini
    response = llm.invoke(prompt)

    # 12. Extract clean answer
    if isinstance(response.content, list):
        answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    else:
        answer = response.content

    # 13. Display answer
    print("\nChatbot:", answer)

    # 14. Display sources
    print("\nSources:")

    for document in documents:

        source = document.metadata.get("source_file", "Unknown")
        page = document.metadata.get("page")

        if isinstance(page, int):
            page_number = page + 1
            print(f"- {source} | Page {page_number}")
        else:
            print(f"- {source}")

    print()

    # 15. Save conversation history
    chat_history.append({
        "role": "User",
        "content": question
    })

    chat_history.append({
        "role": "Assistant",
        "content": answer
    })
