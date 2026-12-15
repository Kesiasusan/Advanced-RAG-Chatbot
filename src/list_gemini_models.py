
import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key not found!")

# Create Google Gemini client
client = genai.Client(api_key=api_key)

# Fetch available models
print("\nModels supporting text generation:\n")

for model in client.models.list():

    actions = model.supported_actions or []

    if "generateContent" in actions:
        print(model.name)

