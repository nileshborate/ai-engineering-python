"""AI005 part 1: call a cloud model (Google Gemini) with an API key."""
import os
import time

from dotenv import load_dotenv
from google import genai

load_dotenv()  # copies the lines of .env into environment variables
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
PROMPT = "Explain what an API is in two short lines."

if not os.getenv("GEMINI_API_KEY"):
    raise SystemExit("GEMINI_API_KEY not found. Add it to the .env file.")

client = genai.Client()  # finds GEMINI_API_KEY by itself

start = time.perf_counter()
response = client.models.generate_content(model=MODEL, contents=PROMPT)
seconds = time.perf_counter() - start

print(response.text)
print("-" * 40)
usage = response.usage_metadata
print("Model  :", MODEL)
print("Time   :", round(seconds, 2), "seconds")
print("Tokens :", usage.prompt_token_count, "in,", usage.candidates_token_count, "out,", usage.total_token_count, "total")