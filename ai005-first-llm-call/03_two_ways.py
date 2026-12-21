"""AI005 part 3: the same prompt, two ways. Cloud model vs local model."""
import os
import time

import ollama
from dotenv import load_dotenv
from google import genai

load_dotenv()
PROMPT = "Explain what an API is in two short lines."
CLOUD_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
LOCAL_MODEL = "gemma3:1b"


def ask_cloud(prompt):
    """Send the prompt to Gemini on Google's servers."""
    client = genai.Client()
    response = client.models.generate_content(model=CLOUD_MODEL, contents=prompt)
    return response.text


def ask_local(prompt):
    """Send the prompt to Gemma, running on this laptop."""
    response = ollama.chat(
        model=LOCAL_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.message.content


def run(name, ask):
    """Call one model, time it, and never crash the whole script."""
    start = time.perf_counter()
    try:
        answer = ask(PROMPT)
    except Exception as error:
        answer = f"FAILED: {type(error).__name__}"
    seconds = time.perf_counter() - start
    print(f"=== {name}  ({seconds:.1f} s)")
    print(answer.strip())
    print()


run(f"Cloud: {CLOUD_MODEL}", ask_cloud)
run(f"Local: {LOCAL_MODEL}", ask_local)