"""AI005 part 2: call a free local model with Ollama. No API key, no internet."""
import time

import ollama

MODEL = "gemma3:1b"
PROMPT = "Explain what an API is in two short lines."

start = time.perf_counter()
response = ollama.chat(
    model=MODEL,
    messages=[{"role": "user", "content": PROMPT}],
)
seconds = time.perf_counter() - start

print(response.message.content)
print("-" * 40)
print("Model  :", MODEL)
print("Time   :", round(seconds, 2), "seconds")
print("Tokens :", response.prompt_eval_count, "in,", response.eval_count, "out")