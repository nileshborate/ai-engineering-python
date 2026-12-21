"""AI004: check that the AI workspace is ready."""

import json
import os
import platform
from importlib.metadata import version
from urllib.request import urlopen

from dotenv import load_dotenv

PACKAGES = ["numpy", "pandas", "matplotlib", "scikit-learn"]
OLLAMA_URL = "http://localhost:11434/api/tags"


def local_models():
    """Return the model names that Ollama has on this computer."""
    with urlopen(OLLAMA_URL, timeout=3) as response:
        data = json.load(response)
    return [model["name"] for model in data["models"]]


def hide(secret):
    """Show only the last 4 characters of a secret."""
    return "*" * 8 + secret[-4:]


print("1. Python  :", platform.python_version())

print("2. Packages")
for name in PACKAGES:
    print(f"   {name:14} {version(name)}")

try:
    models = local_models()
    print("3. Ollama  : running, models =", models)
except OSError:
    print("3. Ollama  : NOT running. Open the Ollama app.")

load_dotenv()
key = os.getenv("DEMO_API_KEY")
if key:
    print("4. API key : loaded", hide(key))
else:
    print("4. API key : NOT found. Check the .env file.")