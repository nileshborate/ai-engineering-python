# AI Engineering with Python: Zero to Production

Code for the YouTube playlist by Nilesh Technology.
Each video has its own folder.

Playlist: https://www.youtube.com/playlist?list=PLX_Ds6QzpBy8

## Setup

1. Install uv: https://docs.astral.sh/uv/
2. Run `uv sync` in this folder
3. Copy `.env.example` to `.env` and add your own key
4. Run `uv run ai004-workspace-setup/01_check_setup.py`

## AI005: First LLM call, two ways

1. Get a free Gemini API key: https://aistudio.google.com/app/apikey
2. Put it in `.env` as `GEMINI_API_KEY` (see `.env.example`)
3. Make sure Ollama is running and `gemma3:1b` is pulled
4. Run `uv run ai005-first-llm-call/03_two_ways.py`
