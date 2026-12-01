
# backend/mistral_client.py — Groq API integration

import os
import requests
from dotenv import load_dotenv
from fastapi import HTTPException

load_dotenv()

_api_key = os.getenv("GROQ_API_KEY", "")
_model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
_endpoint = os.getenv(
    "LLM_ENDPOINT",
    "https://api.groq.com/openai/v1"
)

if not _api_key:
    print("WARNING: GROQ_API_KEY is missing.")
else:
    print(f"Groq API ready — model: {_model}")


def post_process_sql(text: str) -> str:
    text = text.strip()

    for fence in ("```sql", "```"):
        if text.startswith(fence):
            text = text[len(fence):]

    if text.endswith("```"):
        text = text[:-3]

    return text.strip()


def call_mistral(prompt: str) -> str:

    if not _api_key:
        raise HTTPException(
            500,
            "GROQ_API_KEY is not configured in backend/.env"
        )

    url = f"{_endpoint.rstrip('/')}/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_api_key}"
    }

    payload = {
        "model": _model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a SQL query generator. "
                    "Given a natural language question and table schema, "
                    "output ONLY a valid SQLite SQL query, or EXACTLY "
                    "'invalid input' when the question is meaningless. "
                    "No explanation, markdown or backticks."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_completion_tokens": 2048,
        "temperature": 0.1
    }

    try:
        resp = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=30
        )

    except requests.exceptions.Timeout:
        raise HTTPException(504, "Groq API request timed out.")

    except requests.exceptions.ConnectionError:
        raise HTTPException(502, "Cannot connect to Groq API.")
    except requests.exceptions.RequestException as exc:
        raise HTTPException(502, f"Groq API request failed: {exc}")

    if resp.status_code != 200:
        raise HTTPException(
            502,
            f"Groq API error ({resp.status_code}): {resp.text[:300]}"
        )

    try:
        data = resp.json()
        text = data["choices"][0]["message"]["content"]

    except (ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(
            502,
            f"Invalid response from Groq: {resp.text[:300]}"
        )

    if not isinstance(text, str):
        raise HTTPException(502, "Groq returned a response without text content.")

    text = post_process_sql(text)
    if not text:
        raise HTTPException(502, "Groq returned an empty response.")

    return text
