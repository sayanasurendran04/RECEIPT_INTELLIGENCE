"""
qa/qa_engine.py
===============
Answer natural language questions over extracted receipt data.

TWO MODES:
  1. Rule-based (fast, no API key needed) — pattern-matches common questions
     against the structured record. Suitable for demos and offline use.

  2. LLM-based (requires OpenAI API key OR a local model via Ollama) —
     constructs a prompt with the JSON record as context and calls the LLM.
     This grounds answers in the extracted data (RAG-lite approach).

Design decision: We use a retrieval-grounded approach rather than asking the
LLM to "read" an image or free text. This avoids hallucination: the LLM only
sees structured data we already trust.
"""

import re
from typing import Optional

# ─── Rule-based QA (no external dependencies) ─────────────────────────────────

QUESTION_PATTERNS = [
    (r"total|amount|cost|how much|price",           "total"),
    (r"date|when|day",                               "date"),
    (r"vendor|store|shop|merchant|restaurant|from",  "vendor"),
    (r"item|product|what.*bought|ordered",           "items"),
    (r"receipt id|id",                               "id"),
]


def answer_rule_based(question: str, record: dict) -> str:
    """
    Match question against known patterns and return the relevant field value.
    Returns a human-readable string.
    """
    q = question.lower()
    for pattern, field in QUESTION_PATTERNS:
        if re.search(pattern, q):
            value = record.get(field, "")
            if field == "items":
                items  = record.get("items", [])
                prices = record.get("prices", [])
                if not items:
                    return "No items found in this receipt."
                if prices and len(prices) == len(items):
                    lines = [f"• {i} — {p}" for i, p in zip(items, prices)]
                else:
                    lines = [f"• {i}" for i in items]
                return "Items purchased:\n" + "\n".join(lines)
            if value:
                return f"The {field} is: **{value}**"
            return f"I couldn't find a {field} in this receipt."
    return "I'm not sure how to answer that. Try asking about the total, date, vendor, or items."


# ─── LLM-based QA ─────────────────────────────────────────────────────────────

def build_qa_prompt(question: str, record: dict) -> str:
    """
    Construct a grounded prompt that includes the receipt's structured data.
    The LLM is instructed to answer ONLY from the provided data.
    """
    import json
    context = json.dumps({
        "vendor":  record.get("vendor", "unknown"),
        "date":    record.get("date", "unknown"),
        "total":   record.get("total", "unknown"),
        "items":   record.get("items", []),
        "prices":  record.get("prices", []),
    }, indent=2)

    return f"""You are a helpful assistant for analyzing receipt data.
Answer the user's question using ONLY the structured receipt data below.
Do not make up information. If the answer is not in the data, say so clearly.

Receipt data:
{context}

Question: {question}

Answer:"""


def answer_with_llm(
    question: str,
    record: dict,
    api_key: Optional[str] = None,
    use_ollama: bool = False,
    ollama_model: str = "mistral",
) -> str:
    """
    Answer using an LLM with the receipt context as grounding.

    Options:
      - api_key set       → OpenAI GPT-3.5-turbo
      - use_ollama=True   → local Ollama (free, no key needed)
      - neither           → falls back to rule-based
    """
    prompt = build_qa_prompt(question, record)

    if use_ollama:
        return _call_ollama(prompt, ollama_model)

    if api_key:
        return _call_openai(prompt, api_key)

    # Graceful fallback
    return answer_rule_based(question, record)


def _call_openai(prompt: str, api_key: str) -> str:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM error: {e}"


def _call_ollama(prompt: str, model: str) -> str:
    """
    Call a locally running Ollama server.
    Start Ollama: ollama serve
    Pull model:   ollama pull mistral
    """
    try:
        import requests
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60,
        )
        return response.json().get("response", "").strip()
    except Exception as e:
        return f"Ollama error: {e}. Is Ollama running?"


# ─── Unified entry point ───────────────────────────────────────────────────────

def answer(
    question: str,
    record: dict,
    mode: str = "rule",          # "rule" | "openai" | "ollama"
    api_key: Optional[str] = None,
    ollama_model: str = "mistral",
) -> str:
    """
    Main QA function called by the API and UI.
    mode="rule"   → no external API, fully offline
    mode="openai" → requires OPENAI_API_KEY
    mode="ollama" → requires local Ollama server
    """
    if mode == "rule":
        return answer_rule_based(question, record)
    elif mode == "openai":
        return answer_with_llm(question, record, api_key=api_key)
    elif mode == "ollama":
        return answer_with_llm(question, record, use_ollama=True, ollama_model=ollama_model)
    else:
        return answer_rule_based(question, record)


# ─── Smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_record = {
        "id": "abc-123",
        "vendor": "Paris Baguette",
        "date": "2024-03-15",
        "total": "$12.50",
        "items": ["Coffee", "Croissant", "Orange Juice"],
        "prices": ["$3.50", "$2.75", "$4.00"],
    }
    questions = [
        "What is the total amount?",
        "When was this receipt issued?",
        "Which store did I visit?",
        "What items did I buy?",
    ]
    for q in questions:
        print(f"Q: {q}")
        print(f"A: {answer(q, sample_record, mode='rule')}\n")
