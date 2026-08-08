# Context & Tech Stack
- Project: RAG-based Resume Profile Matching Engine
- Language: Python 3.10+
- Vector DB: ChromaDB (Persistent Client)
- Embeddings & LLM: OpenRouter API (`openai` Python SDK with `base_url="https://openrouter.ai/api/v1"`)
- Document Parsing: `pypdf` or `pdfplumber`

# Coding Standards
1. Use strict type hinting and dataclasses/Pydantic models where appropriate.
2. Handle API errors, rate limits, and missing fields gracefully.
3. Keep code modular: separate ingestion, metadata extraction, search, and scoring.
4. Always return valid, parsable JSON when requesting LLM structured output.Installing packages