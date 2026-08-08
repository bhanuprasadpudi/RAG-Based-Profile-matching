from __future__ import annotations

import os
from pathlib import Path

from openai import OpenAI
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openrouter_api_key: str | None = Field(default=None, validation_alias="OPENROUTER_API_KEY")


def resolve_openrouter_api_key() -> str:
    settings = Settings()
    key = (settings.openrouter_api_key or os.getenv("OPENROUTER_API_KEY") or "").strip()

    if key and key != "your_openrouter_api_key_here":
        return key

    key = input("Enter your OpenRouter API key: ").strip()
    if not key:
        raise ValueError("OpenRouter API key is required.")

    os.environ["OPENROUTER_API_KEY"] = key
    env_path = Path(".env")
    if env_path.exists():
        content = env_path.read_text(encoding="utf-8")
        if "OPENROUTER_API_KEY=" not in content:
            env_path.write_text(content + f"\nOPENROUTER_API_KEY={key}\n", encoding="utf-8")
        else:
            env_path.write_text(
                "\n".join(
                    line if not line.startswith("OPENROUTER_API_KEY=") else f"OPENROUTER_API_KEY={key}"
                    for line in content.splitlines()
                )
                + "\n",
                encoding="utf-8",
            )
    else:
        env_path.write_text(f"OPENROUTER_API_KEY={key}\n", encoding="utf-8")

    return key


DEFAULT_MODEL = "openai/gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
RESUME_DIR = "./data/resumes"
CHROMA_DB_DIR = "./chroma_db"

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=resolve_openrouter_api_key(),
)


if __name__ == "__main__":
    try:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input="hello",
        )
        print(f"Embedding test passed. Vector length: {len(response.data[0].embedding)}")
    except Exception as exc:
        print(f"Connectivity test failed: {exc}")