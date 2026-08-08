from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from pypdf import PdfReader

from config import CHROMA_DB_DIR, DEFAULT_MODEL, EMBEDDING_MODEL, RESUME_DIR, client


SECTION_NAMES = ["Education", "Experience", "Projects", "Skills", "Certifications"]
SECTION_PATTERN = re.compile(r"^(Education|Experience|Projects|Skills|Certifications)\s*$", re.IGNORECASE)


def parse_resume_sections(text: str) -> dict[str, str]:
    """Split resume text into known sections when headers are clear."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return {}

    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    sections: dict[str, str] = {}
    current_section: str | None = None
    current_lines: list[str] = []

    def flush_section() -> None:
        nonlocal current_section, current_lines
        if current_section and current_lines:
            sections[current_section] = "\n".join(current_lines).strip()
        current_section = None
        current_lines = []

    for line in lines:
        match = SECTION_PATTERN.match(line)
        if match:
            flush_section()
            current_section = match.group(1).title()
            continue
        if current_section is None:
            current_lines.append(line)
        else:
            current_lines.append(line)

    flush_section()

    if sections:
        return sections

    return {"General": normalized}


def chunk_section_text(section_name: str, section_text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    if not section_text.strip():
        return []

    chunks: list[str] = []
    start = 0
    while start < len(section_text):
        end = min(len(section_text), start + chunk_size)
        chunk_text = section_text[start:end].strip()
        if not chunk_text:
            break
        chunks.append(chunk_text)
        if end >= len(section_text):
            break
        start = max(0, end - overlap)
    return chunks


def extract_metadata(resume_text: str) -> dict[str, Any]:
    prompt = """
You are extracting structured metadata from a resume.
Return valid JSON only with these keys:
{
  "candidate_name": "string",
  "skills": ["string", "string"],
  "total_experience_years": 0.0,
  "highest_education": "string"
}

Rules:
- candidate_name should be the person's full name if present, otherwise "Unknown".
- skills should be a concise list of technical skills.
- total_experience_years should be a number, likely rounded to one decimal place.
- highest_education should be the highest completed degree or education level.
"""

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": "You extract resume metadata as JSON."},
            {"role": "user", "content": prompt + "\n\nResume Text:\n" + resume_text[:8000]},
        ],
        temperature=0,
    )

    raw_content = response.choices[0].message.content or "{}"
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            parsed = json.loads(cleaned.split("{", 1)[1].rsplit("}", 1)[0])
        except Exception:
            parsed = {}

    return {
        "candidate_name": str(parsed.get("candidate_name") or "Unknown"),
        "skills": [str(skill) for skill in parsed.get("skills", []) if str(skill).strip()],
        "total_experience_years": float(parsed.get("total_experience_years") or 0.0),
        "highest_education": str(parsed.get("highest_education") or "Unknown"),
    }


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        return [item.embedding for item in response.data]
    except Exception:
        return [fallback_embedding(text) for text in texts]


def fallback_embedding(text: str) -> list[float]:
    tokens = re.findall(r"\w+", text.lower())
    vector = [0.0] * 128
    for token in tokens:
        index = abs(hash(token)) % len(vector)
        vector[index] += 1.0
    norm = sum(v * v for v in vector) ** 0.5
    if norm == 0:
        return [0.0] * len(vector)
    return [value / norm for value in vector]


def process_resume(pdf_path: Path, root_dir: Path) -> int:
    reader = PdfReader(str(pdf_path))
    text_parts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text_parts.append(page_text)
    resume_text = "\n".join(text_parts).strip()

    if not resume_text:
        return 0

    metadata = extract_metadata(resume_text)
    section_map = parse_resume_sections(resume_text)

    all_chunks: list[str] = []
    all_metadatas: list[dict[str, Any]] = []
    all_embeddings: list[list[float]] = []

    for section_name, section_text in section_map.items():
        section_chunks = chunk_section_text(section_name, section_text)
        if not section_chunks:
            continue
        for chunk_text in section_chunks:
            formatted_chunk = (
                f"Candidate: {metadata['candidate_name']} | Section: {section_name}\n"
                f"Content: {chunk_text}"
            )
            all_chunks.append(formatted_chunk)
            all_metadatas.append(
                {
                    "candidate_name": metadata["candidate_name"],
                    "file_path": str(pdf_path.relative_to(root_dir)),
                    "section_name": section_name,
                    "skills": ", ".join(metadata["skills"]),
                    "experience_years": metadata["total_experience_years"],
                    "highest_education": metadata["highest_education"],
                }
            )

    if all_chunks:
        embeddings = embed_texts(all_chunks)
        collection = chroma_client.get_or_create_collection(name="resume_collection")
        ids = [f"{pdf_path.stem}-{index}" for index in range(len(all_chunks))]
        collection.add(
            ids=ids,
            documents=all_chunks,
            metadatas=all_metadatas,
            embeddings=embeddings,
        )
        return len(all_chunks)

    return 0


root_dir = Path(__file__).resolve().parent
resume_dir = (root_dir / RESUME_DIR).resolve()
chroma_dir = (root_dir / CHROMA_DB_DIR).resolve()
chroma_dir.mkdir(parents=True, exist_ok=True)
resume_dir.mkdir(parents=True, exist_ok=True)

chroma_client = chromadb.PersistentClient(path=str(chroma_dir))


if __name__ == "__main__":
    pdf_files = sorted(resume_dir.glob("*.pdf"))
    total_chunks = 0
    processed_files = 0

    for pdf_path in pdf_files:
        count = process_resume(pdf_path, root_dir)
        if count:
            processed_files += 1
            total_chunks += count

    print(f"Processed {processed_files} resume file(s).")
    print(f"Indexed {total_chunks} chunk(s) into ChromaDB at {chroma_dir}.")
