from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import chromadb
from pypdf import PdfReader

from config import CHROMA_DB_DIR, DEFAULT_MODEL, EMBEDDING_MODEL, client


MATCH_LEVELS = ("Strong", "Moderate", "Weak", "Unsuitable")
DEFAULT_OUTPUT_PATH = Path("match_results.json")
DEFAULT_TOP_K = 10


@dataclass(slots=True)
class CandidateProfile:
    """Aggregated candidate data from the ChromaDB resume collection."""

    candidate_name: str
    file_path: str
    skills: list[str]
    experience_years: float
    highest_education: str
    documents: list[str] = field(default_factory=list)
    embeddings: list[list[float]] = field(default_factory=list)
    chunk_count: int = 0

    @property
    def combined_text(self) -> str:
        return "\n\n".join(self.documents)

    @property
    def centroid_embedding(self) -> list[float]:
        if not self.embeddings:
            return []
        dimension = len(self.embeddings[0])
        centroid = [0.0] * dimension
        for embedding in self.embeddings:
            for index, value in enumerate(embedding):
                centroid[index] += float(value)
        total = float(len(self.embeddings))
        return [value / total for value in centroid]


@dataclass(slots=True)
class RankedCandidate:
    """Final candidate ranking and LLM evaluation payload."""

    candidate_name: str
    file_path: str
    experience_years: float
    highest_education: str
    skills: list[str]
    dense_score: float
    sparse_score: float
    hybrid_score: float
    retrieval_rank: int
    match_score: int
    match_level: str
    matched_skills: list[str]
    missing_skills: list[str]
    strengths: list[str]
    gaps: list[str]
    executive_reasoning: str


class BM25Scorer:
    """Simple BM25 scorer for candidate text retrieval."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.document_count = len(documents)
        self.document_lengths = [len(document) for document in documents]
        self.average_document_length = (sum(self.document_lengths) / self.document_count) if self.document_count else 0.0
        self.document_frequencies: Counter[str] = Counter()
        self.term_frequencies: list[Counter[str]] = []

        for document in documents:
            frequencies = Counter(document)
            self.term_frequencies.append(frequencies)
            self.document_frequencies.update(set(document))

    def score(self, query_tokens: list[str]) -> list[float]:
        if not self.documents or not query_tokens:
            return [0.0] * self.document_count

        scores: list[float] = []
        for index, frequencies in enumerate(self.term_frequencies):
            score = 0.0
            document_length = self.document_lengths[index] or 1
            for token in query_tokens:
                if token not in frequencies:
                    continue
                document_frequency = self.document_frequencies.get(token, 0)
                if document_frequency == 0:
                    continue
                idf = math.log(1 + (self.document_count - document_frequency + 0.5) / (document_frequency + 0.5))
                tf = frequencies[token]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * document_length / max(self.average_document_length, 1e-9))
                score += idf * numerator / denominator
            scores.append(score)
        return scores


@dataclass(slots=True)
class JobDescription:
    """Normalized job description input."""

    jd_id: str
    title: str
    required_experience_years: float
    must_have_skills: list[str]
    description: str

    @property
    def query_text(self) -> str:
        parts = [self.title, self.description, ", ".join(self.must_have_skills)]
        return "\n".join(part for part in parts if part).strip()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def tokenize_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+.#/\-]+", text.lower())


def clean_json_output(content: str) -> str:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def load_job_description(job_description: str | dict[str, Any] | Path) -> JobDescription:
    """Load a job description from a dict, a JSON string, or a JSON file path."""

    payload: dict[str, Any]
    if isinstance(job_description, dict):
        payload = dict(job_description)
    else:
        candidate_path = Path(job_description)
        if candidate_path.exists():
            payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        else:
            payload = json.loads(job_description)

    return JobDescription(
        jd_id=str(payload.get("jd_id") or "JD-UNKNOWN"),
        title=str(payload.get("title") or "Unknown Role"),
        required_experience_years=float(payload.get("required_experience_years") or 0.0),
        must_have_skills=[str(skill).strip() for skill in payload.get("must_have_skills", []) if str(skill).strip()],
        description=str(payload.get("description") or ""),
    )


def load_candidate_pool(chroma_dir: str | Path = CHROMA_DB_DIR, collection_name: str = "resume_collection") -> list[CandidateProfile]:
    """Load and aggregate the indexed resume chunks from ChromaDB."""

    client_db = chromadb.PersistentClient(path=str(Path(chroma_dir)))
    collection = client_db.get_or_create_collection(name=collection_name)

    if collection.count() == 0:
        bootstrap_collection_from_resumes(client_db, collection_name)
        collection = client_db.get_collection(name=collection_name)

    records = collection.get(include=["documents", "embeddings", "metadatas"])

    aggregated: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "candidate_name": "Unknown",
            "file_path": "",
            "skills": set(),
            "experience_years": 0.0,
            "highest_education": "Unknown",
            "documents": [],
            "embeddings": [],
        }
    )

    raw_ids = records.get("ids")
    raw_documents = records.get("documents")
    raw_metadatas = records.get("metadatas")
    raw_embeddings = records.get("embeddings")

    ids = list(raw_ids) if raw_ids is not None else []
    documents = list(raw_documents) if raw_documents is not None else []
    metadatas = list(raw_metadatas) if raw_metadatas is not None else []
    embeddings = list(raw_embeddings) if raw_embeddings is not None else []

    for index, metadata in enumerate(metadatas):
        file_path = str(metadata.get("file_path") or f"chunk-{index}")
        bucket = aggregated[file_path]
        bucket["candidate_name"] = str(metadata.get("candidate_name") or bucket["candidate_name"])
        bucket["file_path"] = file_path
        bucket["highest_education"] = str(metadata.get("highest_education") or bucket["highest_education"])
        bucket["experience_years"] = max(float(bucket["experience_years"]), float(metadata.get("experience_years") or 0.0))

        skills_value = str(metadata.get("skills") or "")
        for skill in [part.strip() for part in skills_value.split(",") if part.strip()]:
            bucket["skills"].add(skill)

        if index < len(documents) and documents[index]:
            bucket["documents"].append(str(documents[index]))
        if index < len(embeddings) and embeddings[index] is not None:
            bucket["embeddings"].append([float(value) for value in embeddings[index]])

    candidates: list[CandidateProfile] = []
    for file_path, data in aggregated.items():
        candidates.append(
            CandidateProfile(
                candidate_name=str(data["candidate_name"]),
                file_path=file_path,
                skills=sorted(data["skills"]),
                experience_years=float(data["experience_years"]),
                highest_education=str(data["highest_education"]),
                documents=list(data["documents"]),
                embeddings=list(data["embeddings"]),
                chunk_count=len(data["documents"]),
            )
        )

    return candidates


def bootstrap_collection_from_resumes(client_db: chromadb.PersistentClient, collection_name: str) -> None:
    """Create the resume collection from generated PDFs when it does not yet exist."""

    root_dir = Path(__file__).resolve().parent
    resume_dir = root_dir / "data" / "resumes"
    pdf_files = sorted(resume_dir.glob("*.pdf"))
    if not pdf_files:
        return

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        text_parts = [page.extract_text() or "" for page in reader.pages]
        resume_text = "\n".join(text_parts).strip()
        if not resume_text:
            continue

        metadata = extract_resume_metadata_locally(resume_text)
        section_map = parse_resume_sections_locally(resume_text)

        chunk_index = 0
        for section_name, section_text in section_map.items():
            for chunk_text in chunk_section_text_locally(section_text):
                formatted_chunk = (
                    f"Candidate: {metadata['candidate_name']} | Section: {section_name}\n"
                    f"Content: {chunk_text}"
                )
                documents.append(formatted_chunk)
                metadatas.append(
                    {
                        "candidate_name": metadata["candidate_name"],
                        "file_path": str(pdf_path.relative_to(root_dir)),
                        "section_name": section_name,
                        "skills": ", ".join(metadata["skills"]),
                        "experience_years": metadata["experience_years"],
                        "highest_education": metadata["highest_education"],
                    }
                )
                ids.append(f"{pdf_path.stem}-{chunk_index}")
                chunk_index += 1

    if not documents:
        return

    embeddings = embed_texts(documents)
    collection = client_db.get_or_create_collection(name=collection_name)
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)


def parse_resume_sections_locally(text: str) -> dict[str, str]:
    """Split resume text into common sections using simple heading detection."""

    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return {}

    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    section_pattern = re.compile(r"^(Education|Experience|Projects|Skills|Certifications)\s*$", re.IGNORECASE)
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
        if section_pattern.match(line):
            flush_section()
            current_section = line.title()
            continue
        if current_section is not None:
            current_lines.append(line)

    flush_section()
    return sections or {"General": normalized}


def chunk_section_text_locally(section_text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Chunk section text with a small overlap to keep context together."""

    text = section_text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def extract_resume_metadata_locally(resume_text: str) -> dict[str, Any]:
    """Infer basic resume metadata from the raw PDF text without an LLM."""

    lines = [line.strip(" •-\t") for line in resume_text.splitlines() if line.strip()]
    candidate_name = lines[0] if lines else "Unknown"

    experience_match = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", resume_text, flags=re.IGNORECASE)
    experience_years = float(experience_match.group(1)) if experience_match else 0.0

    sections = parse_resume_sections_locally(resume_text)
    skills_section = sections.get("Skills", "")
    education_section = sections.get("Education", "Unknown")

    skills = [
        skill.strip()
        for skill in re.split(r"[,\n•;|/]", skills_section)
        if skill.strip()
    ]

    education_lines = [line.strip() for line in education_section.splitlines() if line.strip()]
    highest_education = education_lines[0] if education_lines else education_section.strip() or "Unknown"

    return {
        "candidate_name": candidate_name,
        "skills": skills,
        "experience_years": experience_years,
        "highest_education": highest_education,
    }


def filter_candidate_profiles(candidates: list[CandidateProfile], job_description: JobDescription) -> list[CandidateProfile]:
    """Apply mandatory filters before retrieval."""

    required_skills = {normalize_text(skill) for skill in job_description.must_have_skills}
    filtered: list[CandidateProfile] = []

    for candidate in candidates:
        if candidate.experience_years < job_description.required_experience_years:
            continue

        if required_skills:
            candidate_skill_set = {normalize_text(skill) for skill in candidate.skills}
            candidate_text = normalize_text(candidate.combined_text)
            if not any(skill in candidate_skill_set or skill in candidate_text for skill in required_skills):
                continue

        filtered.append(candidate)

    return filtered


def embed_text(text: str) -> list[float]:
    """Embed text using OpenRouter, falling back to a local hashed embedding if required."""

    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
        return [float(value) for value in response.data[0].embedding]
    except Exception:
        return fallback_embedding(text)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts in one batch, falling back to local vectors when needed."""

    if not texts:
        return []

    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        return [[float(value) for value in item.embedding] for item in response.data]
    except Exception:
        return [fallback_embedding(text) for text in texts]


def fallback_embedding(text: str, dimension: int = 128) -> list[float]:
    """Cheap local fallback embedding based on token hashing."""

    vector = [0.0] * dimension
    for token in tokenize_text(text):
        vector[abs(hash(token)) % dimension] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""

    if not vector_a or not vector_b or len(vector_a) != len(vector_b):
        return 0.0

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(value * value for value in vector_a))
    norm_b = math.sqrt(sum(value * value for value in vector_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def hybrid_retrieve_candidates(
    candidates: list[CandidateProfile],
    job_description: JobDescription,
    top_k: int = DEFAULT_TOP_K,
) -> list[tuple[CandidateProfile, float, float, float]]:
    """Combine dense cosine similarity and BM25 to produce a ranked candidate set."""

    if not candidates:
        return []

    query_embedding = embed_text(job_description.query_text)
    dense_scores = [cosine_similarity(query_embedding, candidate.centroid_embedding) for candidate in candidates]

    bm25 = BM25Scorer([tokenize_text(candidate.combined_text) for candidate in candidates])
    sparse_scores = bm25.score(tokenize_text(job_description.query_text))

    dense_max = max(dense_scores) if dense_scores else 0.0
    sparse_max = max(sparse_scores) if sparse_scores else 0.0

    ranked: list[tuple[CandidateProfile, float, float, float]] = []
    for candidate, dense_score, sparse_score in zip(candidates, dense_scores, sparse_scores):
        dense_norm = dense_score / dense_max if dense_max > 0 else 0.0
        sparse_norm = sparse_score / sparse_max if sparse_max > 0 else 0.0
        hybrid_score = 0.6 * dense_norm + 0.4 * sparse_norm
        ranked.append((candidate, dense_score, sparse_score, hybrid_score))

    ranked.sort(key=lambda item: item[3], reverse=True)
    return ranked[:top_k]


def parse_json_response(content: str) -> dict[str, Any]:
    """Parse a JSON payload from an LLM response, handling markdown fences when present."""

    cleaned = clean_json_output(content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def score_candidate_with_llm(candidate: CandidateProfile, job_description: JobDescription) -> dict[str, Any]:
    """Ask the LLM to score a candidate against the job description."""

    prompt = (
        "You are evaluating a resume candidate against a job description.\n"
        "Return valid JSON only with these fields:\n"
        "{\n"
        '  "match_score": 0,\n'
        '  "match_level": "Strong | Moderate | Weak | Unsuitable",\n'
        '  "matched_skills": ["string"],\n'
        '  "missing_skills": ["string"],\n'
        '  "strengths": ["string"],\n'
        '  "gaps": ["string"],\n'
        '  "executive_reasoning": "string"\n'
        "}\n\n"
        "Job Description:\n"
        f"Title: {job_description.title}\n"
        f"Required Experience: {job_description.required_experience_years}\n"
        f"Must Have Skills: {', '.join(job_description.must_have_skills)}\n"
        f"Description: {job_description.description}\n\n"
        "Candidate:\n"
        f"Name: {candidate.candidate_name}\n"
        f"Experience Years: {candidate.experience_years}\n"
        f"Education: {candidate.highest_education}\n"
        f"Skills: {', '.join(candidate.skills)}\n"
        "Resume Content:\n"
        f"{candidate.combined_text[:5000]}"
    )

    try:
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": "You are a strict resume matching engine. Output JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw_content = response.choices[0].message.content or "{}"
        parsed = parse_json_response(raw_content)
    except Exception:
        parsed = heuristic_llm_fallback(candidate, job_description)

    match_score = int(max(0, min(100, float(parsed.get("match_score") or 0))))
    match_level = str(parsed.get("match_level") or determine_match_level(match_score))
    if match_level not in MATCH_LEVELS:
        match_level = determine_match_level(match_score)

    return {
        "match_score": match_score,
        "match_level": match_level,
        "matched_skills": [str(item) for item in parsed.get("matched_skills", []) if str(item).strip()],
        "missing_skills": [str(item) for item in parsed.get("missing_skills", []) if str(item).strip()],
        "strengths": [str(item) for item in parsed.get("strengths", []) if str(item).strip()],
        "gaps": [str(item) for item in parsed.get("gaps", []) if str(item).strip()],
        "executive_reasoning": str(parsed.get("executive_reasoning") or ""),
    }


def heuristic_llm_fallback(candidate: CandidateProfile, job_description: JobDescription) -> dict[str, Any]:
    """Fallback candidate scoring if the LLM call is unavailable."""

    candidate_skill_set = {normalize_text(skill) for skill in candidate.skills}
    required_skill_set = [normalize_text(skill) for skill in job_description.must_have_skills]
    matched_skills = [skill for skill in job_description.must_have_skills if normalize_text(skill) in candidate_skill_set]
    missing_skills = [skill for skill in job_description.must_have_skills if normalize_text(skill) not in candidate_skill_set]

    overlap_ratio = (len(matched_skills) / len(required_skill_set)) if required_skill_set else 1.0
    experience_ratio = min(candidate.experience_years / max(job_description.required_experience_years, 1.0), 1.5)
    score = int(round(min(100.0, (overlap_ratio * 65.0) + (experience_ratio * 35.0))))

    return {
        "match_score": score,
        "match_level": determine_match_level(score),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "strengths": [f"Experience of {candidate.experience_years:.1f} years", f"Relevant education: {candidate.highest_education}"],
        "gaps": missing_skills[:3],
        "executive_reasoning": "Heuristic fallback used because the LLM response was unavailable. Skill overlap and experience were used for ranking.",
    }


def determine_match_level(match_score: int) -> str:
    """Map a numeric score to a coarse match label."""

    if match_score >= 85:
        return "Strong"
    if match_score >= 70:
        return "Moderate"
    if match_score >= 50:
        return "Weak"
    return "Unsuitable"


def rank_candidates(job_description: JobDescription, top_k: int = DEFAULT_TOP_K) -> list[RankedCandidate]:
    """Run the full filtering, retrieval, scoring, and sorting pipeline."""

    candidates = load_candidate_pool()
    filtered_candidates = filter_candidate_profiles(candidates, job_description)
    ranked_candidates = hybrid_retrieve_candidates(filtered_candidates, job_description, top_k=top_k)

    results: list[RankedCandidate] = []
    for retrieval_rank, (candidate, dense_score, sparse_score, hybrid_score) in enumerate(ranked_candidates, start=1):
        llm_scores = score_candidate_with_llm(candidate, job_description)
        results.append(
            RankedCandidate(
                candidate_name=candidate.candidate_name,
                file_path=candidate.file_path,
                experience_years=candidate.experience_years,
                highest_education=candidate.highest_education,
                skills=candidate.skills,
                dense_score=dense_score,
                sparse_score=sparse_score,
                hybrid_score=hybrid_score,
                retrieval_rank=retrieval_rank,
                match_score=int(llm_scores["match_score"]),
                match_level=str(llm_scores["match_level"]),
                matched_skills=list(llm_scores["matched_skills"]),
                missing_skills=list(llm_scores["missing_skills"]),
                strengths=list(llm_scores["strengths"]),
                gaps=list(llm_scores["gaps"]),
                executive_reasoning=str(llm_scores["executive_reasoning"]),
            )
        )

    results.sort(key=lambda item: item.match_score, reverse=True)
    return results


def export_results(results: list[RankedCandidate], output_path: Path = DEFAULT_OUTPUT_PATH) -> None:
    """Write the final ranking output to disk as JSON."""

    output_path.write_text(json.dumps([asdict(result) for result in results], indent=2), encoding="utf-8")


def load_default_job_description() -> JobDescription:
    """Load the first job description found under the data directory."""

    job_description_dir = Path(__file__).resolve().parent / "data" / "job_descriptions"
    jd_files = sorted(job_description_dir.glob("*.json"))
    if not jd_files:
        raise FileNotFoundError(f"No job description files found in {job_description_dir}")
    return load_job_description(jd_files[0])


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""

    parser = argparse.ArgumentParser(description="Hybrid candidate matcher for RAG profile matching.")
    parser.add_argument("--jd-file", type=Path, help="Path to a JSON job description file.")
    parser.add_argument("--jd-json", type=str, help="Inline JSON string for the job description.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Path to write match_results.json.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of candidates to evaluate.")
    return parser


def run_job_matcher(
    job_description: JobDescription | dict[str, Any] | str | Path | None = None,
    top_k: int = DEFAULT_TOP_K,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
    export: bool = True,
) -> list[dict[str, Any]]:
    """Run the matching pipeline and return JSON-serializable result dictionaries."""

    if job_description is None:
        resolved_job_description = load_default_job_description()
    elif isinstance(job_description, JobDescription):
        resolved_job_description = job_description
    else:
        resolved_job_description = load_job_description(job_description)

    ranked_results = rank_candidates(resolved_job_description, top_k=top_k)
    if export and output_path is not None:
        export_results(ranked_results, output_path)

    return [asdict(result) for result in ranked_results]


def main() -> None:
    """CLI entry point for running the matching pipeline."""

    args = build_arg_parser().parse_args()
    if args.jd_json:
        job_description = args.jd_json
    elif args.jd_file:
        job_description = args.jd_file
    else:
        job_description = None

    results = run_job_matcher(job_description=job_description, top_k=args.top_k, output_path=args.output, export=True)

    resolved_job_description = load_default_job_description() if job_description is None else load_job_description(job_description)
    print(f"Job description: {resolved_job_description.jd_id} - {resolved_job_description.title}")
    print(f"Evaluated {len(results)} candidate(s).")
    print(f"Saved results to {args.output.resolve()}")

    for result in results:
        print(f"- {result.candidate_name}: {result.match_score} ({result.match_level})")


if __name__ == "__main__":
    main()
