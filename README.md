# RAG-Based Job Matching & Candidate Evaluation Engine

A Python-based assignment project that matches candidate resumes against a job description using a hybrid retrieval pipeline, then evaluates the top candidates with an LLM via OpenRouter.

## Project Overview & System Architecture

The system is built around four stages:

1. Synthetic data generation
   - `generate_dataset.py` creates PDF resumes and job description JSON files.
   - `generate_candidates.py` creates a synthetic candidate pool JSON file for testing the ranking pipeline.

2. Resume ingestion and indexing
   - `resume_rag.py` extracts text from PDF resumes.
   - Resumes are parsed into sections such as Education, Experience, Projects, Skills, and Certifications.
   - Resume chunks are embedded and persisted in ChromaDB.

3. Candidate matching
   - `job_matcher.py` loads the indexed resume pool from ChromaDB.
   - It applies metadata filtering based on required experience and skills.
   - It performs hybrid retrieval using:
     - dense vector similarity from embeddings
     - sparse keyword ranking with BM25
   - The top candidates are then evaluated with OpenRouter using `DEFAULT_MODEL`.
   - The LLM returns structured JSON containing match score, match level, matched and missing skills, strengths, gaps, and reasoning.

4. Benchmarking and UI
   - `evaluate_performance.py` measures latency, schema compliance, and score distribution.
   - `app.py` provides a Streamlit dashboard for recruiters.

### Architecture Flow

```mermaid
flowchart LR
    A[PDF Resumes / JD JSON / Candidate Pool JSON] --> B[Data Generation]
    B --> C[resume_rag.py / ChromaDB Index]
    C --> D[job_matcher.py]
    D --> E[Hybrid Retrieval\nBM25 + Embeddings]
    E --> F[OpenRouter LLM Evaluation]
    F --> G[match_results.json]
    F --> H[evaluate_performance.py]
    F --> I[app.py Streamlit Dashboard]
```

## Directory Layout

```text
RAG_Based_Profile_matching/
├── app.py                      # Streamlit UI for recruiter interaction
├── config.py                   # OpenRouter client and shared constants
├── generate_candidates.py      # Synthetic candidate pool generator
├── generate_dataset.py         # Synthetic PDF resume and job description generator
├── job_matcher.py              # Core matching, retrieval, ranking, and export pipeline
├── evaluate_performance.py     # Benchmark script for matcher output
├── resume_rag.py               # Resume ingestion and ChromaDB indexing pipeline
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .env                        # OPENROUTER_API_KEY
├── data/
│   ├── resumes/                # Generated PDF resumes
│   └── job_descriptions/       # Generated JD JSON files
├── chroma_db/                  # Persistent ChromaDB storage
├── candidates_pool.json         # Synthetic candidate pool export
└── match_results.json          # Final ranked match output
```

## Installation & Setup Guide

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the virtual environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you want the Streamlit dashboard, install Streamlit as well:

```bash
pip install streamlit
```

### 4. Configure OpenRouter

Create a `.env` file in the project root and add:

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

The project uses this key through `config.py` to create the OpenRouter client.

## Usage Instructions

### Generate synthetic data

Create PDF resumes and job descriptions:

```bash
python generate_dataset.py
```

Generate a synthetic candidate pool for testing:

```bash
python generate_candidates.py
```

### Run the core matching engine

Run the hybrid retrieval and LLM scoring pipeline:

```bash
python job_matcher.py
```

This writes ranked output to `match_results.json`.

### Run benchmark evaluation

Measure runtime, schema compliance, and match score distribution:

```bash
python evaluate_performance.py
```

### Launch the Streamlit UI

```bash
streamlit run app.py
```

## Structured Output JSON Schema

The benchmark and evaluation layer expects each ranked result to follow this schema:

```json
{
  "candidate_id": "string",
  "match_score": 0,
  "match_level": "Strong | Moderate | Weak | Unsuitable",
  "matched_skills": ["string"],
  "missing_skills": ["string"],
  "strengths": ["string"],
  "gaps_or_concerns": ["string"],
  "reasoning": "string"
}
```

Field rules:
- `candidate_id` must be a string identifier.
- `match_score` must be an integer from 0 to 100.
- `matched_skills`, `missing_skills`, `strengths`, and `gaps_or_concerns` must be arrays of strings.
- `reasoning` must be a plain text explanation.

## Sample Benchmark Performance Results

The table below shows a sample benchmark run from `evaluate_performance.py`.

| Metric | Value |
| --- | ---: |
| Total Execution Time (seconds) | 14.236889 |
| Candidates Evaluated | 5 |
| Average Latency per Candidate (seconds) | 2.847378 |
| JSON Schema Compliance Rate | 100.0% |
| Mean Match Score | 18.8 |
| Max Match Score | 85 |
| Min Match Score | 2 |

## Notes

- `job_matcher.py` uses a hybrid ranking strategy with BM25 and embeddings to shortlist candidates before LLM scoring.
- `resume_rag.py` seeds the ChromaDB collection used by the matcher.
- `app.py` is a front-end wrapper around the same matching pipeline.
- The synthetic generators are designed to make the assignment easy to demo and benchmark end to end.
