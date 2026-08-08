from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

import job_matcher as job_matcher_module
from job_matcher import run_job_matcher


APP_TITLE = "AI Candidate Matcher & Recruiter Dashboard"
DEFAULT_JOB_DESCRIPTION = {
    "jd_id": "JD-CUSTOM",
    "title": "Senior AI Engineer",
    "required_experience_years": 2,
    "must_have_skills": ["Python", "RAG", "LLM", "OpenAI API"],
    "description": "Paste or edit the job description here. The app will use this input to run the matching engine.",
}
MATCH_LEVEL_STYLES = {
    "Strong": {"bg": "#dcfce7", "fg": "#166534"},
    "Moderate": {"bg": "#dbeafe", "fg": "#1d4ed8"},
    "Weak": {"bg": "#fef3c7", "fg": "#92400e"},
    "Unsuitable": {"bg": "#fee2e2", "fg": "#991b1b"},
}


st.set_page_config(page_title=APP_TITLE, layout="wide")

st.markdown(
    """
    <style>
        .main {
            background: linear-gradient(180deg, #f8fafc 0%, #ffffff 40%, #f8fafc 100%);
        }
        .hero {
            padding: 1.25rem 1.5rem;
            border-radius: 1rem;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
            color: white;
            margin-bottom: 1rem;
            box-shadow: 0 12px 40px rgba(15, 23, 42, 0.18);
        }
        .hero h1 {
            margin: 0;
            font-size: 2rem;
        }
        .hero p {
            margin: 0.35rem 0 0;
            opacity: 0.9;
        }
        .metric-card {
            padding: 1rem 1.1rem;
            border-radius: 1rem;
            background: white;
            border: 1px solid rgba(148, 163, 184, 0.25);
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
        }
        .candidate-card {
            padding: 1rem 1.15rem;
            border-radius: 1rem;
            background: white;
            border: 1px solid rgba(148, 163, 184, 0.25);
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.06);
            margin-bottom: 0.9rem;
        }
        .candidate-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.75rem;
        }
        .candidate-name {
            font-size: 1.1rem;
            font-weight: 700;
            color: #0f172a;
        }
        .badge {
            display: inline-block;
            padding: 0.32rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }
        .section-label {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #475569;
            margin-bottom: 0.25rem;
        }
        .muted {
            color: #64748b;
            font-size: 0.92rem;
        }
        .result-pill {
            display: inline-block;
            padding: 0.22rem 0.55rem;
            border-radius: 999px;
            background: #f1f5f9;
            color: #0f172a;
            font-size: 0.78rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero">
        <h1>{APP_TITLE}</h1>
        <p>Run the hybrid matcher, inspect ranked candidates, and export the final shortlist as JSON.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


if "results" not in st.session_state:
    st.session_state["results"] = []
if "candidate_pool_count" not in st.session_state:
    st.session_state["candidate_pool_count"] = 0
if "job_description_payload" not in st.session_state:
    st.session_state["job_description_payload"] = DEFAULT_JOB_DESCRIPTION.copy()
if "candidate_pool_preview" not in st.session_state:
    st.session_state["candidate_pool_preview"] = []


with st.sidebar:
    st.header("Matcher Controls")
    minimum_experience = st.slider("Minimum Years of Experience", min_value=0, max_value=10, value=2, step=1)
    top_k = st.selectbox("Top-K Candidates", options=list(range(1, 11)), index=2)
    openrouter_api_key = st.text_input(
        "OpenRouter API Key",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        type="password",
        help="Used by the underlying matcher when the OpenRouter-backed model call runs.",
    )
    st.caption("The matcher still uses the indexed Chroma resume pool. The key above is applied before each run.")


st.subheader("Job Description")
job_description_text = st.text_area(
    "Paste or edit the job description JSON",
    value=json.dumps(st.session_state["job_description_payload"], indent=2),
    height=260,
    help="Use valid JSON with jd_id, title, required_experience_years, must_have_skills, and description.",
)

st.subheader("Candidate Pool Input")
candidate_pool_upload = st.file_uploader("Upload candidate pool JSON", type=["json"])
candidate_pool_text = st.text_area(
    "Or paste candidate pool JSON",
    height=180,
    placeholder='[{"candidate_id": "cand-1", "name": "Asha", "skills": ["Python"]}]',
)


@st.cache_data(show_spinner=False)
def parse_json_payload(raw_text: str) -> Any:
    """Parse a JSON string for the editor inputs."""

    if not raw_text.strip():
        return None
    return json.loads(raw_text)


def load_uploaded_json(uploaded_file: Any) -> Any:
    """Read and parse an uploaded JSON file."""

    if uploaded_file is None:
        return None
    return json.loads(uploaded_file.getvalue().decode("utf-8"))


def normalize_candidate_pool(payload: Any) -> list[dict[str, Any]]:
    """Normalize candidate pool inputs to a list of dictionaries."""

    if payload is None:
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        if isinstance(payload.get("candidates"), list):
            return [item for item in payload["candidates"] if isinstance(item, dict)]
        return [payload]
    return []


def render_download_payload(results: list[dict[str, Any]]) -> str:
    """Serialize result payload for file download."""

    return json.dumps(results, indent=2)


@st.cache_data(show_spinner=False)
def build_badge_html(match_level: str) -> str:
    """Create a colored badge for a match level."""

    style = MATCH_LEVEL_STYLES.get(match_level, MATCH_LEVEL_STYLES["Unsuitable"])
    return (
        f'<span class="badge" style="background:{style["bg"]}; color:{style["fg"]};">'
        f"{match_level}</span>"
    )


@st.cache_data(show_spinner=False)
def build_skill_pills(items: tuple[str, ...]) -> str:
    """Render a compact set of pill labels for a skill list."""

    return "".join(f'<span class="result-pill">{item}</span>' for item in items)


if st.button("Run Matching Engine", type="primary", use_container_width=True):
    try:
        if openrouter_api_key.strip():
            os.environ["OPENROUTER_API_KEY"] = openrouter_api_key.strip()
            importlib.reload(job_matcher_module)
            matcher_fn = job_matcher_module.run_job_matcher
        else:
            matcher_fn = run_job_matcher

        job_description_payload = parse_json_payload(job_description_text)
        if not isinstance(job_description_payload, dict):
            st.error("Job Description must be valid JSON.")
            st.stop()

        job_description_payload["required_experience_years"] = minimum_experience
        job_description_payload.setdefault("jd_id", "JD-CUSTOM")
        job_description_payload.setdefault("title", "Senior AI Engineer")
        job_description_payload.setdefault("must_have_skills", [])
        job_description_payload.setdefault("description", "")

        uploaded_candidate_pool = load_uploaded_json(candidate_pool_upload)
        pasted_candidate_pool = parse_json_payload(candidate_pool_text)
        candidate_pool_records = normalize_candidate_pool(uploaded_candidate_pool) or normalize_candidate_pool(pasted_candidate_pool)

        st.session_state["job_description_payload"] = job_description_payload
        st.session_state["candidate_pool_count"] = len(candidate_pool_records)
        st.session_state["candidate_pool_preview"] = candidate_pool_records[:5]

        with st.spinner("Running the matching engine..."):
            results = matcher_fn(job_description=job_description_payload, top_k=top_k, export=True)

        st.session_state["results"] = results
        st.success(f"Completed matching for {len(results)} candidate(s).")
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON input: {exc}")
    except Exception as exc:
        st.error(f"Matching engine failed: {exc}")


results = st.session_state.get("results", [])
if results:
    candidate_pool_count = st.session_state.get("candidate_pool_count", 0)
    total_candidates_processed = candidate_pool_count if candidate_pool_count else len(results)
    candidates_filtered_out = max(total_candidates_processed - len(results), 0)
    highest_match_score = max(int(result.get("match_score") or 0) for result in results)

    metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
    with metric_col_1:
        st.markdown(
            f'<div class="metric-card"><div class="section-label">Total Candidates Processed</div>'
            f'<h2>{total_candidates_processed}</h2></div>',
            unsafe_allow_html=True,
        )
    with metric_col_2:
        st.markdown(
            f'<div class="metric-card"><div class="section-label">Candidates Filtered Out</div>'
            f'<h2>{candidates_filtered_out}</h2></div>',
            unsafe_allow_html=True,
        )
    with metric_col_3:
        st.markdown(
            f'<div class="metric-card"><div class="section-label">Highest Match Score</div>'
            f'<h2>{highest_match_score}</h2></div>',
            unsafe_allow_html=True,
        )

    st.download_button(
        label="Download match_results.json",
        data=render_download_payload(results),
        file_name="match_results.json",
        mime="application/json",
        use_container_width=True,
    )

    st.subheader("Ranked Candidates")
    for result in results:
        level = str(result.get("match_level") or "Unsuitable")
        badge_html = build_badge_html(level)
        matched_skills = tuple(str(item) for item in result.get("matched_skills", []))
        missing_skills = tuple(str(item) for item in result.get("missing_skills", []))
        strengths = tuple(str(item) for item in result.get("strengths", []))
        gaps = tuple(str(item) for item in result.get("gaps", []))
        reasoning = str(result.get("executive_reasoning") or "")

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="candidate-card">
                    <div class="candidate-header">
                        <div>
                            <div class="candidate-name">{result.get('candidate_name', 'Unknown Candidate')}</div>
                            <div class="muted">{result.get('file_path', 'Unknown file')}</div>
                        </div>
                        <div>{badge_html}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            score_col, exp_col, edu_col = st.columns(3)
            with score_col:
                st.metric("Match Score", result.get("match_score", 0))
            with exp_col:
                st.metric("Experience", f"{result.get('experience_years', 0):.1f} years")
            with edu_col:
                st.metric("Education", str(result.get("highest_education", "Unknown")))

            st.markdown("<div class='section-label'>Matched Skills</div>", unsafe_allow_html=True)
            st.markdown(build_skill_pills(matched_skills), unsafe_allow_html=True)
            st.markdown("<div class='section-label'>Missing Skills</div>", unsafe_allow_html=True)
            st.markdown(build_skill_pills(missing_skills), unsafe_allow_html=True)

            detail_col_1, detail_col_2 = st.columns(2)
            with detail_col_1:
                st.markdown("**Strengths**")
                for item in strengths or ["None"]:
                    st.write(f"- {item}")
            with detail_col_2:
                st.markdown("**Gaps**")
                for item in gaps or ["None"]:
                    st.write(f"- {item}")

            st.markdown("**Reasoning**")
            st.write(reasoning or "No reasoning provided.")

    if st.session_state.get("candidate_pool_preview"):
        with st.expander("Candidate Pool Preview"):
            st.write(f"Loaded {st.session_state.get('candidate_pool_count', 0)} candidate record(s) from the provided input.")
            st.json(st.session_state.get("candidate_pool_preview", []))
else:
    st.info("Configure the inputs in the sidebar, paste a job description, and run the matching engine to see ranked candidates.")
