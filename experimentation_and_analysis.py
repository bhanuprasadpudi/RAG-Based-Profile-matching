from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from job_matcher import (
    BM25Scorer,
    CandidateProfile,
    JobDescription,
    filter_candidate_profiles,
    hybrid_retrieve_candidates,
    load_candidate_pool,
    load_job_description,
    normalize_text,
    score_candidate_with_llm,
    tokenize_text,
)


DEFAULT_BATCH_SIZES = [1, 3, 5]
DEFAULT_CANDIDATE_POOL_SIZES = [10, 15, 20, 25, 30]
DEFAULT_TOP_K = 5
DEFAULT_LLM_TOP_K = 3


@dataclass(slots=True)
class MethodSummary:
    """Aggregated retrieval metrics for a ranking method."""

    method: str
    precision_at_k: float
    recall_at_k: float
    mean_skill_overlap: float
    mean_retrieval_time_seconds: float


@dataclass(slots=True)
class QueryExperimentResult:
    """Per-JD benchmark output for one experiment configuration."""

    jd_id: str
    title: str
    total_candidates: int
    filtered_candidates: int
    pre_filtering_time_seconds: float
    hybrid_search_time_seconds: float
    keyword_search_time_seconds: float
    llm_scoring_time_seconds: float
    total_latency_seconds: float
    hybrid_precision_at_k: float
    hybrid_recall_at_k: float
    keyword_precision_at_k: float
    keyword_recall_at_k: float
    mean_overlap: float
    match_scores: list[int]


def load_job_descriptions(directory: Path) -> list[JobDescription]:
    """Load all job description JSON files from the generated dataset directory."""

    jd_files = sorted(directory.glob("*.json"))
    return [load_job_description(jd_file) for jd_file in jd_files]


def tokenize_skill_set(candidate: CandidateProfile) -> set[str]:
    """Build a normalized skill set from metadata and resume content."""

    skill_tokens = {normalize_text(skill) for skill in candidate.skills}
    return skill_tokens


def overlap_count(job_description: JobDescription, candidate: CandidateProfile) -> int:
    """Count mandatory skills that appear in the candidate profile."""

    candidate_skill_tokens = tokenize_skill_set(candidate)
    candidate_text = normalize_text(candidate.combined_text)
    return sum(
        1
        for skill in job_description.must_have_skills
        if normalize_text(skill) in candidate_skill_tokens or normalize_text(skill) in candidate_text
    )


def is_relevant_candidate(job_description: JobDescription, candidate: CandidateProfile) -> bool:
    """Heuristic relevance label used for retrieval benchmarking."""

    minimum_overlap = max(1, math.ceil(len(job_description.must_have_skills) * 0.4))
    return candidate.experience_years >= job_description.required_experience_years and overlap_count(job_description, candidate) >= minimum_overlap


def get_relevant_candidate_ids(job_description: JobDescription, candidates: list[CandidateProfile]) -> set[str]:
    """Derive the ground-truth relevant set for a JD."""

    return {candidate.file_path for candidate in candidates if is_relevant_candidate(job_description, candidate)}


def keyword_retrieve_candidates(
    candidates: list[CandidateProfile],
    job_description: JobDescription,
    top_k: int,
) -> list[tuple[CandidateProfile, float]]:
    """Rank candidates using only sparse keyword search (BM25)."""

    if not candidates:
        return []

    scorer = BM25Scorer([tokenize_text(candidate.combined_text) for candidate in candidates])
    scores = scorer.score(tokenize_text(job_description.query_text))
    ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
    return ranked[:top_k]


def precision_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> tuple[float, float]:
    """Compute Precision@K and Recall@K for one retrieval result set."""

    if k <= 0:
        return 0.0, 0.0

    retrieved_slice = retrieved_ids[:k]
    if not retrieved_slice:
        return 0.0, 0.0

    hits = len(set(retrieved_slice) & relevant_ids)
    precision = hits / len(retrieved_slice)
    recall = hits / len(relevant_ids) if relevant_ids else 0.0
    return precision, recall


def evaluate_query(
    job_description: JobDescription,
    candidates: list[CandidateProfile],
    top_k: int,
    llm_top_k: int,
) -> QueryExperimentResult:
    """Benchmark one JD across the retrieval and scoring pipeline."""

    total_start = perf_counter()

    pre_filter_start = perf_counter()
    filtered_candidates = filter_candidate_profiles(candidates, job_description)
    pre_filter_time = perf_counter() - pre_filter_start

    relevant_ids = get_relevant_candidate_ids(job_description, candidates)

    hybrid_start = perf_counter()
    hybrid_ranked = hybrid_retrieve_candidates(filtered_candidates, job_description, top_k=top_k)
    hybrid_search_time = perf_counter() - hybrid_start

    keyword_start = perf_counter()
    keyword_ranked = keyword_retrieve_candidates(filtered_candidates, job_description, top_k=top_k)
    keyword_search_time = perf_counter() - keyword_start

    llm_start = perf_counter()
    scored_candidates: list[dict[str, Any]] = []
    for candidate, *_scores in hybrid_ranked[:llm_top_k]:
        llm_scores = score_candidate_with_llm(candidate, job_description)
        scored_candidates.append(
            {
                "candidate_id": candidate.file_path,
                "match_score": int(llm_scores.get("match_score") or 0),
                "match_level": str(llm_scores.get("match_level") or "Unknown"),
                "matched_skills": list(llm_scores.get("matched_skills") or []),
                "missing_skills": list(llm_scores.get("missing_skills") or []),
                "strengths": list(llm_scores.get("strengths") or []),
                "gaps_or_concerns": list(llm_scores.get("gaps") or []),
                "reasoning": str(llm_scores.get("executive_reasoning") or ""),
            }
        )
    llm_scoring_time = perf_counter() - llm_start

    total_latency = perf_counter() - total_start

    hybrid_ids = [candidate.file_path for candidate, *_scores in hybrid_ranked]
    keyword_ids = [candidate.file_path for candidate, _score in keyword_ranked]
    hybrid_precision, hybrid_recall = precision_recall_at_k(hybrid_ids, relevant_ids, top_k)
    keyword_precision, keyword_recall = precision_recall_at_k(keyword_ids, relevant_ids, top_k)

    overlaps = []
    match_scores = []
    for scored_candidate in scored_candidates:
        match_scores.append(int(scored_candidate["match_score"]))
        matched_skill_tokens = {normalize_text(skill) for skill in scored_candidate["matched_skills"]}
        overlaps.append(
            sum(1 for skill in job_description.must_have_skills if normalize_text(skill) in matched_skill_tokens)
            / max(len(job_description.must_have_skills), 1)
        )

    mean_overlap = mean(overlaps) if overlaps else 0.0

    return QueryExperimentResult(
        jd_id=job_description.jd_id,
        title=job_description.title,
        total_candidates=len(candidates),
        filtered_candidates=len(filtered_candidates),
        pre_filtering_time_seconds=pre_filter_time,
        hybrid_search_time_seconds=hybrid_search_time,
        keyword_search_time_seconds=keyword_search_time,
        llm_scoring_time_seconds=llm_scoring_time,
        total_latency_seconds=total_latency,
        hybrid_precision_at_k=hybrid_precision,
        hybrid_recall_at_k=hybrid_recall,
        keyword_precision_at_k=keyword_precision,
        keyword_recall_at_k=keyword_recall,
        mean_overlap=mean_overlap,
        match_scores=match_scores,
    )


def summarize_method(
    results: list[QueryExperimentResult],
    method: str,
    precision_attr: str,
    recall_attr: str,
    retrieval_time_attr: str,
) -> MethodSummary:
    """Aggregate a retrieval method across all job descriptions."""

    if not results:
        return MethodSummary(method, 0.0, 0.0, 0.0, 0.0)

    precision_values = [float(getattr(result, precision_attr)) for result in results]
    recall_values = [float(getattr(result, recall_attr)) for result in results]
    overlap_values = [float(result.mean_overlap) for result in results]
    retrieval_values = [float(getattr(result, retrieval_time_attr)) for result in results]

    return MethodSummary(
        method=method,
        precision_at_k=mean(precision_values),
        recall_at_k=mean(recall_values),
        mean_skill_overlap=mean(overlap_values),
        mean_retrieval_time_seconds=mean(retrieval_values),
    )


def sample_candidates(candidates: list[CandidateProfile], total_candidates: int) -> list[CandidateProfile]:
    """Return a deterministic sample of the requested size."""

    if total_candidates >= len(candidates):
        return list(candidates)

    randomizer = random.Random(42 + total_candidates)
    pool = list(candidates)
    randomizer.shuffle(pool)
    return pool[:total_candidates]


def benchmark_batch_sizes(
    job_descriptions: list[JobDescription],
    candidates: list[CandidateProfile],
    batch_sizes: list[int],
    llm_top_k: int,
) -> list[dict[str, float]]:
    """Benchmark latency per candidate as batch size changes."""

    batch_results: list[dict[str, float]] = []
    for batch_size in batch_sizes:
        per_query_latencies: list[float] = []
        per_query_latency_per_candidate: list[float] = []
        for jd in job_descriptions:
            result = evaluate_query(jd, candidates, top_k=batch_size, llm_top_k=min(llm_top_k, batch_size))
            per_query_latencies.append(result.total_latency_seconds)
            per_query_latency_per_candidate.append(result.total_latency_seconds / max(batch_size, 1))

        batch_results.append(
            {
                "batch_size": float(batch_size),
                "mean_total_latency_seconds": mean(per_query_latencies),
                "mean_latency_per_candidate_seconds": mean(per_query_latency_per_candidate),
            }
        )
    return batch_results


def benchmark_candidate_pool_sizes(
    job_descriptions: list[JobDescription],
    candidates: list[CandidateProfile],
    candidate_pool_sizes: list[int],
    top_k: int,
) -> list[dict[str, float]]:
    """Measure retrieval accuracy as the candidate pool grows."""

    records: list[dict[str, float]] = []
    for pool_size in candidate_pool_sizes:
        subset = sample_candidates(candidates, pool_size)
        hybrid_precisions: list[float] = []
        keyword_precisions: list[float] = []
        for jd in job_descriptions:
            filtered_subset = filter_candidate_profiles(subset, jd)
            relevant_ids = get_relevant_candidate_ids(jd, subset)
            hybrid_ranked = hybrid_retrieve_candidates(filtered_subset, jd, top_k=top_k)
            keyword_ranked = keyword_retrieve_candidates(filtered_subset, jd, top_k=top_k)

            hybrid_ids = [candidate.file_path for candidate, *_scores in hybrid_ranked]
            keyword_ids = [candidate.file_path for candidate, _score in keyword_ranked]
            hybrid_precision, _ = precision_recall_at_k(hybrid_ids, relevant_ids, top_k)
            keyword_precision, _ = precision_recall_at_k(keyword_ids, relevant_ids, top_k)
            hybrid_precisions.append(hybrid_precision)
            keyword_precisions.append(keyword_precision)

        records.append(
            {
                "total_candidates": float(pool_size),
                "hybrid_precision_at_k": mean(hybrid_precisions) if hybrid_precisions else 0.0,
                "keyword_precision_at_k": mean(keyword_precisions) if keyword_precisions else 0.0,
            }
        )
    return records


def plot_latency_by_batch_size(batch_results: list[dict[str, float]], output_path: Path) -> None:
    """Create a bar chart for latency per candidate by batch size."""

    sizes = [int(item["batch_size"]) for item in batch_results]
    latencies = [item["mean_latency_per_candidate_seconds"] for item in batch_results]

    plt.figure(figsize=(8, 5))
    sns.barplot(x=[str(size) for size in sizes], y=latencies, color="#2563eb")
    plt.title("Latency per Candidate vs. Batch Size")
    plt.xlabel("Batch Size")
    plt.ylabel("Mean Latency per Candidate (seconds)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_match_score_distribution(match_scores: list[int], output_path: Path) -> None:
    """Plot match score distribution with a histogram and boxplot."""

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(match_scores, bins=10, kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title("Match Score Distribution")
    axes[0].set_xlabel("Match Score")
    axes[0].set_ylabel("Count")

    sns.boxplot(x=match_scores, ax=axes[1], color="#f59e0b")
    axes[1].set_title("Match Score Boxplot")
    axes[1].set_xlabel("Match Score")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_retrieval_accuracy(candidate_pool_metrics: list[dict[str, float]], output_path: Path) -> None:
    """Plot top-k retrieval accuracy against total candidate pool size."""

    x_values = [int(item["total_candidates"]) for item in candidate_pool_metrics]
    hybrid_values = [item["hybrid_precision_at_k"] for item in candidate_pool_metrics]
    keyword_values = [item["keyword_precision_at_k"] for item in candidate_pool_metrics]

    plt.figure(figsize=(8, 5))
    sns.lineplot(x=x_values, y=hybrid_values, marker="o", label="Hybrid Search", linewidth=2.5)
    sns.lineplot(x=x_values, y=keyword_values, marker="o", label="Pure Keyword Search", linewidth=2.5)
    plt.title("Top-K Retrieval Accuracy vs. Total Candidates")
    plt.xlabel("Total Candidates")
    plt.ylabel("Precision@K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def build_executive_summary_table(hybrid_summary: MethodSummary, keyword_summary: MethodSummary) -> str:
    """Render a markdown table comparing hybrid retrieval against keyword search."""

    return (
        "| Method | Precision@K | Recall@K | Mean Skill Overlap | Mean Retrieval Time (s) |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"| {hybrid_summary.method} | {hybrid_summary.precision_at_k:.3f} | {hybrid_summary.recall_at_k:.3f} | {hybrid_summary.mean_skill_overlap:.3f} | {hybrid_summary.mean_retrieval_time_seconds:.3f} |\n"
        f"| {keyword_summary.method} | {keyword_summary.precision_at_k:.3f} | {keyword_summary.recall_at_k:.3f} | {keyword_summary.mean_skill_overlap:.3f} | {keyword_summary.mean_retrieval_time_seconds:.3f} |"
    )


def run_experimentation_and_analysis(
    top_k: int = DEFAULT_TOP_K,
    llm_top_k: int = DEFAULT_LLM_TOP_K,
    batch_sizes: list[int] | None = None,
    candidate_pool_sizes: list[int] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all experiments, export plots, and return a structured report."""

    batch_sizes = batch_sizes or list(DEFAULT_BATCH_SIZES)
    candidate_pool_sizes = candidate_pool_sizes or list(DEFAULT_CANDIDATE_POOL_SIZES)
    output_dir = output_dir or Path("analysis_outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidate_pool()
    job_descriptions = load_job_descriptions(Path(__file__).resolve().parent / "data" / "job_descriptions")

    if len(job_descriptions) < 5:
        raise ValueError("Expected at least 5 job descriptions in data/job_descriptions.")
    if len(candidates) < 30:
        raise ValueError("Expected at least 30 candidates in the generated resume dataset.")

    query_results: list[QueryExperimentResult] = []
    for jd in job_descriptions[:5]:
        query_results.append(evaluate_query(jd, candidates, top_k=top_k, llm_top_k=llm_top_k))

    hybrid_summary = summarize_method(query_results, "Hybrid Retrieval", "hybrid_precision_at_k", "hybrid_recall_at_k", "hybrid_search_time_seconds")
    keyword_summary = summarize_method(query_results, "Pure Keyword Search", "keyword_precision_at_k", "keyword_recall_at_k", "keyword_search_time_seconds")

    batch_results = benchmark_batch_sizes(job_descriptions[:5], candidates, batch_sizes, llm_top_k)
    candidate_pool_metrics = benchmark_candidate_pool_sizes(job_descriptions[:5], candidates, candidate_pool_sizes, top_k)

    all_match_scores = [score for result in query_results for score in result.match_scores]
    total_latency = sum(result.total_latency_seconds for result in query_results)
    mean_latency_per_query = mean(result.total_latency_seconds for result in query_results)
    mean_latency_per_candidate = mean(
        result.total_latency_seconds / max(min(top_k, result.filtered_candidates or top_k), 1)
        for result in query_results
    )

    latency_plot_path = output_dir / "latency_per_candidate_vs_batch_size.png"
    score_plot_path = output_dir / "match_score_distribution.png"
    accuracy_plot_path = output_dir / "retrieval_accuracy_vs_total_candidates.png"
    report_path = output_dir / "analysis_report.json"

    plot_latency_by_batch_size(batch_results, latency_plot_path)
    plot_match_score_distribution(all_match_scores, score_plot_path)
    plot_retrieval_accuracy(candidate_pool_metrics, accuracy_plot_path)

    summary_table = build_executive_summary_table(hybrid_summary, keyword_summary)
    print("\nExecutive Summary\n")
    print(summary_table)

    report = {
        "candidate_count": len(candidates),
        "job_description_count": len(job_descriptions[:5]),
        "query_results": [asdict(result) for result in query_results],
        "hybrid_summary": asdict(hybrid_summary),
        "keyword_summary": asdict(keyword_summary),
        "batch_results": batch_results,
        "candidate_pool_metrics": candidate_pool_metrics,
        "total_latency_seconds": round(total_latency, 6),
        "mean_latency_per_query_seconds": round(mean_latency_per_query, 6),
        "mean_latency_per_candidate_seconds": round(mean_latency_per_candidate, 6),
        "match_scores": all_match_scores,
        "plots": {
            "latency_per_candidate_vs_batch_size": str(latency_plot_path),
            "match_score_distribution": str(score_plot_path),
            "retrieval_accuracy_vs_total_candidates": str(accuracy_plot_path),
        },
        "executive_summary_markdown": summary_table,
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI for experimentation and analysis."""

    parser = argparse.ArgumentParser(description="Run RAG experimentation and benchmark analysis.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-K candidates for retrieval metrics.")
    parser.add_argument("--llm-top-k", type=int, default=DEFAULT_LLM_TOP_K, help="Number of top hybrid candidates to score with the LLM.")
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=DEFAULT_BATCH_SIZES, help="Batch sizes for latency experiments.")
    parser.add_argument("--candidate-pool-sizes", type=int, nargs="*", default=DEFAULT_CANDIDATE_POOL_SIZES, help="Candidate pool sizes for retrieval scaling experiments.")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"), help="Directory for plots and JSON reports.")
    return parser


def main() -> dict[str, Any]:
    """CLI entry point for experimentation and analysis."""

    args = build_arg_parser().parse_args()
    report = run_experimentation_and_analysis(
        top_k=args.top_k,
        llm_top_k=args.llm_top_k,
        batch_sizes=list(args.batch_sizes),
        candidate_pool_sizes=list(args.candidate_pool_sizes),
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()