from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from job_matcher import run_job_matcher


REQUIRED_KEYS = {
    "candidate_id",
    "match_score",
    "match_level",
    "matched_skills",
    "missing_skills",
    "strengths",
    "gaps_or_concerns",
    "reasoning",
}


def validate_json_schema(result: dict[str, Any]) -> bool:
    """Check whether a single result matches the required benchmark schema."""

    if not REQUIRED_KEYS.issubset(result.keys()):
        return False

    match_score = result.get("match_score")
    if not isinstance(match_score, int) or not 0 <= match_score <= 100:
        return False

    if not isinstance(result.get("candidate_id"), str):
        return False
    if not isinstance(result.get("match_level"), str):
        return False

    for key in ("matched_skills", "missing_skills", "strengths", "gaps_or_concerns"):
        value = result.get(key)
        if not isinstance(value, list):
            return False

    if not isinstance(result.get("reasoning"), str):
        return False

    return True


def normalize_match_result(result: dict[str, Any]) -> dict[str, Any]:
    """Map matcher output into the benchmark schema."""

    return {
        "candidate_id": str(result.get("file_path") or result.get("candidate_name") or "unknown"),
        "match_score": int(result.get("match_score") or 0),
        "match_level": str(result.get("match_level") or "Unknown"),
        "matched_skills": list(result.get("matched_skills") or []),
        "missing_skills": list(result.get("missing_skills") or []),
        "strengths": list(result.get("strengths") or []),
        "gaps_or_concerns": list(result.get("gaps") or []),
        "reasoning": str(result.get("executive_reasoning") or ""),
    }


def build_benchmark_report(results: list[dict[str, Any]], elapsed_seconds: float) -> dict[str, Any]:
    """Create the benchmark summary for the matcher run."""

    candidate_count = len(results)
    normalized_results = [normalize_match_result(result) for result in results]
    schema_compliance_count = sum(1 for result in normalized_results if validate_json_schema(result))
    compliance_rate = (schema_compliance_count / candidate_count * 100.0) if candidate_count else 0.0
    scores = [int(result["match_score"]) for result in normalized_results]

    return {
        "total_execution_time_seconds": round(elapsed_seconds, 6),
        "candidate_count": candidate_count,
        "average_latency_per_candidate_seconds": round(elapsed_seconds / candidate_count, 6) if candidate_count else 0.0,
        "json_schema_compliance_rate_percent": round(compliance_rate, 2),
        "score_distribution": {
            "mean": round(mean(scores), 2) if scores else 0.0,
            "max": max(scores) if scores else 0,
            "min": min(scores) if scores else 0,
        },
        "results": normalized_results,
    }


def main() -> dict[str, Any]:
    """Benchmark the matcher and return a JSON-compatible report."""

    start_time = perf_counter()
    matcher_results = run_job_matcher(export=False)
    elapsed_seconds = perf_counter() - start_time
    report = build_benchmark_report(matcher_results, elapsed_seconds)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()