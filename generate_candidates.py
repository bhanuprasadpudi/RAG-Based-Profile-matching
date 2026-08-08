from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

FIRST_NAMES = [
    "Aarav", "Aanya", "Aditi", "Arjun", "Dev", "Isha", "Kabir", "Kavya", "Mira", "Nikhil",
    "Pooja", "Rahul", "Riya", "Saanvi", "Sanjay", "Shreya", "Tanya", "Varun", "Vihaan", "Zoya",
]
LAST_NAMES = [
    "Sharma", "Patel", "Singh", "Gupta", "Iyer", "Rao", "Verma", "Mehta", "Nair", "Joshi",
    "Bhatia", "Chopra", "Malhotra", "Khan", "Dutta", "Kapoor", "Agarwal", "Desai", "Mishra", "Sethi",
]

ROLE_TEMPLATES = {
    "Junior": [
        "software engineer intern",
        "associate developer",
        "junior analyst",
    ],
    "Mid-Level": [
        "software engineer",
        "full stack developer",
        "backend engineer",
        "data engineer",
    ],
    "Senior": [
        "senior software engineer",
        "tech lead",
        "platform engineer",
        "principal engineer",
    ],
}

SKILL_POOLS = [
    ["Python", "FastAPI", "ChromaDB", "OpenAI API", "RAG", "PostgreSQL", "Docker"],
    ["Java", "Spring Boot", "Kafka", "PostgreSQL", "Docker", "AWS", "Microservices"],
    ["Angular", "TypeScript", "RxJS", "SCSS", "Jest", "NgRx", "GraphQL"],
    ["React", "Node.js", "Express", "MongoDB", "TypeScript", "Redux", "Jest"],
    ["Kubernetes", "Docker", "Terraform", "Helm", "Prometheus", "Linux", "CI/CD"],
    ["Python", "Pandas", "NumPy", "Scikit-learn", "Spark", "MLflow", "SQL"],
    ["Flutter", "Dart", "Firebase", "Swift", "Kotlin", "REST APIs", "Mobile CI/CD"],
]

ACHIEVEMENTS = [
    "reduced response times by 35% through query optimization",
    "improved deployment reliability by automating CI/CD pipelines",
    "built reusable components that accelerated delivery across teams",
    "designed data workflows that increased reporting accuracy",
    "implemented search and retrieval features for internal knowledge bases",
    "introduced observability practices that improved incident response",
    "delivered customer-facing features used by thousands of users",
    "helped migrate legacy systems to modern cloud-native architecture",
]

COMPANIES = [
    "Aster Labs", "BluePeak Systems", "NexaSoft", "Vertex Digital", "Orbit Analytics",
    "CloudForge", "BrightStack", "QuantumEdge", "NovaWorks", "PulseGrid",
]

EDUCATION = [
    "B.Tech in Computer Science",
    "B.E. in Information Technology",
    "M.S. in Software Engineering",
    "B.Sc. in Data Science",
    "MCA in Computer Applications",
]


def _experience_band(years_of_experience: int) -> str:
    if years_of_experience <= 2:
        return "Junior"
    if years_of_experience <= 5:
        return "Mid-Level"
    return "Senior"


def _build_resume_text(full_name: str, years_of_experience: int, primary_skills: list[str], role_band: str) -> str:
    role_history = random.sample(ROLE_TEMPLATES[role_band], k=min(2, len(ROLE_TEMPLATES[role_band])))
    companies = random.sample(COMPANIES, k=3)
    achievements = random.sample(ACHIEVEMENTS, k=3)
    education = random.choice(EDUCATION)

    paragraphs = [
        (
            f"{full_name} is a {years_of_experience}-year {role_band.lower()} technology professional with hands-on experience "
            f"in {', '.join(primary_skills[:4])}. They have worked across product, platform, and data teams, contributing to "
            f"scalable applications, automation initiatives, and customer-facing solutions."
        ),
        (
            f"In previous roles at {companies[0]}, {companies[1]}, and {companies[2]}, {full_name} served as a {role_history[0]} and "
            f"later as a {role_history[1] if len(role_history) > 1 else role_history[0]}. Their work focused on improving system "
            f"stability, shipping features faster, and collaborating closely with product managers, designers, and QA engineers."
        ),
        (
            f"Key achievements include {achievements[0]}, {achievements[1]}, and {achievements[2]}. {full_name} regularly works with "
            f"{', '.join(primary_skills)}, and has built solutions involving APIs, databases, cloud infrastructure, and automated testing."
        ),
        (
            f"Education: {education}. Their strengths include ownership, debugging, communication, and turning ambiguous requirements into "
            f"production-ready implementations. They are comfortable working in fast-paced environments and mentoring peers on best practices."
        ),
    ]
    return " ".join(paragraphs)


def _generate_single_candidate(index: int) -> dict[str, Any]:
    years_of_experience = random.choices(
        population=[random.randint(0, 2), random.randint(3, 5), random.randint(6, 12)],
        weights=[0.25, 0.45, 0.30],
        k=1,
    )[0]
    full_name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    primary_skills = random.sample(random.choice(SKILL_POOLS), k=random.randint(4, 6))
    role_band = _experience_band(years_of_experience)

    return {
        "candidate_id": f"CAND_{index:03d}",
        "full_name": full_name,
        "years_of_experience": years_of_experience,
        "primary_skills": primary_skills,
        "resume_text": _build_resume_text(full_name, years_of_experience, primary_skills, role_band),
        "embedding_similarity": round(random.uniform(0.30, 0.95), 2),
        "experience_band": role_band,
    }


def generate_synthetic_candidates(count: int = 10, output_file: str = "candidates_pool.json") -> list[dict[str, Any]]:
    """Generate a synthetic candidate pool and write it to disk."""

    random.seed()
    candidates = [_generate_single_candidate(index + 1) for index in range(count)]
    Path(output_file).write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    return candidates


if __name__ == "__main__":
    generated_candidates = generate_synthetic_candidates(count=10, output_file="candidates_pool.json")
    print(f"Generated {len(generated_candidates)} synthetic candidates into candidates_pool.json")
