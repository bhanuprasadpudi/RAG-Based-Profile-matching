from __future__ import annotations

import json
from pathlib import Path
from random import choice, randint, sample, seed

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, ListFlowable, ListItem

ROOT = Path(__file__).resolve().parent
RESUME_DIR = ROOT / "data" / "resumes"
JD_DIR = ROOT / "data" / "job_descriptions"

seed(42)

FIRST_NAMES = [
    "Aarav", "Meera", "Rohan", "Priya", "Ananya", "Dev", "Nina", "Sanjay", "Kavya", "Arjun",
    "Maya", "Rahul", "Isha", "Vikram", "Neha", "Aditya", "Sanya", "Riya", "Kunal", "Pooja"
]
LAST_NAMES = [
    "Sharma", "Patel", "Singh", "Iyer", "Rao", "Gupta", "Nair", "Joshi", "Verma", "Malhotra",
    "Khan", "Dutta", "Bhatia", "Desai", "Chopra", "Kapoor", "Kulkarni", "Seth", "Mishra", "Agarwal"
]

TECH_STACKS = [
    {
        "title": "Python RAG Engineer",
        "summary": "Builds retrieval-augmented generation systems with vector databases and LLM orchestration.",
        "experience": ["Designed embeddings pipelines for enterprise search", "Built RAG retrieval with Chroma and OpenAI", "Evaluated chunking and reranking strategies"],
        "projects": ["Semantic document search over legal corpora", "Multi-agent Q&A assistant for support tickets"],
        "skills": ["Python", "PyTorch", "LangChain", "ChromaDB", "OpenAI API", "FastAPI"],
    },
    {
        "title": "Java Backend Engineer",
        "summary": "Develops reliable microservices with Spring Boot and cloud-native integrations.",
        "experience": ["Implemented REST APIs for payments platform", "Led migrations to Spring Boot 3", "Improved system observability with OpenTelemetry"],
        "projects": ["Order management service", "Event-driven inventory platform"],
        "skills": ["Java", "Spring Boot", "Kafka", "PostgreSQL", "Docker", "AWS"],
    },
    {
        "title": "Angular Frontend Engineer",
        "summary": "Creates responsive web apps and modern TypeScript interfaces.",
        "experience": ["Built reusable UI component libraries", "Optimized large Angular applications", "Integrated GraphQL endpoints"],
        "projects": ["Admin dashboard for healthcare", "Real-time collaboration UI"],
        "skills": ["TypeScript", "Angular", "RxJS", "SCSS", "NgRx", "Jest"],
    },
    {
        "title": "React Node Developer",
        "summary": "Works across full-stack product teams building React interfaces and Node services.",
        "experience": ["Delivered SaaS analytics dashboards", "Built REST APIs on Express", "Introduced CI/CD pipelines"],
        "projects": ["Marketplace web app", "Customer support portal"],
        "skills": ["React", "Node.js", "Express", "MongoDB", "TypeScript", "Jest"],
    },
    {
        "title": "DevOps Engineer",
        "summary": "Automates infrastructure and improves platform reliability with Kubernetes and cloud tooling.",
        "experience": ["Managed Kubernetes clusters in production", "Built GitOps deployment flows", "Automated monitoring with Prometheus"],
        "projects": ["CI/CD platform modernization", "Self-healing infrastructure rollout"],
        "skills": ["Kubernetes", "Docker", "Terraform", "Helm", "Prometheus", "Linux"],
    },
    {
        "title": "Data Scientist",
        "summary": "Applies machine learning and analytics to build predictive and reporting solutions.",
        "experience": ["Trained forecasting models for demand planning", "Built feature pipelines on Spark", "Created dashboards for executive insights"],
        "projects": ["Fraud detection model", "Customer churn analysis"],
        "skills": ["Python", "Pandas", "Scikit-learn", "SQL", "Spark", "MLflow"],
    },
    {
        "title": "Mobile Developer",
        "summary": "Builds cross-platform mobile applications with strong user experience focus.",
        "experience": ["Delivered Flutter apps for fintech", "Integrated payment SDKs", "Optimized app startup performance"],
        "projects": ["Onboarding app", "Utilities expense tracker"],
        "skills": ["Flutter", "Dart", "Firebase", "Swift", "Kotlin", "REST APIs"],
    },
]

JDS = [
    {
        "jd_id": "JD-001",
        "title": "Senior Python RAG Engineer",
        "required_experience_years": 5,
        "must_have_skills": ["Python", "OpenAI API", "ChromaDB", "RAG", "FastAPI"],
        "description": "Build and deploy retrieval-augmented generation systems, improve retrieval quality, and work closely with product and data teams.",
    },
    {
        "jd_id": "JD-002",
        "title": "Java Backend Developer",
        "required_experience_years": 4,
        "must_have_skills": ["Java", "Spring Boot", "Microservices", "SQL", "Docker"],
        "description": "Develop scalable backend services, expose APIs, and support cloud deployments for enterprise products.",
    },
    {
        "jd_id": "JD-003",
        "title": "Frontend Engineer (Angular/TypeScript)",
        "required_experience_years": 3,
        "must_have_skills": ["Angular", "TypeScript", "RxJS", "SCSS", "Testing"],
        "description": "Create polished Angular interfaces, work with design systems, and ensure test coverage and performance.",
    },
    {
        "jd_id": "JD-004",
        "title": "Full Stack Developer (React/Node)",
        "required_experience_years": 4,
        "must_have_skills": ["React", "Node.js", "Express", "MongoDB", "TypeScript"],
        "description": "Own full-stack features from UI to APIs and help modernize the product platform.",
    },
    {
        "jd_id": "JD-005",
        "title": "DevOps Engineer",
        "required_experience_years": 6,
        "must_have_skills": ["Kubernetes", "Docker", "Terraform", "Helm", "Linux"],
        "description": "Maintain production infrastructure, improve deployment reliability, and automate operational workflows.",
    },
]


def build_resume_pdf(path: Path, profile: dict) -> None:
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph(f"<b>{profile['name']}</b>", styles["Title"]))
    story.append(Paragraph(profile["contact"], styles["Heading4"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Professional Summary</b>", styles["Heading3"]))
    story.append(Paragraph(profile["summary"], styles["BodyText"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Experience</b>", styles["Heading3"]))
    for item in profile["experience"]:
        story.append(Paragraph(f"• {item}", styles["BodyText"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Projects</b>", styles["Heading3"]))
    for item in profile["projects"]:
        story.append(Paragraph(f"• {item}", styles["BodyText"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Skills</b>", styles["Heading3"]))
    story.append(Paragraph(", ".join(profile["skills"]), styles["BodyText"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Education</b>", styles["Heading3"]))
    story.append(Paragraph(profile["education"], styles["BodyText"]))

    doc.build(story)


def generate_resumes(count: int = 30) -> None:
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(1, count + 1):
        stack = choice(TECH_STACKS)
        first_name = choice(FIRST_NAMES)
        last_name = choice(LAST_NAMES)
        years = randint(1, 12)
        skills = sample(stack["skills"], k=min(4, len(stack["skills"])))
        profile = {
            "name": f"{first_name} {last_name}",
            "contact": f"{first_name.lower()}.{last_name.lower()}@email.com | +1-555-0{i:03d}",
            "summary": f"{years}-year experienced {stack['title']} with expertise in {', '.join(skills)} and a strong record of shipping production systems.",
            "experience": [
                f"{years} years across {choice(['startup', 'enterprise', 'product-led', 'consulting'])} environments",
                *stack["experience"][:2],
            ],
            "projects": stack["projects"],
            "skills": skills + ["Communication", "Leadership"],
            "education": choice(["B.Tech in Computer Science", "M.S. in Software Engineering", "B.E. in Information Technology", "B.Sc. in Data Science"]),
        }
        build_resume_pdf(RESUME_DIR / f"resume_{i:02d}.pdf", profile)
    print(f"Generated {count} resumes in {RESUME_DIR}")


def generate_job_descriptions() -> None:
    JD_DIR.mkdir(parents=True, exist_ok=True)
    for jd in JDS:
        path = JD_DIR / f"{jd['jd_id']}.json"
        path.write_text(json.dumps(jd, indent=2), encoding="utf-8")
    print(f"Generated {len(JDS)} job descriptions in {JD_DIR}")


if __name__ == "__main__":
    generate_resumes(30)
    generate_job_descriptions()
    print("Dataset generation complete.")
