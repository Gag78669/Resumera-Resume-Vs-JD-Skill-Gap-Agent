"""Build eval/dataset.json with exact deterministic ground truth.

Ground truth skill lists are taken from the explicit SKILLS sections of the
curated resumes and the Required/Preferred Skills sections of the curated JDs.
Expected overlap values are computed with the same ``src.skills.compute_overlap``
function used by the FastMCP tool.

Usage (from repo root):
    python eval/build_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.skills import compute_overlap  # noqa: E402

# Raw skills exactly as written in each document's skills section(s).
RESUME_SKILLS: dict[str, list[str]] = {
    "resumes/resume_01_data_analyst.txt": [
        "SQL", "Python", "Pandas", "Excel", "Tableau", "Power BI",
        "Statistics", "A/B Testing", "Data Cleaning", "Git",
    ],
    "resumes/resume_02_ml_engineer.txt": [
        "Python", "PyTorch", "TensorFlow", "scikit-learn", "Machine Learning",
        "Deep Learning", "MLOps", "SQL", "Docker", "Kubernetes", "AWS", "Git",
    ],
    "resumes/resume_03_backend_dev.txt": [
        "Python", "FastAPI", "Django", "PostgreSQL", "Redis", "Celery",
        "Docker", "REST APIs", "SQL", "Linux", "Git",
    ],
    "resumes/resume_04_frontend_dev.txt": [
        "JavaScript", "TypeScript", "React", "Next.js", "Redux", "HTML",
        "CSS", "Tailwind CSS", "Jest", "Git", "REST APIs",
    ],
    "resumes/resume_05_devops_engineer.txt": [
        "AWS", "Docker", "Kubernetes", "Terraform", "Jenkins", "Linux",
        "Bash", "Python", "Git", "Prometheus", "Grafana", "CI/CD",
    ],
    "resumes/resume_06_java_developer.txt": [
        "Java", "Spring Boot", "Hibernate", "MySQL", "REST APIs", "Maven",
        "JUnit", "Docker", "Microservices", "SQL", "Git",
    ],
}

JD_SKILLS: dict[str, list[str]] = {
    "jds/jd_01_data_analyst.txt": [
        "SQL", "Python", "Pandas", "Excel", "Tableau", "Power BI",
        "Statistics", "A/B Testing", "Data Cleaning",
    ],
    "jds/jd_02_ml_engineer.txt": [
        "Python", "PyTorch", "TensorFlow", "scikit-learn", "Machine Learning",
        "Deep Learning", "MLOps", "SQL", "Docker", "Kubernetes", "AWS", "Git",
    ],
    "jds/jd_03_backend_dev.txt": [
        "Python", "FastAPI", "Django", "Postgres", "Docker", "REST APIs",
        "SQL", "Linux", "Redis", "Celery", "Kubernetes", "Git",
    ],
    "jds/jd_04_frontend_engineer.txt": [
        "JS", "TS", "React", "HTML", "CSS", "Git", "REST APIs",
        "Next.js", "Tailwind CSS", "Jest", "Node.js",
    ],
    "jds/jd_05_devops_engineer.txt": [
        "Docker", "K8s", "AWS", "Terraform", "Linux", "CI/CD", "Git",
        "Python", "Jenkins", "Prometheus", "Grafana", "Bash",
    ],
    "jds/jd_06_java_developer.txt": [
        "Java", "Spring Boot", "Hibernate", "MySQL", "REST APIs", "Maven",
        "Git", "Microservices", "Docker", "JUnit", "SQL", "Kafka",
    ],
}

PAIRS: list[dict[str, object]] = [
    {
        "id": "case_01", "pair_id": "data_analyst_strong_match",
        "resume_file": "resumes/resume_01_data_analyst.txt",
        "jd_file": "jds/jd_01_data_analyst.txt",
        "target_role": "Data Analyst", "tags": ["strong_match", "data_analyst"],
    },
    {
        "id": "case_02", "pair_id": "ml_engineer_strong_match",
        "resume_file": "resumes/resume_02_ml_engineer.txt",
        "jd_file": "jds/jd_02_ml_engineer.txt",
        "target_role": "Machine Learning Engineer", "tags": ["strong_match", "ml_engineer"],
    },
    {
        "id": "case_03", "pair_id": "backend_postgres_alias_match",
        "resume_file": "resumes/resume_03_backend_dev.txt",
        "jd_file": "jds/jd_03_backend_dev.txt",
        "target_role": "Backend Developer", "tags": ["strong_match", "alias_postgres"],
    },
    {
        "id": "case_04", "pair_id": "frontend_js_ts_alias_match",
        "resume_file": "resumes/resume_04_frontend_dev.txt",
        "jd_file": "jds/jd_04_frontend_engineer.txt",
        "target_role": "Frontend Engineer", "tags": ["partial_match", "alias_js_ts"],
    },
    {
        "id": "case_05", "pair_id": "devops_k8s_alias_match",
        "resume_file": "resumes/resume_05_devops_engineer.txt",
        "jd_file": "jds/jd_05_devops_engineer.txt",
        "target_role": "DevOps Engineer", "tags": ["strong_match", "alias_k8s"],
    },
    {
        "id": "case_06", "pair_id": "java_developer_partial_match",
        "resume_file": "resumes/resume_06_java_developer.txt",
        "jd_file": "jds/jd_06_java_developer.txt",
        "target_role": "Java Developer", "tags": ["partial_match", "missing_kafka"],
    },
    {
        "id": "case_07", "pair_id": "data_analyst_resume_vs_ml_jd",
        "resume_file": "resumes/resume_01_data_analyst.txt",
        "jd_file": "jds/jd_02_ml_engineer.txt",
        "target_role": "Machine Learning Engineer", "tags": ["cross_role", "low_match"],
    },
    {
        "id": "case_08", "pair_id": "ml_resume_vs_backend_jd",
        "resume_file": "resumes/resume_02_ml_engineer.txt",
        "jd_file": "jds/jd_03_backend_dev.txt",
        "target_role": "Backend Developer", "tags": ["cross_role", "partial_match"],
    },
    {
        "id": "case_09", "pair_id": "backend_resume_vs_data_analyst_jd",
        "resume_file": "resumes/resume_03_backend_dev.txt",
        "jd_file": "jds/jd_01_data_analyst.txt",
        "target_role": "Data Analyst", "tags": ["cross_role", "low_match"],
    },
    {
        "id": "case_10", "pair_id": "frontend_resume_vs_data_analyst_jd_zero",
        "resume_file": "resumes/resume_04_frontend_dev.txt",
        "jd_file": "jds/jd_01_data_analyst.txt",
        "target_role": "Data Analyst", "tags": ["cross_role", "zero_overlap"],
    },
    {
        "id": "case_11", "pair_id": "devops_resume_vs_java_jd",
        "resume_file": "resumes/resume_05_devops_engineer.txt",
        "jd_file": "jds/jd_06_java_developer.txt",
        "target_role": "Java Developer", "tags": ["cross_role", "low_match"],
    },
    {
        "id": "case_12", "pair_id": "java_resume_vs_ml_jd",
        "resume_file": "resumes/resume_06_java_developer.txt",
        "jd_file": "jds/jd_02_ml_engineer.txt",
        "target_role": "Machine Learning Engineer", "tags": ["cross_role", "low_match"],
    },
]


def build_dataset() -> list[dict[str, object]]:
    dataset: list[dict[str, object]] = []
    for pair in PAIRS:
        resume_file = str(pair["resume_file"])
        jd_file = str(pair["jd_file"])
        expected = compute_overlap(RESUME_SKILLS[resume_file], JD_SKILLS[jd_file])
        dataset.append({**pair, "expected": expected})
    return dataset


def main() -> None:
    dataset = build_dataset()
    output_path = REPO_ROOT / "eval" / "dataset.json"
    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(dataset)} cases to {output_path}")
    for item in dataset:
        exp = item["expected"]
        print(
            f"  {item['id']} {item['pair_id']}: coverage={exp['coverage_percent']}% "
            f"matched={exp['matched_count']}/{exp['jd_skill_count']} "
            f"missing={exp['missing_skills']}"
        )


if __name__ == "__main__":
    main()
