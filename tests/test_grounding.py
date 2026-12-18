"""Unit tests for the deterministic extraction grounding guardrail."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.graph import (  # noqa: E402
    SkillExtraction,
    _extract_explicit_section_skills,
    find_missing_section_skills,
    validate_extracted_skills,
    validate_grounded_skills,
)

JD_TEXT = """Job Title: Machine Learning Engineer

Required Skills
- Python
- PyTorch
- Power BI

Preferred Skills
- Kubernetes
- A/B Testing
"""


def test_grounded_skills_pass() -> None:
    extraction = SkillExtraction(skills=["Python", "PyTorch", "Power BI", "Kubernetes", "A/B Testing"])
    assert validate_grounded_skills(extraction, JD_TEXT, "job description") is None


def test_case_and_whitespace_are_normalized_for_grounding() -> None:
    extraction = SkillExtraction(skills=["python", "  pytorch ", "power   bi"])
    assert validate_grounded_skills(extraction, JD_TEXT, "job description") is None


def test_hallucinated_punctuation_is_caught() -> None:
    extraction = SkillExtraction(skills=["Python", "PyT:orch"])
    error = validate_grounded_skills(extraction, JD_TEXT, "job description")
    assert error is not None
    assert "PyT:orch" in error


def test_truncated_skill_is_caught() -> None:
    extraction = SkillExtraction(skills=["Python", "PyTorch", "scikit-"])
    error = validate_grounded_skills(extraction, JD_TEXT, "job description")
    assert error is not None
    assert "scikit-" in error


def test_duplicate_and_empty_skills_are_caught() -> None:
    dup = SkillExtraction(skills=["Python", "python"])
    assert "Duplicate" in (validate_grounded_skills(dup, JD_TEXT, "job description") or "")
    empty = SkillExtraction(skills=[])
    assert "No skills" in (validate_grounded_skills(empty, JD_TEXT, "job description") or "")


def test_completeness_catches_omitted_section_skills() -> None:
    resume_text = """ALEX DOE
SUMMARY
Data analyst.

SKILLS
SQL, Python, Pandas, Tableau

EXPERIENCE
Built dashboards.
"""
    incomplete = SkillExtraction(skills=["SQL", "Python", "Pandas"])
    missing = find_missing_section_skills(incomplete.skills, resume_text, "resume")
    assert missing == ["Tableau"]
    error = validate_extracted_skills(incomplete, resume_text, "resume", doc_kind="resume")
    assert error is not None
    assert "Tableau" in error

    complete = SkillExtraction(skills=["SQL", "Python", "Pandas", "Tableau"])
    assert validate_extracted_skills(complete, resume_text, "resume", doc_kind="resume") is None


def test_completeness_skips_freeform_text_without_skills_heading() -> None:
    freeform = "Experienced Python and SQL engineer building cloud services."
    extraction = SkillExtraction(skills=["Python", "SQL"])
    assert find_missing_section_skills(extraction.skills, freeform, "resume") == []
    assert validate_extracted_skills(extraction, freeform, "resume", doc_kind="resume") is None


def test_wrapped_hyphen_and_multiword_category_skills_pass() -> None:
    resume_text = """CANDIDATE
TECHNICAL SKILLS
Programming: Python, SQL
Generative AI & LLMs: RAG, Groq API, OpenAI-
compatible APIs
Retrieval & Data: ChromaDB, data validation, CSV
processing
Application Engineering: User Acceptance Testing (UAT), Git
EXPERIENCE
Built RAG apps.
"""
    extracted = SkillExtraction(
        skills=[
            "Python",
            "SQL",
            "RAG",
            "Groq API",
            "OpenAI-compatible APIs",
            "ChromaDB",
            "data validation",
            "CSV processing",
            "User Acceptance Testing (UAT)",
            "Git",
        ]
    )
    assert validate_extracted_skills(extracted, resume_text, "resume", doc_kind="resume") is None

    incomplete = SkillExtraction(
        skills=[
            "Python",
            "SQL",
            "RAG",
            "Groq API",
            "OpenAI-compatible APIs",
            "ChromaDB",
            "data validation",
            "CSV processing",
            "User Acceptance Testing (UAT)",
        ]
    )
    assert find_missing_section_skills(incomplete.skills, resume_text, "resume") == ["Git"]


def test_unicode_hyphen_soft_hyphen_and_multiline_unwrapped_skills() -> None:
    unicode_resume = "SKILLS\nOpenAI\u2011compatible APIs, micro\u00adservices, AWS (EC2, S3)\nEXPERIENCE\nNone"
    extraction = SkillExtraction(skills=["OpenAI-compatible APIs", "microservices", "AWS (EC2, S3)"])
    assert validate_extracted_skills(extraction, unicode_resume, "resume", doc_kind="resume") is None

    two_row_skills = "SKILLS\nPython, SQL\nDocker, Kubernetes\nEXPERIENCE\nNone"
    assert _extract_explicit_section_skills(two_row_skills, "resume") == [
        "Python",
        "SQL",
        "Docker",
        "Kubernetes",
    ]
    assert (
        validate_extracted_skills(
            SkillExtraction(skills=["Python", "SQL", "Docker", "Kubernetes"]),
            two_row_skills,
            "resume",
            doc_kind="resume",
        )
        is None
    )

    wrapped_upper = "SKILLS\nPython, SQL, Machine\nLearning, Docker\nEXPERIENCE\nNone"
    assert (
        validate_extracted_skills(
            SkillExtraction(skills=["Python", "SQL", "Machine Learning", "Docker"]),
            wrapped_upper,
            "resume",
            doc_kind="resume",
        )
        is None
    )
    assert find_missing_section_skills(["Python", "SQL", "Docker"], wrapped_upper, "resume") == [
        "Machine",
        "Learning",
    ]


def test_prose_jd_atomicity_guardrail() -> None:
    prose_jd = """About the job
As an AI & ML Researcher at Vynexa, you will build fast models.

Requirements
Deep intuitive understanding of how LLMs and Diffusion models actually work.
Fluency in PyTorch is non-negotiable.
Experience optimizing models (Quantization, Pruning, Distillation, ONNX, TensorRT).
"""
    bad_abbrev = SkillExtraction(skills=["Deep intuitive understanding of how LLMs and Diff. models actually work"])
    err = validate_extracted_skills(bad_abbrev, prose_jd, "job description", doc_kind="jd")
    assert err is not None and "do not appear as written" in err

    sentence_blob = SkillExtraction(
        skills=["Deep intuitive understanding of how LLMs and Diffusion models actually work."]
    )
    err_sent = validate_extracted_skills(sentence_blob, prose_jd, "job description", doc_kind="jd")
    assert err_sent is not None and "full sentences" in err_sent

    atomic = SkillExtraction(
        skills=["LLMs", "Diffusion models", "PyTorch", "Quantization", "Pruning", "Distillation", "ONNX", "TensorRT"]
    )
    assert validate_extracted_skills(atomic, prose_jd, "job description", doc_kind="jd") is None


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} tests passed.")
