"""Unit tests for deterministic skill canonicalization and overlap scoring.

Run with:  python -m pytest tests/ -q   (or: python tests/test_overlap.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.skills import (  # noqa: E402
    canonicalize_skill,
    compute_overlap,
    explain_canonicalization,
    normalize_skills,
)


def test_alias_canonicalization() -> None:
    assert canonicalize_skill("JS") == "javascript"
    assert canonicalize_skill("TS") == "typescript"
    assert canonicalize_skill("Postgres") == "postgresql"
    assert canonicalize_skill("PostgreSQL") == "postgresql"
    assert canonicalize_skill("K8s") == "kubernetes"
    assert canonicalize_skill("REST API") == "rest apis"
    assert canonicalize_skill("REST APIs") == "rest apis"
    assert canonicalize_skill("PowerBI") == "power bi"
    assert canonicalize_skill("Power BI") == "power bi"
    assert canonicalize_skill("scikit learn") == "scikit-learn"
    assert canonicalize_skill("CI / CD") == "ci/cd"
    assert canonicalize_skill("Node.js") == "node.js"
    assert canonicalize_skill("NextJS") == "next.js"
    assert canonicalize_skill("Tailwind") == "tailwind css"
    assert canonicalize_skill("A/B testing") == "a/b testing"
    assert canonicalize_skill("React.js") == "react"
    assert canonicalize_skill("VueJS") == "vue.js"
    assert canonicalize_skill("Golang") == "go"
    assert canonicalize_skill("C#") == "c#"
    assert canonicalize_skill("cpp") == "c++"
    assert canonicalize_skill(".NET") == ".net"
    assert canonicalize_skill("ASP.NET") == ".net"
    assert canonicalize_skill("Google Cloud") == "gcp"
    assert canonicalize_skill("LLMs") == "llm"
    assert canonicalize_skill("Retrieval-Augmented Generation") == "rag"
    assert canonicalize_skill("Stable Diffusion XL (SDXL)") == "diffusion models"
    assert canonicalize_skill("Diffusion") == "diffusion models"
    assert canonicalize_skill("LoRA fine-tuning") == "fine-tuning"
    assert canonicalize_skill("SLMs") == "slm"


def test_explain_canonicalization_flags_aliases() -> None:
    explained = explain_canonicalization(["JS", "React", "Postgres", "Python"])
    assert explained == [
        {"raw": "JS", "canonical": "javascript", "aliased": True},
        {"raw": "React", "canonical": "react", "aliased": False},
        {"raw": "Postgres", "canonical": "postgresql", "aliased": True},
        {"raw": "Python", "canonical": "python", "aliased": False},
    ]


def test_normalize_skills_dedupes_and_sorts() -> None:
    assert normalize_skills(["SQL", "sql", " Python ", "", "JS", "JavaScript"]) == [
        "javascript",
        "python",
        "sql",
    ]


def test_compute_overlap_basic() -> None:
    result = compute_overlap(["Python", "SQL", "Docker"], ["python", "SQL", "K8s", "Git"])
    assert result["matched_skills"] == ["python", "sql"]
    assert result["missing_skills"] == ["git", "kubernetes"]
    assert result["extra_resume_skills"] == ["docker"]
    assert result["jd_skill_count"] == 4
    assert result["matched_count"] == 2
    assert result["missing_count"] == 2
    assert result["coverage_percent"] == 50.0
    assert result["empty_jd_skills"] is False


def test_compute_overlap_alias_case() -> None:
    result = compute_overlap(
        ["JS", "TypeScript", "React", "Postgres"],
        ["javascript", "ts", "react", "postgresql", "node.js"],
    )
    assert result["matched_count"] == 4
    assert result["missing_skills"] == ["node.js"]
    assert result["coverage_percent"] == 80.0


def test_compute_overlap_zero_and_empty_jd() -> None:
    zero = compute_overlap(["React", "CSS"], ["SQL", "Python"])
    assert zero["matched_count"] == 0
    assert zero["coverage_percent"] == 0.0
    assert zero["extra_resume_skills"] == ["css", "react"]

    empty = compute_overlap(["React"], [])
    assert empty["jd_skill_count"] == 0
    assert empty["coverage_percent"] == 0.0
    assert empty["empty_jd_skills"] is True


def test_rounding() -> None:
    result = compute_overlap(["python", "sql"], ["python", "sql", "git"])
    assert result["coverage_percent"] == 66.67


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} tests passed.")
