"""Unit tests for the deterministic extraction grounding guardrail."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.graph import SkillExtraction, validate_grounded_skills  # noqa: E402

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


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} tests passed.")
