"""Unit tests for deterministic question planning and summary helpers."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import prompts as prompts_module  # noqa: E402
from src.agent.graph import (  # noqa: E402
    InterviewPrepSheet,
    InterviewQuestion,
    OverlapResult,
    _build_summary,
    _derive_target_role,
    _fallback_resume_suggestions,
    _format_question_targets,
    _question_targets,
    validate_prep_sheet,
)


def _overlap(matched: list[str], missing: list[str], extra: list[str] | None = None) -> OverlapResult:
    jd_count = len(matched) + len(missing)
    missing_count = len(missing)
    return OverlapResult(
        normalized_resume_skills=sorted(set(matched) | set(extra or [])),
        normalized_jd_skills=sorted(set(matched) | set(missing)),
        matched_skills=matched,
        missing_skills=missing,
        extra_resume_skills=extra or [],
        resume_skill_count=len(set(matched) | set(extra or [])),
        jd_skill_count=jd_count,
        matched_count=len(matched),
        missing_count=missing_count,
        coverage_percent=round(len(matched) / jd_count * 100, 2) if jd_count else 0.0,
    )


def test_question_targets_cover_all_gaps_plus_validation() -> None:
    overlap = _overlap(["css", "git", "html", "react"], ["node.js"])
    assert _question_targets(overlap) == ["node.js", "css", "git"]


def test_question_targets_all_gaps_when_many_missing() -> None:
    overlap = _overlap(["python"], ["aws", "docker", "kubernetes"])
    assert _question_targets(overlap) == ["aws", "docker", "kubernetes", "python"]


def test_question_targets_zero_gap_uses_four_matched() -> None:
    overlap = _overlap(["a", "b", "c", "d", "e"], [])
    assert _question_targets(overlap) == ["a", "b", "c", "d"]


def test_build_summary_mentions_coverage_and_gaps() -> None:
    overlap = _overlap(["css", "git"], ["node.js", "react"])
    summary = _build_summary(overlap)
    assert "50.0%" in summary
    assert "node.js" in summary and "react" in summary
    assert "2 of 4" in summary


def test_build_summary_zero_gap() -> None:
    overlap = _overlap(["css", "git"], [])
    summary = _build_summary(overlap)
    assert "100.0%" in summary
    assert "all 2" in summary


def test_legacy_v1_prompts_cover_all_three_stages() -> None:
    assert set(prompts_module.LEGACY_V1_PROMPTS) == {
        "resume-extract-skills",
        "jd-extract-skills",
        "generate-interview-questions",
    }
    assert "PyT:orch" not in prompts_module.RESUME_EXTRACT_PROMPT + prompts_module.JD_EXTRACT_PROMPT


def test_format_question_targets_labels_missing_and_matched() -> None:
    formatted = _format_question_targets(["node.js", "css", "git"], ["node.js"])
    assert "1. node.js (MISSING" in formatted
    assert "2. css (MATCHED" in formatted
    assert "3. git (MATCHED" in formatted


def test_validate_prep_sheet_catches_missing_target_and_bad_gap_framing() -> None:
    targets = ["node.js", "css"]
    bad_count = InterviewPrepSheet(
        target_role="Frontend Engineer",
        summary="Summary.",
        matched_skills=["css"],
        missing_skills=["node.js"],
        coverage_percent=50.0,
        questions=[
            InterviewQuestion(
                skill="node.js",
                question="How would you learn Node.js?",
                why_it_matters="Backend integration.",
                follow_up="What runtime concepts come first?",
            )
        ],
        study_plan=["Learn Node.js"],
    )
    assert "Expected exactly 2" in (validate_prep_sheet(bad_count, targets, missing_skills=["node.js"]) or "")

    bad_framing = InterviewPrepSheet(
        target_role="Frontend Engineer",
        summary="Summary.",
        matched_skills=["css"],
        missing_skills=["node.js"],
        coverage_percent=50.0,
        questions=[
            InterviewQuestion(
                skill="node.js",
                question="Describe a time when you used Node.js to build an API.",
                why_it_matters="Backend integration.",
                follow_up="What middleware did you write?",
            ),
            InterviewQuestion(
                skill="css",
                question="Describe a layout bug you fixed with CSS.",
                why_it_matters="UI polish.",
                follow_up="How did you test accessibility?",
            ),
        ],
        study_plan=["Learn Node.js"],
    )
    err = validate_prep_sheet(bad_framing, targets, missing_skills=["node.js"])
    assert err is not None and "node.js" in err

    valid = InterviewPrepSheet(
        target_role="Frontend Engineer",
        summary="Summary.",
        matched_skills=["css"],
        missing_skills=["node.js"],
        coverage_percent=50.0,
        questions=[
            InterviewQuestion(
                skill="node.js",
                question="How would you approach learning Node.js for SSR APIs?",
                why_it_matters="Backend integration.",
                follow_up="How would you structure error handling?",
            ),
            InterviewQuestion(
                skill="css",
                question="Describe a layout bug you fixed with CSS.",
                why_it_matters="UI polish.",
                follow_up="How did you test accessibility?",
            ),
        ],
        study_plan=["Learn Node.js"],
    )
    assert validate_prep_sheet(valid, targets, missing_skills=["node.js"]) is None


def test_derive_target_role() -> None:
    assert _derive_target_role("Job Title: Platform Engineer\nOther", "jds/x.txt") == "Platform Engineer"
    assert (
        _derive_target_role("As an AI & ML Researcher at Vynexa, you build models.", "jds/x.txt")
        == "AI & ML Researcher"
    )
    assert _derive_target_role("No explicit title", "jds/jd_04_frontend_engineer.txt") == "Jd 04 Frontend Engineer"


def test_fallback_resume_suggestions_and_question_defaults() -> None:
    overlap = _overlap(["python", "pytorch"], ["onnx", "tensorrt"], ["rag"])
    suggestions = _fallback_resume_suggestions(overlap, "AI Researcher")
    assert len(suggestions) == 3
    assert "onnx" in suggestions[0]
    assert "python" in suggestions[1]
    assert "rag" in suggestions[2]
    q = InterviewQuestion(
        skill="onnx",
        question="How would you learn ONNX export for PyTorch?",
        why_it_matters="Inference optimization.",
        follow_up="How would you verify accuracy?",
    )
    assert q.what_to_prepare == ""


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} tests passed.")
