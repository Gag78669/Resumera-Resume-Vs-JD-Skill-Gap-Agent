"""Unit tests for deterministic question planning and summary helpers."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import prompts as prompts_module  # noqa: E402
from src.agent.graph import OverlapResult, _build_summary, _question_targets  # noqa: E402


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


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} tests passed.")
