"""Unit tests for the deterministic evaluation logic in eval/run_eval.py.

Run with:  python tests/test_eval_scoring.py   (or pytest tests/ -q)
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_eval import CORE_METRICS, SCORE_METRICS, evaluate_output  # noqa: E402

CASES = json.loads((REPO_ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))
CASE_BY_ID = {case["id"]: case for case in CASES}


def _perfect_output(case: dict, tmp_dir: Path) -> dict:
    expected = copy.deepcopy(case["expected"])
    pair_id = f"eval_{case['id']}_{case['pair_id']}"
    missing = expected["missing_skills"]
    matched = expected["matched_skills"]
    if missing:
        questions = [
            {
                "skill": skill,
                "question": f"How would you use {skill}?",
                "why_it_matters": "It is required by the JD.",
                "follow_up": "Tell me more.",
            }
            for skill in missing
        ]
        if matched:
            questions.append(
                {
                    "skill": matched[0],
                    "question": f"Describe a project using {matched[0]}.",
                    "why_it_matters": "Validates a matched skill.",
                    "follow_up": "What was hardest?",
                }
            )
    else:
        questions = [
            {
                "skill": skill,
                "question": f"Describe your work with {skill}.",
                "why_it_matters": "Validates a matched skill.",
                "follow_up": "What was hardest?",
            }
            for skill in matched[:4]
        ]

    sheet_path = tmp_dir / f"{pair_id}_prep_sheet.md"
    sheet_path.write_text(
        "\n".join(
            [
                f"# Interview Prep Sheet — {case['target_role']}",
                f"- **Pair ID:** `{pair_id}`",
                f"- **Coverage:** {expected['coverage_percent']}% "
                f"({expected['matched_count']}/{expected['jd_skill_count']} JD skills matched)",
                "## Targeted Interview Questions",
                "### 1. sample",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "case_id": case["id"],
        "pair_id": pair_id,
        "overlap": expected,
        "prep_sheet": {
            "target_role": case["target_role"],
            "summary": "Summary.",
            "matched_skills": matched,
            "missing_skills": missing,
            "coverage_percent": expected["coverage_percent"],
            "questions": questions,
            "study_plan": ["Plan item."],
        },
        "prep_sheet_path": str(sheet_path),
        "saved_info": {"path": str(sheet_path)},
    }


def test_perfect_outputs_pass_all_metrics() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for case in CASES:
            scores = evaluate_output(_perfect_output(case, tmp_dir), case["expected"])
            assert set(scores) == set(SCORE_METRICS)
            for metric in CORE_METRICS:
                assert scores[metric]["value"] == 1.0, (case["id"], metric, scores[metric])


def test_wrong_coverage_is_caught() -> None:
    case = CASE_BY_ID["case_04"]
    with tempfile.TemporaryDirectory() as tmp:
        output = _perfect_output(case, Path(tmp))
        output["overlap"]["coverage_percent"] = 100.0
        scores = evaluate_output(output, case["expected"])
        assert scores["coverage_exact_match"]["value"] == 0.0
        assert scores["full_overlap_exact_match"]["value"] == 0.0
        assert scores["skill_counts_exact_match"]["value"] == 1.0
        assert scores["schema_valid"]["value"] == 1.0


def test_missing_skill_question_is_caught() -> None:
    case = CASE_BY_ID["case_04"]  # missing node.js
    with tempfile.TemporaryDirectory() as tmp:
        output = _perfect_output(case, Path(tmp))
        output["prep_sheet"]["questions"] = [output["prep_sheet"]["questions"][-1]]
        scores = evaluate_output(output, case["expected"])
        assert scores["gap_targeted_questions"]["value"] == 0.0
        assert "node.js" in scores["gap_targeted_questions"]["comment"].lower()


def test_missing_prep_sheet_file_is_caught() -> None:
    case = CASE_BY_ID["case_01"]
    with tempfile.TemporaryDirectory() as tmp:
        output = _perfect_output(case, Path(tmp))
        Path(output["prep_sheet_path"]).unlink()
        scores = evaluate_output(output, case["expected"])
        assert scores["prep_sheet_saved"]["value"] == 0.0
        assert scores["coverage_exact_match"]["value"] == 1.0


def test_error_output_scores_zero() -> None:
    case = CASE_BY_ID["case_01"]
    scores = evaluate_output({"error": "Ollama unreachable"}, case["expected"])
    assert all(scores[metric]["value"] == 0.0 for metric in SCORE_METRICS)
    assert "Ollama unreachable" in scores["schema_valid"]["comment"]


def test_invalid_schema_is_caught() -> None:
    case = CASE_BY_ID["case_01"]
    with tempfile.TemporaryDirectory() as tmp:
        output = _perfect_output(case, Path(tmp))
        output["prep_sheet"]["questions"] = [{"skill": "python", "question": "", "why_it_matters": "x"}]
        scores = evaluate_output(output, case["expected"])
        assert scores["schema_valid"]["value"] == 0.0
        assert scores["gap_targeted_questions"]["value"] == 0.0


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} tests passed.")
