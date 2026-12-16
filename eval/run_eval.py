"""Automated evaluation for the Resume vs. JD Skill Gap & Interview Prep Agent.

Runs the 12 curated cases in eval/dataset.json through the real 3-node pipeline
(Filesystem MCP + local FastMCP + local 4B Ollama model) and scores each output
deterministically against the exact ground truth:

  * Pydantic structured-output validation (schema_valid)
  * exact deterministic overlap match:
      - coverage_exact_match          (numeric)
      - matched_skills_exact_match    (state)
      - missing_skills_exact_match    (state)
      - extra_skills_exact_match      (state)
      - skill_counts_exact_match      (state)
      - extraction_exact_match        (state)
      - full_overlap_exact_match      (JSON state)
  * gap_targeted_questions  (every missing skill is targeted by >=1 question)
  * prep_sheet_saved        (file exists and contains the expected overlap)

When Langfuse credentials are configured, the cases are stored as a Langfuse
Dataset and executed with ``client.run_experiment`` so every run is traced and
every deterministic score is attached to its trace. Without credentials (or
with --no-langfuse) the same cases run locally and results are still written.

Usage (from repo root):
    python eval/run_eval.py --run-name baseline-v1
    python eval/run_eval.py --run-name fixed-v1 --case case_04
    python eval/run_eval.py --limit 2 --no-langfuse --output eval/results_smoke.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.graph import InterviewPrepSheet, OverlapResult, run_pipeline  # noqa: E402
from src.config import EVAL_DIR, OLLAMA_MODEL  # noqa: E402
from src.skills import canonicalize_skill  # noqa: E402

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("run_eval")

DATASET_NAME = os.getenv("LANGFUSE_EVAL_DATASET", "resume-jd-skill-gap-eval")
EXPERIMENT_NAME = "resume-jd-skill-gap-eval"
DATASET_PATH = EVAL_DIR / "dataset.json"
DEFAULT_RESULTS_PATH = EVAL_DIR / "results.json"
RUNS_DIR = EVAL_DIR / "runs"

# Deterministic metrics computed for every case.
SCORE_METRICS = (
    "coverage_exact_match",
    "matched_skills_exact_match",
    "missing_skills_exact_match",
    "extra_skills_exact_match",
    "skill_counts_exact_match",
    "extraction_exact_match",
    "full_overlap_exact_match",
    "schema_valid",
    "gap_targeted_questions",
    "prep_sheet_saved",
)

# The subset that must all pass for a case to be considered fully solved.
CORE_METRICS = (
    "coverage_exact_match",
    "matched_skills_exact_match",
    "missing_skills_exact_match",
    "extra_skills_exact_match",
    "skill_counts_exact_match",
    "schema_valid",
    "gap_targeted_questions",
    "prep_sheet_saved",
)


# ---------------------------------------------------------------------------
# Deterministic scoring
# ---------------------------------------------------------------------------
def _score(value: bool, comment: str) -> dict[str, Any]:
    return {"value": 1.0 if value else 0.0, "comment": comment}


def _find_prep_sheet_path(output: dict[str, Any]) -> Optional[Path]:
    saved_info = output.get("saved_info") or {}
    raw = output.get("prep_sheet_path") or saved_info.get("path")
    if raw:
        rel = Path(str(raw))
        if rel.is_absolute() and rel.exists():
            return rel
        candidate = REPO_ROOT / rel
        if candidate.exists():
            return candidate
    absolute = saved_info.get("absolute_path")
    if absolute and Path(str(absolute)).exists():
        return Path(str(absolute))
    return None


def evaluate_output(output: Any, expected: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Score one pipeline output against ground truth. Pure deterministic code."""
    scores: dict[str, dict[str, Any]] = {}
    if not isinstance(output, dict):
        for metric in SCORE_METRICS:
            scores[metric] = _score(False, "No structured output produced.")
        return scores

    error = output.get("error")
    overlap = output.get("overlap") if isinstance(output.get("overlap"), dict) else None
    prep_sheet_raw = output.get("prep_sheet")

    # 1. Pydantic structured-output validation.
    schema_ok = False
    schema_comment = ""
    if error:
        schema_comment = f"Pipeline error: {error}"
    elif overlap is None or not isinstance(prep_sheet_raw, dict):
        schema_comment = "Missing overlap or prep_sheet object."
    else:
        try:
            OverlapResult.model_validate(overlap)
            InterviewPrepSheet.model_validate(prep_sheet_raw)
            schema_ok = True
            schema_comment = "OverlapResult and InterviewPrepSheet validated by Pydantic."
        except Exception as exc:  # noqa: BLE001
            schema_comment = f"Pydantic validation failed: {exc}"
    scores["schema_valid"] = _score(schema_ok, schema_comment)

    if not isinstance(overlap, dict):
        for metric in SCORE_METRICS:
            if metric not in scores:
                scores[metric] = _score(False, "No overlap output (pipeline error).")
        return scores

    actual_norm_resume = overlap.get("normalized_resume_skills") or []
    actual_norm_jd = overlap.get("normalized_jd_skills") or []
    actual_matched = overlap.get("matched_skills") or []
    actual_missing = overlap.get("missing_skills") or []
    actual_extra = overlap.get("extra_resume_skills") or []
    actual_coverage = overlap.get("coverage_percent")

    exp_norm_resume = expected.get("normalized_resume_skills") or []
    exp_norm_jd = expected.get("normalized_jd_skills") or []
    exp_matched = expected.get("matched_skills") or []
    exp_missing = expected.get("missing_skills") or []
    exp_extra = expected.get("extra_resume_skills") or []
    exp_coverage = expected.get("coverage_percent")

    # 2. Exact deterministic numerics and JSON state.
    scores["coverage_exact_match"] = _score(
        actual_coverage == exp_coverage,
        f"expected={exp_coverage} got={actual_coverage}",
    )
    scores["matched_skills_exact_match"] = _score(
        actual_matched == exp_matched,
        f"expected={exp_matched} got={actual_matched}",
    )
    scores["missing_skills_exact_match"] = _score(
        actual_missing == exp_missing,
        f"expected={exp_missing} got={actual_missing}",
    )
    scores["extra_skills_exact_match"] = _score(
        actual_extra == exp_extra,
        f"expected={exp_extra} got={actual_extra}",
    )
    actual_counts = (
        overlap.get("resume_skill_count"),
        overlap.get("jd_skill_count"),
        overlap.get("matched_count"),
        overlap.get("missing_count"),
    )
    expected_counts = (
        expected.get("resume_skill_count"),
        expected.get("jd_skill_count"),
        expected.get("matched_count"),
        expected.get("missing_count"),
    )
    scores["skill_counts_exact_match"] = _score(
        actual_counts == expected_counts,
        f"expected={expected_counts} got={actual_counts}",
    )
    scores["extraction_exact_match"] = _score(
        actual_norm_resume == exp_norm_resume and actual_norm_jd == exp_norm_jd,
        f"resume_diff={_diff(exp_norm_resume, actual_norm_resume)} "
        f"jd_diff={_diff(exp_norm_jd, actual_norm_jd)}",
    )
    scores["full_overlap_exact_match"] = _score(
        {k: overlap.get(k) for k in expected} == expected,
        "All expected overlap fields are exactly equal."
        if {k: overlap.get(k) for k in expected} == expected
        else "One or more overlap fields differ from ground truth.",
    )

    # 3. Gap-targeted questions (structural, deterministic).
    questions = prep_sheet_raw.get("questions") if isinstance(prep_sheet_raw, dict) else None
    questions_ok = False
    gap_comment = "Missing/invalid prep_sheet.questions."
    if isinstance(questions, list) and questions:
        fields_ok = all(
            isinstance(q, dict)
            and all(
                isinstance(q.get(field), str) and q[field].strip()
                for field in ("skill", "question", "why_it_matters", "follow_up")
            )
            for q in questions
        )
        targeted = {canonicalize_skill(str(q.get("skill", ""))) for q in questions if isinstance(q, dict)}
        missing_targets = [canonicalize_skill(str(skill)) for skill in exp_missing]
        uncovered = [skill for skill in missing_targets if skill not in targeted]
        if not fields_ok:
            gap_comment = "At least one question has an empty required field."
        elif uncovered:
            gap_comment = f"Missing skills without a targeted question: {uncovered}"
        elif not exp_missing and len(questions) < 1:
            gap_comment = "No questions generated."
        else:
            questions_ok = True
            gap_comment = (
                f"{len(questions)} questions; all {len(missing_targets)} missing skill(s) targeted."
                if missing_targets
                else f"{len(questions)} questions for zero-gap case."
            )
    scores["gap_targeted_questions"] = _score(questions_ok, gap_comment)

    # 4. Saved markdown prep sheet state verification.
    saved_ok = False
    saved_comment = "Prep sheet file not found."
    prep_path = _find_prep_sheet_path(output)
    pair_id = str(output.get("pair_id") or "")
    if prep_path is not None:
        try:
            text = prep_path.read_text(encoding="utf-8")
            checks = {
                "non_empty": len(text.strip()) > 0,
                "pair_id": pair_id in text if pair_id else False,
                "coverage": f"Coverage:** {actual_coverage}%" in text,
                "questions_section": "## Targeted Interview Questions" in text,
                "filename": prep_path.name == f"{pair_id}_prep_sheet.md" if pair_id else False,
            }
            saved_ok = all(checks.values())
            failed = [name for name, ok in checks.items() if not ok]
            saved_comment = (
                f"Verified {prep_path.name} ({len(text)} chars)."
                if saved_ok
                else f"Prep sheet check failed: {failed}"
            )
        except Exception as exc:  # noqa: BLE001
            saved_comment = f"Could not read prep sheet: {exc}"
    scores["prep_sheet_saved"] = _score(saved_ok, saved_comment)

    return scores


def _diff(expected: list[str], actual: list[str]) -> dict[str, list[str]]:
    exp_set, act_set = set(expected), set(actual)
    return {
        "missing_from_output": sorted(exp_set - act_set),
        "unexpected_in_output": sorted(act_set - exp_set),
    }


# ---------------------------------------------------------------------------
# Running one case
# ---------------------------------------------------------------------------
def build_case_output(
    case: dict[str, Any],
    result: dict[str, Any],
    session_id: str,
    pair_id: Optional[str] = None,
) -> dict[str, Any]:
    """Keep only JSON-serializable, trace-friendly fields from the pipeline state."""
    return {
        "case_id": case["id"],
        "pair_id": pair_id or case["pair_id"],
        "resume_file": case["resume_file"],
        "jd_file": case["jd_file"],
        "target_role": result.get("target_role") or case.get("target_role"),
        "session_id": session_id,
        "resume_skills": result.get("resume_skills") or [],
        "jd_skills": result.get("jd_skills") or [],
        "overlap": result.get("overlap") or {},
        "prep_sheet": result.get("prep_sheet") or {},
        "prep_sheet_path": result.get("prep_sheet_path") or "",
        "saved_info": result.get("saved_info") or {},
        "prompt_versions": result.get("prompt_versions") or {},
        "trace_id": result.get("trace_id"),
        "trace_url": result.get("trace_url"),
    }


async def execute_case(
    case: dict[str, Any],
    *,
    session_id: str,
    extra_tags: Optional[list[str]] = None,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run the real pipeline for one dataset case; convert errors to output."""
    run_pair_id = f"eval_{case['id']}_{case['pair_id']}"
    try:
        result = await run_pipeline(
            resume_file=case["resume_file"],
            jd_file=case["jd_file"],
            pair_id=run_pair_id,
            target_role=case.get("target_role"),
            session_id=session_id,
            extra_tags=extra_tags,
            extra_metadata=extra_metadata,
        )
        return build_case_output(case, result, session_id, pair_id=run_pair_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Case %s failed", case.get("id"))
        return {
            "case_id": case.get("id"),
            "pair_id": case.get("pair_id"),
            "session_id": session_id,
            "error": f"{type(exc).__name__}: {exc}",
            "overlap": {},
            "prep_sheet": {},
        }


# ---------------------------------------------------------------------------
# Langfuse Dataset / experiment integration
# ---------------------------------------------------------------------------
def langfuse_cli_enabled() -> bool:
    from src.config import langfuse_enabled

    return langfuse_enabled()


def sync_langfuse_dataset(client: Any, cases: list[dict[str, Any]]) -> list[Any]:
    """Create/refresh the Langfuse Dataset items and return them in case order."""
    try:
        client.create_dataset(
            name=DATASET_NAME,
            description=(
                "12 curated resume/JD pairs with exact deterministic skill-overlap "
                "ground truth for the Resume vs. JD Skill Gap & Interview Prep Agent."
            ),
            metadata={
                "suite": "resume-jd-skill-gap",
                "cases": len(cases),
                "source": "eval/dataset.json",
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("create_dataset warning: %s", exc)

    dataset = client.get_dataset(DATASET_NAME)
    existing = {item.id for item in dataset.items}
    # Langfuse dataset item ids are unique per project across datasets, so scope
    # the id to this dataset name and keep the case id in metadata.
    item_id_by_case = {case["id"]: f"{DATASET_NAME}--{case['id']}" for case in cases}
    for case in cases:
        item_id = item_id_by_case[case["id"]]
        if item_id in existing:
            continue
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=item_id,
            input={
                "resume_file": case["resume_file"],
                "jd_file": case["jd_file"],
                "target_role": case.get("target_role"),
                "pair_id": case["pair_id"],
            },
            expected_output=case["expected"],
            metadata={
                "case_id": case["id"],
                "pair_id": case["pair_id"],
                "tags": case.get("tags", []),
                "suite": "resume-jd-skill-gap",
            },
        )
    # Re-fetch to obtain server-side item objects (with stable ids/versions).
    # The items endpoint can be briefly eventually consistent right after creation.
    wanted = [item_id_by_case[case["id"]] for case in cases]
    ordered: list[Any] = []
    missing: list[str] = []
    for attempt in range(6):
        dataset = client.get_dataset(DATASET_NAME)
        by_id = {item.id: item for item in dataset.items}
        ordered = [by_id[item_id] for item_id in wanted if item_id in by_id]
        missing = [item_id for item_id in wanted if item_id not in by_id]
        if not missing:
            break
        if attempt < 5:
            import time

            time.sleep(2.0)
    if missing:
        raise RuntimeError(f"Langfuse dataset items missing after sync: {missing}")
    return ordered


def make_langfuse_evaluator() -> Any:
    """Item-level evaluator used by Langfuse run_experiment (pure deterministic)."""

    def deterministic_evaluator(
        *, input: Any, output: Any, expected_output: Any, metadata: Optional[dict[str, Any]] = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        scores = evaluate_output(output, expected_output or {})
        results: list[dict[str, Any]] = []
        for metric in SCORE_METRICS:
            score = scores[metric]
            results.append(
                {
                    "name": metric,
                    "value": score["value"],
                    "comment": score["comment"],
                    "metadata": {"case_id": (metadata or {}).get("case_id"), "deterministic": True},
                }
            )
        return results

    return deterministic_evaluator


def make_run_evaluator() -> Any:
    """Aggregate run-level evaluator: mean of each deterministic metric."""

    def run_evaluator(*, item_results: list[Any], **kwargs: Any) -> list[dict[str, Any]]:
        values: dict[str, list[float]] = defaultdict(list)
        core_pass = 0
        items = 0
        for item_result in item_results:
            items += 1
            evaluations = item_result.evaluations or []
            per_item: dict[str, float] = {}
            for evaluation in evaluations:
                if isinstance(evaluation, dict):
                    name, value = evaluation.get("name"), evaluation.get("value")
                else:
                    name, value = getattr(evaluation, "name", None), getattr(evaluation, "value", None)
                if name in SCORE_METRICS and isinstance(value, (int, float, bool)):
                    per_item[name] = float(value)
                    values[name].append(float(value))
            if all(per_item.get(metric, 0.0) == 1.0 for metric in CORE_METRICS):
                core_pass += 1

        results: list[dict[str, Any]] = []
        if items == 0:
            return results
        for metric in SCORE_METRICS:
            series = values.get(metric, [])
            passed = int(sum(1 for v in series if v == 1.0))
            mean = round(sum(series) / items, 4) if series else 0.0
            results.append(
                {
                    "name": f"mean_{metric}",
                    "value": mean,
                    "comment": f"{passed}/{items} cases passed ({mean:.4f}).",
                    "metadata": {"metric": metric, "passed": passed, "total": items},
                }
            )
        results.append(
            {
                "name": "core_all_pass_rate",
                "value": round(core_pass / items, 4),
                "comment": f"{core_pass}/{items} cases passed every core metric.",
                "metadata": {"passed": core_pass, "total": items},
            }
        )
        return results

    return run_evaluator


def run_with_langfuse(
    client: Any,
    cases: list[dict[str, Any]],
    *,
    run_name: str,
    max_concurrency: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run the evaluation as a traced Langfuse Dataset experiment."""
    dataset_items = sync_langfuse_dataset(client, cases)
    case_by_id = {case["id"]: case for case in cases}
    outputs: dict[str, dict[str, Any]] = {}
    trace_ids: dict[str, Optional[str]] = {}

    async def task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        if isinstance(item, dict):
            metadata = item.get("metadata") or {}
        else:
            metadata = getattr(item, "metadata", None) or {}
        case_id = metadata.get("case_id") or metadata.get("pair_id")
        case = case_by_id.get(case_id)
        if case is None:
            return {"error": f"Unknown dataset item: {case_id}"}
        session_id = f"eval-{run_name}-{case_id}"
        tags = ["eval", "agent", f"run:{run_name}", f"case:{case_id}", *case.get("tags", [])]
        output = await execute_case(
            case,
            session_id=session_id,
            extra_tags=tags,
            extra_metadata={"eval_run": run_name, "case_id": case_id, "suite": DATASET_NAME},
        )
        outputs[case_id] = output
        trace_ids[case_id] = output.get("trace_id")
        return output

    experiment = client.run_experiment(
        name=EXPERIMENT_NAME,
        run_name=run_name,
        description=(
            "Deterministic exact-match evaluation of the 3-node resume/JD skill-gap "
            "pipeline (coverage, matched/missing/extra skills, counts, Pydantic schema, "
            "gap-targeted questions, saved prep sheet)."
        ),
        data=dataset_items,
        task=task,
        evaluators=[make_langfuse_evaluator()],
        run_evaluators=[make_run_evaluator()],
        max_concurrency=max_concurrency,
        metadata={"model": OLLAMA_MODEL, "run_name": run_name, "suite": "resume-jd-skill-gap"},
    )
    client.flush()

    meta = {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_run_name": run_name,
        "experiment_id": getattr(experiment, "experiment_id", None),
        "experiment_url": getattr(experiment, "experiment_url", None),
        "trace_ids": trace_ids,
    }
    return outputs, meta


def run_locally(cases: list[dict[str, Any]], *, run_name: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    outputs: dict[str, dict[str, Any]] = {}
    for case in cases:
        case_id = case["id"]
        session_id = f"eval-{run_name}-{case_id}"
        tags = ["eval", "agent", f"run:{run_name}", f"case:{case_id}", *case.get("tags", [])]
        output = asyncio.run(
            execute_case(
                case,
                session_id=session_id,
                extra_tags=tags,
                extra_metadata={"eval_run": run_name, "case_id": case_id, "suite": DATASET_NAME},
            )
        )
        outputs[case_id] = output
    return outputs, {"experiment_name": EXPERIMENT_NAME, "experiment_run_name": run_name}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def summarize(
    cases: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    scores_by_case: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    total = len(cases)
    metric_summary: dict[str, dict[str, Any]] = {}
    for metric in SCORE_METRICS:
        passed = sum(
            1 for case in cases if scores_by_case.get(case["id"], {}).get(metric, {}).get("value") == 1.0
        )
        metric_summary[metric] = {
            "passed": passed,
            "total": total,
            "rate": round(passed / total, 4) if total else 0.0,
        }
    core_pass_cases = [
        case["id"]
        for case in cases
        if all(scores_by_case.get(case["id"], {}).get(metric, {}).get("value") == 1.0 for metric in CORE_METRICS)
    ]
    coverage_pass_cases = [
        case["id"]
        for case in cases
        if scores_by_case.get(case["id"], {}).get("coverage_exact_match", {}).get("value") == 1.0
    ]
    return {
        "total_cases": total,
        "coverage_exact_match_rate": metric_summary["coverage_exact_match"]["rate"],
        "core_all_pass_count": len(core_pass_cases),
        "core_all_pass_rate": round(len(core_pass_cases) / total, 4) if total else 0.0,
        "core_pass_cases": core_pass_cases,
        "coverage_pass_cases": coverage_pass_cases,
        "failed_coverage_cases": [c["id"] for c in cases if c["id"] not in coverage_pass_cases],
        "metric_summary": metric_summary,
    }


def build_results(
    cases: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    scores_by_case: dict[str, dict[str, dict[str, Any]]],
    *,
    run_name: str,
    langfuse_used: bool,
    langfuse_meta: dict[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    case_rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = case["id"]
        output = outputs.get(case_id, {})
        overlap = output.get("overlap") if isinstance(output.get("overlap"), dict) else {}
        expected = case["expected"]
        row = {
            "case_id": case_id,
            "pair_id": case["pair_id"],
            "tags": case.get("tags", []),
            "target_role": case.get("target_role"),
            "resume_file": case["resume_file"],
            "jd_file": case["jd_file"],
            "expected_coverage_percent": expected["coverage_percent"],
            "actual_coverage_percent": overlap.get("coverage_percent"),
            "expected_matched_skills": expected["matched_skills"],
            "actual_matched_skills": overlap.get("matched_skills", []),
            "expected_missing_skills": expected["missing_skills"],
            "actual_missing_skills": overlap.get("missing_skills", []),
            "expected_extra_resume_skills": expected["extra_resume_skills"],
            "actual_extra_resume_skills": overlap.get("extra_resume_skills", []),
            "resume_skills": output.get("resume_skills", []),
            "jd_skills": output.get("jd_skills", []),
            "question_count": len((output.get("prep_sheet") or {}).get("questions") or []),
            "question_skills": [
                q.get("skill") for q in ((output.get("prep_sheet") or {}).get("questions") or []) if isinstance(q, dict)
            ],
            "saved_path": output.get("prep_sheet_path", ""),
            "prompt_versions": output.get("prompt_versions", {}),
            "trace_id": output.get("trace_id"),
            "trace_url": output.get("trace_url"),
            "error": output.get("error"),
            "scores": {m: scores_by_case[case_id][m]["value"] for m in SCORE_METRICS},
            "score_comments": {m: scores_by_case[case_id][m]["comment"] for m in SCORE_METRICS},
        }
        case_rows.append(row)

    return {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": OLLAMA_MODEL,
        "dataset_path": "eval/dataset.json",
        "dataset_name": DATASET_NAME,
        "langfuse_enabled": langfuse_used,
        "langfuse": langfuse_meta,
        "elapsed_seconds": round(elapsed_seconds, 1),
        "summary": summarize(cases, outputs, scores_by_case),
        "cases": case_rows,
    }


def print_summary(results: dict[str, Any]) -> None:
    summary = results["summary"]
    print("\n=== Evaluation summary ===", flush=True)
    print(f"run_name: {results['run_name']}  model: {results['model']}", flush=True)
    print(f"cases: {summary['total_cases']}  elapsed: {results['elapsed_seconds']}s", flush=True)
    print(
        f"coverage exact-match: {summary['metric_summary']['coverage_exact_match']['passed']}"
        f"/{summary['total_cases']} ({summary['coverage_exact_match_rate']:.2%})",
        flush=True,
    )
    for metric in SCORE_METRICS:
        m = summary["metric_summary"][metric]
        print(f"  {metric:<30} {m['passed']}/{m['total']}  ({m['rate']:.2%})", flush=True)
    if summary["failed_coverage_cases"]:
        print(f"  coverage failures: {summary['failed_coverage_cases']}", flush=True)
    if not summary["core_pass_cases"]:
        print("  core all-pass cases: none", flush=True)
    else:
        print(
            f"  core all-pass cases ({len(summary['core_pass_cases'])}/{summary['total_cases']}): "
            f"{summary['core_pass_cases']}",
            flush=True,
        )
    langfuse_meta = results.get("langfuse") or {}
    if langfuse_meta.get("experiment_url"):
        print(f"Langfuse experiment: {langfuse_meta['experiment_url']}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deterministic evaluation for the resume/JD agent.")
    parser.add_argument("--run-name", default=None, help="Experiment run name (default: timestamped).")
    parser.add_argument("--dataset-name", default=None, help="Override Langfuse dataset name.")
    parser.add_argument("--case", action="append", default=None, help="Run only specific case id(s); repeatable.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases.")
    parser.add_argument("--output", default=str(DEFAULT_RESULTS_PATH), help="Path for the latest results JSON.")
    parser.add_argument("--no-archive", action="store_true", help="Do not also write eval/runs/<run_name>.json.")
    parser.add_argument("--no-langfuse", action="store_true", help="Force local mode even if keys are configured.")
    parser.add_argument("--max-concurrency", type=int, default=1, help="Langfuse experiment concurrency (keep 1 on 4B).")
    return parser.parse_args()


def main() -> None:
    global DATASET_NAME
    args = parse_args()
    if args.dataset_name:
        DATASET_NAME = args.dataset_name

    run_name = args.run_name or f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    all_cases: list[dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.case:
        wanted = set(args.case)
        cases = [case for case in all_cases if case["id"] in wanted]
    else:
        cases = list(all_cases)
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No evaluation cases selected.")

    print(f"Eval run '{run_name}': {len(cases)} case(s), model={OLLAMA_MODEL}", flush=True)

    started = time.time()
    langfuse_used = False
    langfuse_meta: dict[str, Any] = {}
    outputs: dict[str, dict[str, Any]] = {}

    if not args.no_langfuse and langfuse_cli_enabled():
        try:
            from src.config import get_langfuse_client

            client = get_langfuse_client()
            if client is not None and client.auth_check():
                langfuse_used = True
                print(f"Langfuse enabled: dataset '{DATASET_NAME}', experiment run '{run_name}'", flush=True)
                outputs, langfuse_meta = run_with_langfuse(
                    client, cases, run_name=run_name, max_concurrency=args.max_concurrency
                )
            else:
                print("Langfuse credentials present but auth_check() failed; running locally.", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"Langfuse unavailable ({type(exc).__name__}: {exc}); running locally.", flush=True)
            langfuse_used = False

    if not langfuse_used:
        outputs, langfuse_meta = run_locally(cases, run_name=run_name)

    elapsed = time.time() - started
    scores_by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for case in cases:
        case_id = case["id"]
        output = outputs.get(case_id)
        scores_by_case[case_id] = evaluate_output(output, case["expected"])
        actual = (output or {}).get("overlap", {}).get("coverage_percent") if isinstance(output, dict) else None
        status = "PASS" if scores_by_case[case_id]["coverage_exact_match"]["value"] == 1.0 else "FAIL"
        print(
            f"  {case_id} expected={case['expected']['coverage_percent']}% "
            f"actual={actual}%  {status}"
            + (f"  error={output.get('error')}" if isinstance(output, dict) and output.get("error") else ""),
            flush=True,
        )

    results = build_results(
        cases,
        outputs,
        scores_by_case,
        run_name=run_name,
        langfuse_used=langfuse_used,
        langfuse_meta=langfuse_meta,
        elapsed_seconds=elapsed,
    )

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.no_archive:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        archive_path = RUNS_DIR / f"{run_name}.json"
        archive_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Archived run to {archive_path.relative_to(REPO_ROOT)}", flush=True)

    print(f"Wrote results to {output_path}", flush=True)
    print_summary(results)


if __name__ == "__main__":
    main()
