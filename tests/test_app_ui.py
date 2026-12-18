"""UI and helper tests for the Streamlit application using st.testing.v1.AppTest.

Run with:  python tests/test_app_ui.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.app_helpers import (  # noqa: E402
    _clean_pdf_text,
    build_alias_rows,
    build_skill_matrix,
    extract_uploaded_text,
    readiness_tier,
    sanitize_pair_id,
    stage_custom_pair,
    suggest_pair_id,
)


def _mock_pipeline_result(
    *,
    resume_file: str,
    jd_file: str,
    pair_id: str,
    target_role: str | None = None,
    session_id: str | None = None,
    **_: object,
) -> dict:
    return {
        "session_id": session_id or "test-session",
        "pair_id": pair_id,
        "target_role": target_role or "Frontend Engineer",
        "resume_skills": ["JS", "React", "Redux"],
        "jd_skills": ["JavaScript", "React", "Node.js"],
        "overlap": {
            "normalized_resume_skills": ["javascript", "react", "redux"],
            "normalized_jd_skills": ["javascript", "node.js", "react"],
            "matched_skills": ["javascript", "react"],
            "missing_skills": ["node.js"],
            "extra_resume_skills": ["redux"],
            "resume_skill_count": 3,
            "jd_skill_count": 3,
            "matched_count": 2,
            "missing_count": 1,
            "coverage_percent": 66.67,
            "empty_jd_skills": False,
        },
        "prep_sheet": {
            "target_role": target_role or "Frontend Engineer",
            "summary": "This resume matches 2 of 3 JD skills (66.67% coverage). Priority gaps to prepare for: node.js.",
            "matched_skills": ["javascript", "react"],
            "missing_skills": ["node.js"],
            "coverage_percent": 66.67,
            "questions": [
                {
                    "skill": "node.js",
                    "question": "How would you learn Node.js to support API endpoints for a React app?",
                    "why_it_matters": "Node.js is required for backend integration.",
                    "follow_up": "How would you validate request payloads?",
                    "what_to_prepare": "Review Express routing, async middleware, and request validation.",
                },
                {
                    "skill": "javascript",
                    "question": "Describe a tricky JavaScript closure or async bug you solved.",
                    "why_it_matters": "Core language fluency.",
                    "follow_up": "How did you add regression tests?",
                    "what_to_prepare": "Prepare one concise story covering event-loop debugging.",
                },
            ],
            "study_plan": ["Build a small REST endpoint in Node.js", "Add request schema validation tests"],
            "resume_suggestions": ["Highlight your REST APIs work alongside React components."],
        },
        "prep_sheet_markdown": "# Interview Prep Sheet — Frontend Engineer\n\n- **Coverage:** 66.67%\n",
        "prep_sheet_path": f"outputs/{pair_id}_prep_sheet.md",
        "saved_info": {"saved": True, "path": f"outputs/{pair_id}_prep_sheet.md"},
        "prompt_versions": {"resume-extract-skills": "local-v2"},
        "node_timings": {"extract_skills": 1.2, "score_gap": 0.02, "generate_questions": 2.3},
        "trace_id": "trace_mock_123",
        "trace_url": "https://cloud.langfuse.com/project/demo/traces/trace_mock_123",
    }


def test_app_helpers() -> None:
    assert sanitize_pair_id("  my pair!@# ") == "my_pair"
    assert suggest_pair_id("Gaganjot_Resume.pdf", "AI Researcher") == "Gaganjot_Resume_vs_AI_Researcher"
    assert readiness_tier(90.0, 0, 5)[0] == "Strong match"
    assert readiness_tier(66.67, 1, 3)[0] == "Good fit — targeted prep"
    assert extract_uploaded_text("resume.txt", b"Python, SQL") == "Python, SQL"
    assert _clean_pdf_text("Groq API, OpenAI-\ncompatible APIs\u00a0micro\u00adservices") == (
        "Groq API, OpenAI-compatible APIs microservices"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rel_r, rel_j = stage_custom_pair(
            resume_text="SKILLS\nPython",
            jd_text="Required Skills\n- Python",
            pair_id="demo custom",
            data_dir=tmp_path,
        )
        assert rel_r == "custom/demo_custom_resume.txt"
        assert rel_j == "custom/demo_custom_jd.txt"
        assert (tmp_path / rel_r).read_text(encoding="utf-8").strip() == "SKILLS\nPython"

    overlap = {
        "missing_skills": ["node.js"],
        "matched_skills": ["javascript"],
        "extra_resume_skills": ["redux"],
    }
    matrix = build_skill_matrix(overlap, ["JS", "Redux"], ["JavaScript", "Node.js"])
    assert matrix[0] == {"Skill": "node.js", "Status": "Missing", "Resume raw": "—", "JD raw": "Node.js"}
    assert matrix[1] == {"Skill": "javascript", "Status": "Matched", "Resume raw": "JS", "JD raw": "JavaScript"}

    aliases = build_alias_rows(["JS", "React"], ["Postgres"])
    assert aliases == [
        {"Source": "Resume", "Extracted": "JS", "Canonical": "javascript"},
        {"Source": "JD", "Extracted": "Postgres", "Canonical": "postgresql"},
    ]


def test_app_ui_renders_modes_and_mocked_run() -> None:
    app_path = REPO_ROOT / "src" / "app.py"
    with patch("src.agent.graph.run_pipeline", side_effect=_mock_pipeline_result):
        at = AppTest.from_file(str(app_path), default_timeout=10).run()
        assert not at.exception
        assert "Resume vs. JD skill gap" in at.title[0].value

        # Switch to Data files mode and back to Sample scenarios.
        at.segmented_control(key="input_mode").set_value("Data files").run()
        assert not at.exception
        assert len(at.selectbox) >= 2

        at.segmented_control(key="input_mode").set_value("Sample scenarios").run()
        assert not at.exception

        # Trigger mocked pipeline run and verify KPI cards, dataframes, checklist, and session history.
        at.button(key="run_pipeline_btn").click().run()
        assert not at.exception
        assert len(at.metric) == 4
        assert at.metric[0].value == "66.67%"
        assert at.metric[1].value == "2/3"
        assert at.metric[2].value == "1"
        assert at.metric[3].value == "1"
        assert len(at.session_state["run_history"]) == 1
        assert len(at.dataframe) >= 2
        assert len(at.checkbox) == 2
        at.checkbox[0].check().run()
        assert not at.exception


def test_app_ui_custom_text_and_jd_link_modes() -> None:
    app_path = REPO_ROOT / "src" / "app.py"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_data = Path(tmp)
        (tmp_data / "resumes").mkdir()
        (tmp_data / "jds").mkdir()
        (tmp_data / "resumes" / "r.txt").write_text("SKILLS\nPython", encoding="utf-8")
        (tmp_data / "jds" / "j.txt").write_text("Required Skills\n- Python", encoding="utf-8")

        fake_fetched = {
            "url": "https://boards.greenhouse.io/acme/jobs/1",
            "final_url": "https://boards.greenhouse.io/acme/jobs/1",
            "title": "Frontend Engineer",
            "company": "Acme",
            "location": "Remote",
            "text": "Job Title: Frontend Engineer\nRequired Skills\n- JavaScript\n- React\n- Node.js",
            "source_type": "json_ld",
            "domain": "boards.greenhouse.io",
        }

        with (
            patch("src.config.DATA_DIR", tmp_data),
            patch("src.app_helpers.DATA_DIR", tmp_data),
            patch("src.app_helpers.fetch_jd_link", return_value=fake_fetched),
            patch("src.agent.graph.run_pipeline", side_effect=_mock_pipeline_result) as mock_run,
        ):
            at = AppTest.from_file(str(app_path), default_timeout=10).run()
            assert at.segmented_control(key="input_mode").value == "Resume upload & JD link"
            at.text_area(key="custom_resume_text").set_value("SKILLS\nJS, React")
            at.text_input(key="jd_url_input").set_value("https://boards.greenhouse.io/acme/jobs/1")
            at.button(key="extract_jd_btn").click().run()
            assert not at.exception
            assert "Frontend Engineer" in at.text_area(key="custom_jd_text").value
            assert at.text_input(key="custom_target_role").value == "Frontend Engineer"

            at.text_input(key="custom_pair_id").set_value("my custom run")
            at.run()

            at.button(key="run_pipeline_btn").click().run()
            assert not at.exception
            assert mock_run.called
            call_kwargs = mock_run.call_args.kwargs
            assert call_kwargs["resume_file"] == "custom/my_custom_run_resume.txt"
            assert call_kwargs["jd_file"] == "custom/my_custom_run_jd.txt"
            assert (tmp_data / call_kwargs["resume_file"]).exists()
            assert (tmp_data / call_kwargs["jd_file"]).exists()


def test_app_ui_displays_unwrapped_pipeline_error() -> None:
    app_path = REPO_ROOT / "src" / "app.py"
    wrapped = ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [RuntimeError("JD skill extraction failed: no skills found")],
    )
    with patch("src.agent.graph.run_pipeline", side_effect=wrapped):
        at = AppTest.from_file(str(app_path), default_timeout=10).run()
        at.segmented_control(key="input_mode").set_value("Sample scenarios").run()
        at.button(key="run_pipeline_btn").click().run()
        assert not at.exception
        assert at.error
        assert "JD skill extraction failed: no skills found" in at.error[0].value
        assert "TaskGroup" not in at.error[0].value


if __name__ == "__main__":
    test_app_helpers()
    print("PASS test_app_helpers")
    test_app_ui_renders_modes_and_mocked_run()
    print("PASS test_app_ui_renders_modes_and_mocked_run")
    test_app_ui_custom_text_and_jd_link_modes()
    print("PASS test_app_ui_custom_text_and_jd_link_modes")
    test_app_ui_displays_unwrapped_pipeline_error()
    print("PASS test_app_ui_displays_unwrapped_pipeline_error")
    print("All 4 tests passed.")
