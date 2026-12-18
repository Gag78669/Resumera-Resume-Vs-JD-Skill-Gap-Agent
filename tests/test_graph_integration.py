"""Integration tests for the 3-node LangGraph workflow with mocked MCP tools and LLM.

Verifies end-to-end state propagation, deterministic overlap tool invocation,
and repair retries without requiring a live Ollama server or npx process.

Run with:  python tests/test_graph_integration.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contextlib import asynccontextmanager
from unittest.mock import patch

from src import config as config_module  # noqa: E402
from src.agent import graph as graph_module  # noqa: E402
from src.agent import mcp_client as mcp_client_module  # noqa: E402
from src.agent.graph import InterviewPrepSheet, InterviewQuestion, SkillExtraction, build_graph  # noqa: E402
from src.skills import compute_overlap  # noqa: E402


class _FakeTool:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(self, payload: dict[str, Any], config: Any = None) -> Any:
        self.calls.append(payload)
        return self._handler(payload)


class _FakeStructuredRunnable:
    def __init__(self, parent: "_FakeLLM", schema: type[Any]) -> None:
        self._parent = parent
        self._schema = schema

    async def ainvoke(self, prompt: str, config: Any = None) -> Any:
        self._parent.prompts.append((self._schema.__name__, prompt))
        queue = self._parent.responses[self._schema]
        if not queue:
            raise AssertionError(f"No mock responses left for {self._schema.__name__}")
        return queue.pop(0)


class _FakeLLM:
    def __init__(self, responses: dict[type[Any], list[Any]]) -> None:
        self.responses = {k: list(v) for k, v in responses.items()}
        self.prompts: list[tuple[str, str]] = []

    def with_structured_output(self, schema: type[Any]) -> _FakeStructuredRunnable:
        return _FakeStructuredRunnable(self, schema)


def _make_tools(data_dir: Path, out_dir: Path) -> dict[str, _FakeTool]:
    def list_dir(payload: dict[str, Any]) -> str:
        return "[DIR] resumes\n[DIR] jds"

    def read_text(payload: dict[str, Any]) -> str:
        return Path(payload["path"]).read_text(encoding="utf-8")

    def overlap_tool(payload: dict[str, Any]) -> str:
        return json.dumps(compute_overlap(payload["resume_skills"], payload["jd_skills"]))

    def save_tool(payload: dict[str, Any]) -> str:
        target = out_dir / f"{payload['pair_id']}_prep_sheet.md"
        target.write_text(payload["markdown_content"], encoding="utf-8")
        return json.dumps({"saved": True, "path": str(target), "absolute_path": str(target), "bytes_written": len(payload["markdown_content"])})

    return {
        "list_directory": _FakeTool(list_dir),
        "read_text_file": _FakeTool(read_text),
        "compute_skill_overlap": _FakeTool(overlap_tool),
        "save_prep_sheet": _FakeTool(save_tool),
    }


def test_graph_end_to_end_and_repair_retries() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        out_dir = tmp_path / "outputs"
        (data_dir / "resumes").mkdir(parents=True)
        (data_dir / "jds").mkdir(parents=True)
        out_dir.mkdir(parents=True)

        (data_dir / "resumes" / "r1.txt").write_text(
            "ALICE\nSKILLS\nJS, React, CSS\n",
            encoding="utf-8",
        )
        (data_dir / "jds" / "j1.txt").write_text(
            "Job Title: Frontend Engineer\nRequired Skills\n- JavaScript\n- React\n- Node.js\n",
            encoding="utf-8",
        )

        # Attempt 1 on JD triggers grounding repair ("Node:js" typo); attempt 2 succeeds.
        # Attempt 1 on questions triggers gap-framing repair ("when you used Node.js"); attempt 2 succeeds.
        fake_llm = _FakeLLM(
            {
                SkillExtraction: [
                    SkillExtraction(skills=["JS", "React", "CSS"]),  # resume attempt 1 (valid)
                    SkillExtraction(skills=["JavaScript", "React", "Node:js"]),  # jd attempt 1 (typo)
                    SkillExtraction(skills=["JavaScript", "React", "Node.js"]),  # jd attempt 2 (fixed)
                ],
                InterviewPrepSheet: [
                    InterviewPrepSheet(
                        target_role="Frontend Engineer",
                        summary="Placeholder",
                        matched_skills=["javascript", "react"],
                        missing_skills=["node.js"],
                        coverage_percent=66.67,
                        questions=[
                            InterviewQuestion(
                                skill="node.js",
                                question="Describe a time when you used Node.js in production.",
                                why_it_matters="Core gap.",
                                follow_up="What framework did you use?",
                            ),
                            InterviewQuestion(
                                skill="javascript",
                                question="Describe a JavaScript async bug you debugged.",
                                why_it_matters="Core skill.",
                                follow_up="How did you prevent regressions?",
                            ),
                            InterviewQuestion(
                                skill="react",
                                question="Walk through a React performance fix you implemented.",
                                why_it_matters="UI speed.",
                                follow_up="How did you measure it?",
                            ),
                        ],
                        study_plan=["Learn Node.js HTTP and Express basics"],
                    ),
                    InterviewPrepSheet(
                        target_role="Frontend Engineer",
                        summary="Placeholder",
                        matched_skills=["javascript", "react"],
                        missing_skills=["node.js"],
                        coverage_percent=66.67,
                        questions=[
                            InterviewQuestion(
                                skill="Node.js",
                                question="How would you approach learning Node.js to build an API gateway?",
                                why_it_matters="Core gap.",
                                follow_up="How would you structure async error handling?",
                            ),
                            InterviewQuestion(
                                skill="javascript",
                                question="Describe a JavaScript async bug you debugged.",
                                why_it_matters="Core skill.",
                                follow_up="How did you prevent regressions?",
                            ),
                            InterviewQuestion(
                                skill="react",
                                question="Walk through a React performance fix you implemented.",
                                why_it_matters="UI speed.",
                                follow_up="How did you measure it?",
                            ),
                        ],
                        study_plan=["Learn Node.js HTTP and Express basics"],
                    ),
                ],
            }
        )

        tools = _make_tools(data_dir, out_dir)
        orig_data_dir = graph_module.DATA_DIR
        orig_cfg_data_dir = config_module.DATA_DIR
        try:
            graph_module.DATA_DIR = data_dir.resolve()
            config_module.DATA_DIR = data_dir.resolve()
            compiled = build_graph(tools, llm=fake_llm)
            final_state = asyncio.run(
                compiled.ainvoke(
                    {
                        "session_id": "test-session",
                        "pair_id": "test_retry_flow",
                        "resume_file": "resumes/r1.txt",
                        "jd_file": "jds/j1.txt",
                        "target_role": "",
                        "prompt_versions": {},
                        "node_timings": {},
                    },
                    config={"recursion_limit": graph_module.RECURSION_LIMIT},
                )
            )
        finally:
            graph_module.DATA_DIR = orig_data_dir
            config_module.DATA_DIR = orig_cfg_data_dir

        assert len(tools["list_directory"].calls) == 1
        assert len(tools["read_text_file"].calls) == 2
        assert len(tools["compute_skill_overlap"].calls) == 1
        assert len(tools["save_prep_sheet"].calls) == 1

        # Verify both repair retries fired (3 SkillExtraction calls + 2 InterviewPrepSheet calls).
        assert len(fake_llm.prompts) == 5
        assert "Node:js" in fake_llm.prompts[2][1]
        assert "Reframe those questions" in fake_llm.prompts[4][1]

        overlap = final_state["overlap"]
        assert overlap["coverage_percent"] == 66.67
        assert overlap["matched_skills"] == ["javascript", "react"]
        assert overlap["missing_skills"] == ["node.js"]
        assert overlap["extra_resume_skills"] == ["css"]

        sheet = final_state["prep_sheet"]
        assert sheet["questions"][0]["skill"] == "node.js"
        assert "66.67%" in sheet["summary"]
        assert Path(final_state["prep_sheet_path"]).exists()
        assert set(final_state["node_timings"]) == {"extract_skills", "score_gap", "generate_questions"}


def test_open_pipeline_tools_unwraps_single_leaf_taskgroup_exception() -> None:
    class _FakeClient:
        @asynccontextmanager
        async def session(self, name: str):
            try:
                yield name
            except Exception as exc:
                raise ExceptionGroup("unhandled errors in a TaskGroup", [exc]) from exc

    async def _exercise() -> None:
        async def _fake_load(_session: Any, *, server_name: str) -> list[Any]:
            return []

        with (
            patch.object(mcp_client_module, "make_client", return_value=_FakeClient()),
            patch.object(mcp_client_module, "load_mcp_tools", side_effect=_fake_load),
            patch.object(mcp_client_module, "_filter_allowed", return_value={}),
        ):
            async with mcp_client_module.open_pipeline_tools():
                try:
                    raise ValueError("bad skill")
                except ValueError as err:
                    raise RuntimeError("pipeline extraction failed") from err

    try:
        asyncio.run(_exercise())
    except RuntimeError as exc:
        assert "pipeline extraction failed" in str(exc)
        assert isinstance(exc.__cause__, ValueError)
    else:
        raise AssertionError("Expected RuntimeError instead of ExceptionGroup or silent return")


def test_prose_fallback_retains_grounded_skills_on_second_attempt() -> None:
    prose_jd = "Seeking a Machine Learning Engineer fluent in Python, RAG, NLP, and LLM applications."
    fake_llm = _FakeLLM(
        {
            SkillExtraction: [
                SkillExtraction(skills=["Python", "RAG", "Prompt engineering"]),
                SkillExtraction(skills=["Python", "RAG", "NLP", "LLM applications", "Prompt engineering"]),
            ]
        }
    )
    result = asyncio.run(
        graph_module._structured_llm_call(
            fake_llm,
            SkillExtraction,
            "Extract JD skills",
            {},
            label="JD skill extraction",
            validate=lambda parsed: graph_module.validate_extracted_skills(
                parsed, prose_jd, "job description", doc_kind="jd"
            ),
            prose_fallback_source=prose_jd,
        )
    )
    assert result.skills == ["Python", "RAG", "NLP", "LLM applications"]


if __name__ == "__main__":
    test_graph_end_to_end_and_repair_retries()
    print("PASS test_graph_end_to_end_and_repair_retries")
    test_open_pipeline_tools_unwraps_single_leaf_taskgroup_exception()
    print("PASS test_open_pipeline_tools_unwraps_single_leaf_taskgroup_exception")
    test_prose_fallback_retains_grounded_skills_on_second_attempt()
    print("PASS test_prose_fallback_retains_grounded_skills_on_second_attempt")
    print("All 3 tests passed.")
