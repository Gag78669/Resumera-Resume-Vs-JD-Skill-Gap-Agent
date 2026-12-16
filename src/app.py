"""Streamlit UI (and optional CLI) for the Resume vs. JD Skill Gap Agent.

Streamlit:
    streamlit run src/app.py

CLI:
    python -m src.app --cli --resume resumes/resume_01_data_analyst.txt \
        --jd jds/jd_01_data_analyst.txt --pair-id demo_data_analyst [--markdown]
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import re
import sys
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.graph import run_pipeline  # noqa: E402
from src.config import (  # noqa: E402
    DATA_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    langfuse_enabled,
)
from src.prompts import active_prompt_variant  # noqa: E402

_PAIR_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_pair_id(value: str) -> str:
    cleaned = _PAIR_ID_RE.sub("_", value.strip())[:64].strip("_")
    return cleaned or "custom_pair"


def _run_in_new_loop(coro_factory: Callable[[], Any]) -> Any:
    """Run an async pipeline in a fresh event loop (safe inside Streamlit threads)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


def _load_samples() -> list[dict[str, Any]]:
    path = DATA_DIR / "sample_queries.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _relative_files(subdir: str) -> list[str]:
    base = DATA_DIR / subdir
    if not base.exists():
        return []
    return sorted(p.relative_to(DATA_DIR).as_posix() for p in base.glob("*.txt"))


def main_cli() -> None:
    parser = argparse.ArgumentParser(description="Resume vs. JD Skill Gap & Interview Prep Agent")
    parser.add_argument("--cli", action="store_true", help="Run in CLI mode")
    parser.add_argument("--resume", required=True, help="Path relative to data/, e.g. resumes/resume_01_data_analyst.txt")
    parser.add_argument("--jd", required=True, help="Path relative to data/, e.g. jds/jd_01_data_analyst.txt")
    parser.add_argument("--pair-id", default="cli_run", help="Safe identifier for the saved prep sheet")
    parser.add_argument("--target-role", default=None, help="Optional target role override")
    parser.add_argument("--session-id", default=None, help="Optional Langfuse session_id")
    parser.add_argument("--markdown", action="store_true", help="Print the full prep-sheet markdown")
    args = parser.parse_args()

    result = asyncio.run(
        run_pipeline(
            resume_file=args.resume,
            jd_file=args.jd,
            pair_id=sanitize_pair_id(args.pair_id),
            target_role=args.target_role,
            session_id=args.session_id,
        )
    )
    summary = {
        "pair_id": result["pair_id"],
        "session_id": result["session_id"],
        "trace_id": result.get("trace_id"),
        "trace_url": result.get("trace_url"),
        "target_role": result.get("target_role"),
        "resume_skills": result.get("resume_skills"),
        "jd_skills": result.get("jd_skills"),
        "overlap": result.get("overlap"),
        "prep_sheet_path": result.get("prep_sheet_path"),
        "prompt_versions": result.get("prompt_versions"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.markdown:
        print("\n" + result.get("prep_sheet_markdown", ""))


def render_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Resume vs. JD Skill Gap Agent",
        page_icon="📄",
        layout="wide",
    )

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"resume-jd-{uuid.uuid4().hex[:8]}"
    if "session_input" not in st.session_state:
        st.session_state["session_input"] = st.session_state["session_id"]
    if "result" not in st.session_state:
        st.session_state["result"] = None

    st.title("Resume vs. JD Skill Gap & Interview Prep Agent")
    st.caption(
        "Agent track · Sequential Plan-and-Execute "
        "(extract_skills → score_gap → generate_questions) · "
        "Local Ollama 4B · 4 MCP tools capped"
    )

    samples = _load_samples()
    sample_map = {s["pair_id"]: s for s in samples if "pair_id" in s}
    resume_options = _relative_files("resumes") or [""]
    jd_options = _relative_files("jds") or [""]

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("Run setup")
        st.markdown(
            "\n".join(
                [
                    "- **Track:** Agent",
                    "- **Pattern:** Sequential Plan-and-Execute (3 nodes)",
                    f"- **Model:** `{OLLAMA_MODEL}` (`num_ctx=8192`)",
                    f"- **Ollama URL:** `{OLLAMA_BASE_URL}`",
                    "- **Active tools (4):** `list_directory`, `read_text_file` "
                    "(Filesystem MCP) + `compute_skill_overlap`, `save_prep_sheet` (FastMCP)",
                    f"- **Langfuse:** {'configured ✓' if langfuse_enabled() else 'not configured — add keys in .env'}",
                    f"- **Active prompt variant:** `{active_prompt_variant()}`",
                ]
            )
        )
        st.divider()
        st.text_input("Langfuse session_id", key="session_input")
        if st.session_state["session_input"].strip():
            st.session_state["session_id"] = st.session_state["session_input"].strip()
        if st.button("New session", use_container_width=True):
            new_session = f"resume-jd-{uuid.uuid4().hex[:8]}"
            st.session_state["session_id"] = new_session
            st.session_state["session_input"] = new_session
            st.rerun()
        st.caption("All runs in one conversation share the same session_id in Langfuse.")

    # ---------------- Input form ----------------
    st.subheader("1. Choose a resume and job description")
    left, right = st.columns([1.15, 0.85])
    scenario_labels = ["Custom selection", *sample_map.keys()]

    with left:
        scenario = st.selectbox("Sample scenario", scenario_labels, key="scenario")
        sample = sample_map.get(scenario)

        default_resume = sample["resume_file"] if sample else resume_options[0]
        default_jd = sample["jd_file"] if sample else jd_options[0]
        resume_index = resume_options.index(default_resume) if default_resume in resume_options else 0
        jd_index = jd_options.index(default_jd) if default_jd in jd_options else 0

        resume_file = st.selectbox(
            "Resume file (inside data/)",
            resume_options,
            index=resume_index,
            key=f"resume_{scenario}",
        )
        jd_file = st.selectbox(
            "Job description file (inside data/)",
            jd_options,
            index=jd_index,
            key=f"jd_{scenario}",
        )

    with right:
        default_role = sample.get("target_role", "") if sample else ""
        target_role = st.text_input(
            "Target role (optional override)",
            value=default_role,
            key=f"role_{scenario}",
        )
        default_pair_id = (
            sample["pair_id"]
            if sample
            else sanitize_pair_id(f"{Path(resume_file).stem}_vs_{Path(jd_file).stem}")
        )
        pair_id_input = st.text_input(
            "Pair ID (output filename)",
            value=default_pair_id,
            key=f"pair_{scenario}",
        )
        st.caption("Files are read through the official Filesystem MCP server scoped to `data/`.")
        run_clicked = st.button(
            "▶ Run pipeline",
            type="primary",
            use_container_width=True,
            disabled=not (resume_file and jd_file),
        )

    if run_clicked:
        pair_id = sanitize_pair_id(pair_id_input)
        if pair_id != pair_id_input:
            st.info(f"Pair ID sanitized to `{pair_id}`.")
        # Capture session state on the Streamlit script thread; the pipeline runs
        # in a worker thread where st.session_state is not available.
        run_session_id = st.session_state["session_id"]
        try:
            with st.spinner("Running extract_skills → score_gap → generate_questions ..."):
                result = _run_in_new_loop(
                    lambda: run_pipeline(
                        resume_file=resume_file,
                        jd_file=jd_file,
                        pair_id=pair_id,
                        target_role=target_role.strip() or None,
                        session_id=run_session_id,
                    )
                )
            st.session_state["result"] = result
        except Exception as exc:  # noqa: BLE001
            st.session_state["result"] = None
            st.error(f"Pipeline failed: {exc}")
            with st.expander("Traceback / troubleshooting"):
                st.code(traceback.format_exc())
                st.markdown(
                    "- Check Ollama is running: `ollama serve` and `ollama list` shows `qwen3:4b`.\n"
                    "- Check Node.js/npx is installed so `npx @modelcontextprotocol/server-filesystem` can start.\n"
                    "- Check the selected files exist inside `data/`."
                )

    # ---------------- Results ----------------
    result = st.session_state.get("result")
    if not result:
        return

    st.divider()
    st.subheader("2. Results")

    overlap = result["overlap"]
    sheet = result["prep_sheet"]
    prompt_versions = result.get("prompt_versions", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Skill coverage", f"{overlap['coverage_percent']:.2f}%")
    m2.metric("Matched skills", f"{overlap['matched_count']}/{overlap['jd_skill_count']}")
    m3.metric("Missing skills", str(overlap["missing_count"]))
    m4.metric("Extra resume skills", str(len(overlap["extra_resume_skills"])))
    st.progress(min(max(float(overlap["coverage_percent"]) / 100.0, 0.0), 1.0))

    st.info(sheet.get("summary") or "No summary produced.")

    info_cols = st.columns(3)
    with info_cols[0]:
        st.markdown("**Matched skills**")
        st.markdown(" ".join(f"`{s}`" for s in overlap["matched_skills"]) or "_None_")
    with info_cols[1]:
        st.markdown("**Missing skills (gaps)**")
        st.markdown(" ".join(f"`{s}`" for s in overlap["missing_skills"]) or "_None_ 🎉")
    with info_cols[2]:
        st.markdown("**Extra resume skills**")
        st.markdown(" ".join(f"`{s}`" for s in overlap["extra_resume_skills"]) or "_None_")

    trace_cols = st.columns(3)
    trace_cols[0].markdown(f"**Session ID**\n\n`{result['session_id']}`")
    trace_cols[1].markdown(
        "**Langfuse trace**\n\n"
        + (
            f"[Open trace]({result['trace_url']})"
            if result.get("trace_url")
            else (f"`{result.get('trace_id')}`" if result.get("trace_id") else "Langfuse not configured")
        )
    )
    trace_cols[2].markdown(
        f"**Saved prep sheet**\n\n`{result.get('prep_sheet_path', '')}`"
    )
    st.caption(
        f"Model: {OLLAMA_MODEL} · Prompt versions: {prompt_versions} · "
        f"Orchestration: extract_skills → score_gap → generate_questions"
    )

    st.subheader(f"3. Interview prep for {result.get('target_role') or sheet.get('target_role', '')}")
    q_tab, sheet_tab = st.tabs(["Targeted interview questions", "Prep sheet markdown"])

    with q_tab:
        questions = sheet.get("questions", [])
        for index, question in enumerate(questions, start=1):
            with st.expander(f"{index}. {question['skill']}", expanded=(index == 1)):
                st.markdown(f"**Question:** {question['question']}")
                st.markdown(f"**Why it matters:** {question['why_it_matters']}")
                st.markdown(f"**Follow-up:** {question['follow_up']}")
        if sheet.get("study_plan"):
            st.markdown("**Study plan**")
            for item in sheet["study_plan"]:
                st.markdown(f"- {item}")

    with sheet_tab:
        st.markdown(result.get("prep_sheet_markdown", ""))
        st.download_button(
            "⬇️ Download prep sheet (.md)",
            data=result.get("prep_sheet_markdown", ""),
            file_name=f"{result.get('pair_id', 'prep')}_prep_sheet.md",
            mime="text/markdown",
        )


if __name__ == "__main__":
    if "--cli" in sys.argv:
        main_cli()
    else:
        render_app()
