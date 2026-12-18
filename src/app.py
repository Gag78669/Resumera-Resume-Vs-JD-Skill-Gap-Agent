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
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent import graph as agent_graph  # noqa: E402
from src.app_helpers import (  # noqa: E402
    build_alias_rows,
    build_skill_matrix,
    extract_uploaded_text,
    fetch_jd_link,
    list_relative_files,
    load_samples,
    read_data_preview,
    readiness_tier,
    sanitize_pair_id,
    stage_custom_pair,
    suggest_pair_id,
)
from src.config import (  # noqa: E402
    DATA_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    langfuse_enabled,
)
from src.prompts import active_prompt_variant  # noqa: E402
from src.skills import canonicalize_skill  # noqa: E402

INPUT_MODES = ("Resume upload & JD link", "Sample scenarios", "Data files")
JD_INPUT_SOURCES = ("JD link (URL)", "Upload or paste JD")


def _format_exception_message(exc: BaseException) -> str:
    """Flatten BaseExceptionGroup wrappers into a concise, readable error message."""
    if isinstance(exc, BaseExceptionGroup):
        messages: list[str] = []
        stack: list[BaseException] = list(reversed(exc.exceptions))
        while stack:
            item = stack.pop()
            if isinstance(item, BaseExceptionGroup):
                stack.extend(reversed(item.exceptions))
            else:
                text = str(item).strip()
                if text and text not in messages:
                    messages.append(text)
        if messages:
            return "; ".join(messages)
    return str(exc)


def _run_in_new_loop(coro_factory: Callable[[], Any]) -> Any:
    """Run an async pipeline in a fresh event loop (safe inside Streamlit threads)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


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
        agent_graph.run_pipeline(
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
        "node_timings": result.get("node_timings"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.markdown:
        print("\n" + result.get("prep_sheet_markdown", ""))


def _init_session_state() -> None:
    import streamlit as st

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"resume-jd-{uuid.uuid4().hex[:8]}"
    st.session_state.setdefault("session_input", st.session_state["session_id"])
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("run_history", [])
    st.session_state.setdefault("last_elapsed_s", None)
    st.session_state.setdefault("fetched_jd_meta", None)
    st.session_state.setdefault("jd_fetch_error", "")
    st.session_state.setdefault("study_checklist", {})
    st.session_state.setdefault("custom_jd_text", "")
    st.session_state.setdefault("custom_target_role", "")
    st.session_state.setdefault("custom_pair_id", "custom_pair")
    st.session_state.setdefault("auto_pair_id", "custom_pair")
    st.session_state.setdefault("last_uploaded_resume_name", "")


def _render_sidebar() -> None:
    import streamlit as st

    with st.sidebar:
        st.header("Workspace & runtime", icon=":material/tune:")
        st.table(
            {
                "Track": "Agent (Project 9)",
                "Pattern": "Sequential 3-node graph",
                "Model": f"{OLLAMA_MODEL} (ctx=8192)",
                "Ollama URL": OLLAMA_BASE_URL,
                "MCP tools": "4 capped (FS + FastMCP)",
                "Langfuse": "Configured" if langfuse_enabled() else "Local mode (no keys)",
                "Prompt variant": active_prompt_variant(),
            },
            border="horizontal",
            width="stretch",
            alt="Active agent stack, model configuration, and observability settings",
        )
        st.text_input("Langfuse session ID", key="session_input")
        if st.session_state["session_input"].strip():
            st.session_state["session_id"] = st.session_state["session_input"].strip()
        if st.button(
            "Start new session",
            icon=":material/refresh:",
            width="stretch",
            key="new_session_btn",
        ):
            new_session = f"resume-jd-{uuid.uuid4().hex[:8]}"
            st.session_state["session_id"] = new_session
            st.session_state["session_input"] = new_session
            st.rerun()
        st.caption("All runs in this session share one Langfuse session ID.")


def _render_skill_chart(overlap: dict[str, Any]) -> None:
    import pandas as pd
    import streamlit as st

    matched = int(overlap.get("matched_count", 0))
    missing = int(overlap.get("missing_count", 0))
    extra = len(overlap.get("extra_resume_skills") or [])
    if matched == 0 and missing == 0 and extra == 0:
        st.caption("No skills available to chart yet.")
        return

    chart_df = pd.DataFrame(
        {
            "Category": ["Matched", "Missing gaps", "Extra skills"],
            "Count": [matched, missing, extra],
        }
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
            "legend": {"bottom": 0},
            "dataset": {"source": chart_df},
            "series": [
                {
                    "type": "pie",
                    "radius": ["48%", "74%"],
                    "center": ["50%", "44%"],
                    "avoidLabelOverlap": True,
                    "label": {"show": True, "formatter": "{b}: {c}"},
                    "encode": {"itemName": "Category", "value": "Count"},
                }
            ],
        },
        height=270,
        key="skill_breakdown_chart",
        alt=f"Skill breakdown chart showing {matched} matched, {missing} missing gaps, and {extra} extra resume skills",
    )


def render_app() -> None:
    import pandas as pd
    import streamlit as st

    st.set_page_config(
        page_title="Resume vs. JD skill gap agent",
        page_icon=":material/fact_check:",
        layout="wide",
    )

    _init_session_state()
    _render_sidebar()

    st.title("Resume vs. JD skill gap & interview prep coach", icon=":material/fact_check:", anchor=False)
    st.caption(
        "Upload your resume and attach a job link or description — extract skills via local 4B Ollama + MCP, "
        "see exactly what's missing, and get tailored preparation guidance and study steps."
    )

    samples = load_samples(DATA_DIR)
    sample_map = {s["pair_id"]: s for s in samples if "pair_id" in s}
    resume_options = list_relative_files("resumes", DATA_DIR) or [""]
    jd_options = list_relative_files("jds", DATA_DIR) or [""]

    # ---------------- Step 1: Inputs ----------------
    st.subheader("1. Provide your resume and target job description", icon=":material/upload_file:", anchor=False)
    input_mode = (
        st.segmented_control(
            "Input source",
            INPUT_MODES,
            default=INPUT_MODES[0],
            required=True,
            key="input_mode",
        )
        or INPUT_MODES[0]
    )

    resume_file = ""
    jd_file = ""
    custom_resume_text = ""
    custom_jd_text = ""
    resume_source_name = ""
    target_role = ""
    pair_id_input = "custom_pair"

    if input_mode == "Resume upload & JD link":
        in_left, in_right = st.columns(2, vertical_alignment="top")
        with in_left:
            with st.container(border=True, height="stretch"):
                st.markdown("**Your resume**")
                uploaded_resume = st.file_uploader(
                    "Upload resume (.txt, .md, or text .pdf)",
                    type=["txt", "md", "pdf"],
                    key="custom_resume_file",
                )
                resume_paste = st.text_area(
                    "Or paste resume text",
                    height=185,
                    placeholder="Paste your resume (include a SKILLS / TECHNICAL SKILLS section)...",
                    key="custom_resume_text",
                )
                if uploaded_resume is not None:
                    try:
                        custom_resume_text = extract_uploaded_text(uploaded_resume.name, uploaded_resume.getvalue())
                        resume_source_name = uploaded_resume.name
                        st.badge(
                            f"Loaded {uploaded_resume.name} ({len(custom_resume_text):,} chars)",
                            icon=":material/check_circle:",
                            color="green",
                        )
                    except ValueError as exc:
                        st.error(str(exc), icon=":material/error:")
                else:
                    custom_resume_text = resume_paste
                    if custom_resume_text.strip():
                        st.caption(f"Pasted resume text: {len(custom_resume_text.strip()):,} chars ready.")

                if custom_resume_text.strip() and uploaded_resume is not None:
                    resume_preview_exp = st.expander(
                        "Preview extracted resume text",
                        icon=":material/description:",
                        on_change="rerun",
                        key="resume_upload_preview_exp",
                    )
                    if resume_preview_exp.open:
                        with resume_preview_exp:
                            st.text_area(
                                "Extracted resume text",
                                value=custom_resume_text,
                                height=160,
                                disabled=True,
                                label_visibility="collapsed",
                                key="uploaded_resume_preview_box",
                            )

        with in_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Target job description**")
                jd_source_mode = (
                    st.segmented_control(
                        "Job description source",
                        JD_INPUT_SOURCES,
                        default=JD_INPUT_SOURCES[0],
                        required=True,
                        key="jd_source_mode",
                    )
                    or JD_INPUT_SOURCES[0]
                )

                uploaded_jd = None
                if jd_source_mode == "JD link (URL)":
                    with st.container(horizontal=True, vertical_alignment="bottom"):
                        jd_url = st.text_input(
                            "Job posting URL",
                            placeholder="https://boards.greenhouse.io/company/jobs/12345",
                            key="jd_url_input",
                        )
                        extract_clicked = st.button(
                            "Extract JD",
                            icon=":material/link:",
                            type="secondary",
                            key="extract_jd_btn",
                        )
                    if extract_clicked:
                        try:
                            with st.spinner("Fetching job details from link..."):
                                fetched = fetch_jd_link(jd_url)
                            st.session_state["fetched_jd_meta"] = fetched
                            st.session_state["jd_fetch_error"] = ""
                            st.session_state["custom_jd_text"] = fetched["text"]
                            if fetched.get("title"):
                                st.session_state["custom_target_role"] = fetched["title"]
                            new_auto = suggest_pair_id(
                                resume_source_name,
                                fetched.get("title", ""),
                                fallback="custom_pair",
                            )
                            if st.session_state.get("custom_pair_id") in ("", "custom_pair", st.session_state.get("auto_pair_id")):
                                st.session_state["custom_pair_id"] = new_auto
                            st.session_state["auto_pair_id"] = new_auto
                        except Exception as exc:  # noqa: BLE001
                            st.session_state["fetched_jd_meta"] = None
                            st.session_state["jd_fetch_error"] = str(exc)

                    if st.session_state.get("jd_fetch_error"):
                        st.warning(st.session_state["jd_fetch_error"], icon=":material/warning:")
                    elif st.session_state.get("fetched_jd_meta"):
                        meta = st.session_state["fetched_jd_meta"]
                        with st.container(horizontal=True):
                            if meta.get("title"):
                                st.badge(meta["title"], icon=":material/work:", color="blue")
                            if meta.get("company"):
                                st.badge(meta["company"], icon=":material/business:", color="green")
                            if meta.get("domain"):
                                st.badge(meta["domain"], icon=":material/public:", color="gray")
                else:
                    uploaded_jd = st.file_uploader(
                        "Upload job description (.txt, .md, or text .pdf)",
                        type=["txt", "md", "pdf"],
                        key="custom_jd_file",
                    )

                if uploaded_jd is not None:
                    try:
                        custom_jd_text = extract_uploaded_text(uploaded_jd.name, uploaded_jd.getvalue())
                        st.badge(
                            f"Loaded {uploaded_jd.name} ({len(custom_jd_text):,} chars)",
                            icon=":material/check_circle:",
                            color="green",
                        )
                    except ValueError as exc:
                        st.error(str(exc), icon=":material/error:")
                else:
                    custom_jd_text = st.text_area(
                        "Job description text (editable)",
                        height=155,
                        placeholder="Extracted job details appear here automatically, or paste any job posting text...",
                        key="custom_jd_text",
                    )

        if resume_source_name and resume_source_name != st.session_state.get("last_uploaded_resume_name"):
            st.session_state["last_uploaded_resume_name"] = resume_source_name
            new_auto = suggest_pair_id(
                resume_source_name,
                st.session_state.get("custom_target_role", ""),
                fallback="custom_pair",
            )
            if st.session_state.get("custom_pair_id") in ("", "custom_pair", st.session_state.get("auto_pair_id")):
                st.session_state["custom_pair_id"] = new_auto
            st.session_state["auto_pair_id"] = new_auto

        meta_left, meta_right = st.columns(2)
        with meta_left:
            target_role = st.text_input(
                "Target role (auto-detected if left blank)",
                placeholder="e.g., AI Engineer or Senior Backend Developer",
                key="custom_target_role",
            )
        with meta_right:
            pair_id_input = st.text_input(
                "Prep sheet ID (output filename)",
                key="custom_pair_id",
            )
        st.caption(
            "Custom resumes and extracted JD links are staged under `data/custom/` so the sandboxed Filesystem MCP server reads them directly."
        )

    elif input_mode == "Sample scenarios":
        if not sample_map:
            st.warning("No sample scenarios found in data/sample_queries.json.", icon=":material/warning:")
        else:
            left, right = st.columns([1.2, 0.8], vertical_alignment="top")
            with left:
                scenario = st.selectbox(
                    "Sample scenario",
                    list(sample_map.keys()),
                    key="scenario",
                )
                sample = sample_map[scenario]
                resume_file = sample["resume_file"]
                jd_file = sample["jd_file"]
                if sample.get("notes"):
                    st.caption(sample["notes"])
                st.caption(f"Resume: `{resume_file}` · JD: `{jd_file}`")
            with right:
                target_role = st.text_input(
                    "Target role (optional override)",
                    value=sample.get("target_role", ""),
                    key=f"role_sample_{scenario}",
                )
                pair_id_input = st.text_input(
                    "Prep sheet ID (output filename)",
                    value=sample["pair_id"],
                    key=f"pair_sample_{scenario}",
                )

    else:
        left, right = st.columns([1.15, 0.85], vertical_alignment="top")
        with left:
            resume_file = st.selectbox(
                "Resume file (inside data/)",
                resume_options,
                index=0,
                key="data_resume_file",
            )
            jd_file = st.selectbox(
                "Job description file (inside data/)",
                jd_options,
                index=0,
                key="data_jd_file",
            )
        with right:
            target_role = st.text_input(
                "Target role (optional override)",
                value="",
                key="data_target_role",
            )
            default_pair_id = sanitize_pair_id(f"{Path(resume_file).stem}_vs_{Path(jd_file).stem}")
            pair_id_input = st.text_input(
                "Prep sheet ID (output filename)",
                value=default_pair_id,
                key="data_pair_id",
            )

    if input_mode != "Resume upload & JD link" and resume_file and jd_file:
        preview_exp = st.expander(
            "Preview selected resume and job description",
            icon=":material/description:",
            on_change="rerun",
            key="doc_preview_expander",
        )
        if preview_exp.open:
            with preview_exp:
                p_left, p_right = st.columns(2)
                with p_left:
                    st.caption(f"Resume: `{resume_file}`")
                    st.text_area(
                        "Resume text preview",
                        value=read_data_preview(resume_file, DATA_DIR),
                        height=220,
                        disabled=True,
                        label_visibility="collapsed",
                        key="preview_resume_box",
                    )
                with p_right:
                    st.caption(f"Job description: `{jd_file}`")
                    st.text_area(
                        "Job description text preview",
                        value=read_data_preview(jd_file, DATA_DIR),
                        height=220,
                        disabled=True,
                        label_visibility="collapsed",
                        key="preview_jd_box",
                    )

    can_run = bool(
        (custom_resume_text.strip() and custom_jd_text.strip())
        if input_mode == "Resume upload & JD link"
        else (resume_file and jd_file)
    )
    run_clicked = st.button(
        "Analyze skill gap & build prep plan",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
        disabled=not can_run,
        key="run_pipeline_btn",
    )

    if run_clicked:
        pair_id = sanitize_pair_id(pair_id_input)
        if pair_id != pair_id_input:
            st.info(f"Prep sheet ID sanitized to `{pair_id}`.", icon=":material/tune:")

        run_session_id = st.session_state["session_id"]
        try:
            if input_mode == "Resume upload & JD link":
                resume_file, jd_file = stage_custom_pair(
                    resume_text=custom_resume_text,
                    jd_text=custom_jd_text,
                    pair_id=pair_id,
                    data_dir=DATA_DIR,
                )

            started = time.perf_counter()
            with st.status(
                "Running 3-node LangGraph pipeline (extract_skills → score_gap → generate_questions)...",
                expanded=True,
            ) as status:
                st.write("1. Reading sandboxed files via official Filesystem MCP and extracting skills (4B Ollama)...")
                st.write("2. Computing deterministic alias-aware overlap via local FastMCP (`compute_skill_overlap`)...")
                st.write("3. Generating gap-targeted preparation plan, suggestions, and saving prep sheet (`save_prep_sheet`)...")
                try:
                    result = _run_in_new_loop(
                        lambda: agent_graph.run_pipeline(
                            resume_file=resume_file,
                            jd_file=jd_file,
                            pair_id=pair_id,
                            target_role=target_role.strip() or None,
                            session_id=run_session_id,
                        )
                    )
                except Exception:
                    status.update(label="Pipeline failed", state="error", expanded=False)
                    raise
                elapsed_s = round(time.perf_counter() - started, 2)
                status.update(
                    label=f"Analysis finished in {elapsed_s:.2f}s",
                    state="complete",
                    expanded=False,
                )

            st.session_state["result"] = result
            st.session_state["last_elapsed_s"] = elapsed_s
            overlap = result.get("overlap") or {}
            history = list(st.session_state.get("run_history") or [])
            history.append(
                {
                    "Pair ID": result.get("pair_id", pair_id),
                    "Target role": result.get("target_role", ""),
                    "Coverage (%)": float(overlap.get("coverage_percent", 0.0)),
                    "Matched": int(overlap.get("matched_count", 0)),
                    "Missing": int(overlap.get("missing_count", 0)),
                    "Extra": len(overlap.get("extra_resume_skills") or []),
                    "Elapsed (s)": elapsed_s,
                    "Trace ID": result.get("trace_id") or "local",
                }
            )
            st.session_state["run_history"] = history[-25:]
        except Exception as exc:  # noqa: BLE001
            st.session_state["result"] = None
            st.error(f"Pipeline failed: {_format_exception_message(exc)}", icon=":material/error:")
            with st.expander("Troubleshooting and traceback", icon=":material/warning:"):
                st.code(traceback.format_exc())
                st.markdown(
                    "- Check Ollama is running: `ollama serve` and `ollama list` shows `qwen3:4b`.\n"
                    "- Check Node.js/npx is installed so `npx @modelcontextprotocol/server-filesystem` can start.\n"
                    "- Check that your resume and JD both mention concrete technical skills (not only a job title)."
                )

    # ---------------- Step 2: Actionable Results ----------------
    result = st.session_state.get("result")
    if not result:
        return

    st.space("small")
    overlap = result["overlap"]
    sheet = result["prep_sheet"]
    prompt_versions = result.get("prompt_versions", {})
    node_timings = result.get("node_timings", {})
    role_title = result.get("target_role") or sheet.get("target_role", "")
    tier_label, tier_color = readiness_tier(
        float(overlap.get("coverage_percent", 0.0)),
        int(overlap.get("missing_count", 0)),
        int(overlap.get("jd_skill_count", 0)),
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(f"2. Skill gap & prep plan — {role_title}", icon=":material/analytics:", anchor=False)
        st.badge(tier_label, icon=":material/insights:", color=tier_color)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Skill coverage", f"{overlap['coverage_percent']:.2f}%", border=True, height="stretch")
    m2.metric("Matched skills", f"{overlap['matched_count']}/{overlap['jd_skill_count']}", border=True, height="stretch")
    m3.metric("Missing skills (gaps)", str(overlap["missing_count"]), border=True, height="stretch")
    m4.metric("Extra resume strengths", str(len(overlap["extra_resume_skills"])), border=True, height="stretch")

    st.progress(min(max(float(overlap["coverage_percent"]) / 100.0, 0.0), 1.0))
    st.info(
        sheet.get("summary") or "No summary produced.",
        title="Readiness summary",
        icon=":material/analytics:",
    )

    tab_gap, tab_prep, tab_suggestions, tab_trace = st.tabs(
        [
            ":material/target: What's missing & skill breakdown",
            ":material/quiz: What to prepare & interview questions",
            ":material/lightbulb: Suggestions & study checklist",
            ":material/description: Prep sheet & trace",
        ]
    )

    with tab_gap:
        gap_left, gap_right = st.columns([1.45, 0.85], vertical_alignment="top")
        with gap_left:
            info_cols = st.columns(3)
            with info_cols[0]:
                with st.container(border=True, height="stretch"):
                    st.markdown(":orange-badge[Priority gaps]")
                    st.markdown("**Missing skills**")
                    st.markdown(" ".join(f"`{s}`" for s in overlap["missing_skills"]) or "_None — full coverage_")
            with info_cols[1]:
                with st.container(border=True, height="stretch"):
                    st.markdown(":green-badge[Strengths]")
                    st.markdown("**Matched skills**")
                    st.markdown(" ".join(f"`{s}`" for s in overlap["matched_skills"]) or "_None_")
            with info_cols[2]:
                with st.container(border=True, height="stretch"):
                    st.markdown(":blue-badge[Bonus]")
                    st.markdown("**Extra resume skills**")
                    st.markdown(" ".join(f"`{s}`" for s in overlap["extra_resume_skills"]) or "_None_")
        with gap_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Skill coverage distribution**")
                _render_skill_chart(overlap)

        matrix_rows = build_skill_matrix(
            overlap,
            result.get("resume_skills") or [],
            result.get("jd_skills") or [],
        )
        if matrix_rows:
            st.markdown("**Skill-by-skill comparison**")
            st.dataframe(
                pd.DataFrame(matrix_rows),
                hide_index=True,
                alt="Skill-by-skill comparison showing Missing, Matched, and Extra status between resume and job description",
            )

        alias_rows = build_alias_rows(
            result.get("resume_skills") or [],
            result.get("jd_skills") or [],
        )
        if alias_rows:
            st.markdown("**Deterministic alias normalizations**")
            st.dataframe(
                pd.DataFrame(alias_rows),
                hide_index=True,
                alt="Extracted skill names normalized to canonical skill identifiers",
            )

    with tab_prep:
        st.caption(
            "Priority gap targets come first so you can close missing skills, followed by validation questions to defend your listed experience."
        )
        missing_set = {canonicalize_skill(s) or s.strip().lower() for s in (overlap.get("missing_skills") or [])}
        questions = sheet.get("questions", [])
        for index, question in enumerate(questions, start=1):
            skill_name = str(question.get("skill", ""))
            is_gap = (canonicalize_skill(skill_name) or skill_name.strip().lower()) in missing_set
            with st.expander(f"{index}. {skill_name}", expanded=(index <= 2 or is_gap)):
                if is_gap:
                    st.badge("Gap target — prepare this", icon=":material/target:", color="orange")
                else:
                    st.badge("Validation — defend experience", icon=":material/verified:", color="green")
                if question.get("what_to_prepare"):
                    st.markdown(f"**What to prepare:** {question['what_to_prepare']}")
                st.markdown(f"**Likely question:** {question['question']}")
                st.markdown(f"**Why interviewers ask this:** {question['why_it_matters']}")
                st.markdown(f"**Follow-up probe:** {question['follow_up']}")

    with tab_suggestions:
        sug_left, sug_right = st.columns(2, vertical_alignment="top")
        with sug_left:
            with st.container(border=True, height="stretch"):
                st.markdown("**Tailored resume & gap-bridging suggestions**")
                suggestions = sheet.get("resume_suggestions") or []
                if suggestions:
                    for idx, tip in enumerate(suggestions, start=1):
                        st.markdown(f"{idx}. {tip}")
                else:
                    st.caption("No additional resume suggestions generated for this run.")

        with sug_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Interactive study plan checklist**")
                study_items = sheet.get("study_plan") or []
                run_pair = str(result.get("pair_id", "run"))
                completed_count = 0
                for idx, item in enumerate(study_items, start=1):
                    cb_key = f"study_done_{run_pair}_{idx}"
                    checked = st.checkbox(item, key=cb_key)
                    if checked:
                        completed_count += 1
                if study_items:
                    st.progress(completed_count / len(study_items))
                    st.caption(f"{completed_count} of {len(study_items)} study steps checked off.")

    with tab_trace:
        st.download_button(
            "Download prep sheet (.md)",
            data=result.get("prep_sheet_markdown", ""),
            file_name=f"{result.get('pair_id', 'prep')}_prep_sheet.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
            key="download_prep_sheet_btn",
        )
        with st.container(border=True):
            st.markdown(result.get("prep_sheet_markdown", ""))

        trace_url = result.get("trace_url")
        trace_id = result.get("trace_id")
        meta_table: dict[str, str] = {
            "Session ID": str(result.get("session_id", "")),
            "Pair ID": str(result.get("pair_id", "")),
            "Trace ID": str(trace_id or "Langfuse not configured"),
            "Saved prep sheet": str(result.get("prep_sheet_path", "")),
            "Model": OLLAMA_MODEL,
            "Prompt versions": json.dumps(prompt_versions),
        }
        if node_timings:
            meta_table["Node timings (s)"] = ", ".join(f"{k}={v}s" for k, v in node_timings.items())
        if st.session_state.get("last_elapsed_s") is not None:
            meta_table["Total wall time"] = f"{st.session_state['last_elapsed_s']:.2f}s"

        st.table(
            meta_table,
            border="horizontal",
            width="content",
            alt="Pipeline run metadata, Langfuse trace ID, and per-node timings",
        )
        if trace_url:
            st.link_button(
                "Open Langfuse trace",
                trace_url,
                icon=":material/visibility:",
                key="open_trace_btn",
            )

        history = st.session_state.get("run_history") or []
        if history:
            st.markdown("**Session run history**")
            st.dataframe(
                pd.DataFrame(list(reversed(history))),
                hide_index=True,
                alt="Summary of pipeline runs executed in this Streamlit session",
            )


if __name__ == "__main__":
    if "--cli" in sys.argv:
        main_cli()
    else:
        render_app()
