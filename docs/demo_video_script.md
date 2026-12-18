# 5–10 Minute Demo Video Script

Recording checklist (from `Guidelines.txt`):
- [ ] 5–10 minutes, crisp screen recording (≤ 800 MB), uploaded to Google Drive.
- [ ] Drive sharing set to **Anyone with the link – Viewer**.
- [ ] Video covers: Problem Statement → GitHub Repo Walkthrough → Live Run → Evaluation → Langfuse Trace Walkthrough → Failure-to-Fix Post-Mortem.
- [ ] Paste the Drive link into the top of `README.md` and into the submission Google Form.

Before recording, make sure these are running/ready:
- `ollama serve` (and `ollama list` shows `qwen3:4b`)
- `.env` contains Langfuse keys (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`)
- Langfuse prompts uploaded: `python scripts/upload_prompts.py`
- Streamlit command ready: `python -m streamlit run src/app.py`
- Browser tabs open: GitHub repo, Langfuse project (Traces + Datasets/Experiments), `eval/results.json`, `docs/langfuse_traces/`
- Nothing else using the GPU (close games/heavy apps) so pipeline runs stay around 30–60 seconds per case.

---

## 0:00–0:45 — Problem statement (talking head or title slide)

- "I built **Resumera** (Project 9 on the **Agent track**): the **Resume vs. JD Skill Gap & Interview Prep Agent**."
- Problem: candidates and coaches manually compare a resume against a job description (or a messy live job posting link), misjudge keyword coverage, and practice generic questions instead of preparing for real skill gaps.
- What it does: ingests a resume (`.pdf`/`.txt`/`.md`/paste) and a public JD URL or text (`src/jd_fetcher.py`), reads them via the official Filesystem MCP server, extracts skills with a **local 4B Ollama model (`qwen3:4b`, `num_ctx=8192`, temperature 0)**, computes a **deterministic skill-overlap score**, and generates **gap-targeted interview questions, per-question `what_to_prepare` guidance, an interactive study checklist, resume improvement suggestions, and a downloadable Markdown prep sheet**.
- Stack headline: LangChain + LangGraph (3-node sequential Plan-and-Execute) + `langchain-mcp-adapters` + official Filesystem MCP + local FastMCP server + Langfuse observability/eval.

## 0:45–2:15 — GitHub repository walkthrough

Show the repo tree in VS Code / GitHub and briefly open:

1. `README.md` — track declaration, architecture, one-command run, eval pass rate, trace proof links, demo video link.
2. `data/` — 6 curated, de-identified sample resumes + 6 JDs, plus `sample_queries.json`; explain the `SKILLS` / `Required Skills` sections and deliberate aliases (`Postgres`, `K8s`, `JS`, `TS`).
3. `src/config.py` — Ollama config (`num_ctx=8192`, `temperature=0`) and shared Langfuse `CallbackHandler` setup (`session_id`, tags, metadata, flush).
4. `src/skills.py` — deterministic canonicalization + overlap math (single source of truth for tool, dataset, and evaluator).
5. `src/prompts.py` — versioned prompts (`v2` + `jd-extract-skills-prose` active, `v1` kept for baseline reproduction), mirrored in Langfuse Prompt Management (`upload_prompts.py`), with local fallback.
6. `src/agent/mcp_client.py` + `src/agent/mcp_server.py` — two stdio MCP servers wired via `MultiServerMCPClient`; **strictly ≤ 4 whitelisted tools**:
   - Filesystem MCP: `list_directory`, `read_text_file`
   - Local FastMCP: `compute_skill_overlap`, `save_prep_sheet`
7. `src/agent/graph.py` — `StateGraph` with 3 deterministic nodes `extract_skills → score_gap → generate_questions`, compiled linearly, invoked with `recursion_limit=6`; Pydantic schemas (`SkillExtraction`, `OverlapResult`, `InterviewPrepSheet`); source-grounding + prose-atomicity guardrails.
8. `src/jd_fetcher.py` + `src/app.py` + `src/app_helpers.py` — SSRF-safe JD URL parser + Streamlit UI (**Resume upload & JD link** default mode, **Sample scenarios**, **Data files**, readiness tier, ECharts breakdown, 4 tabs, interactive study checklist) + `--cli`.
9. `eval/` + `docs/langfuse_traces/` — dataset, deterministic evaluator, failure-to-fix write-up, exported trace/eval proof.

## 2:15–4:15 — Live run (Streamlit)

1. Start app: `python -m streamlit run src/app.py`.
2. In the sidebar, point out: model `qwen3:4b`, Ollama URL, 4 active tools, Langfuse configured, prompt variant `v2`, `session_id`.
3. Switch to **Sample scenarios** and choose **`demo_frontend_alias_match`** (Frontend resume vs Frontend Engineer JD) — preview: alias handling for `JS`/`TS`, and one real gap (`Node.js`). Click **Analyze skill gap & build prep plan**. (You can also show **Resume upload & JD link** briefly: upload a resume PDF, paste a public job URL, click **Extract JD**!)
4. While it runs (~30–60s), narrate the 3 nodes:
   - `extract_skills`: `list_directory` + `read_text_file` via Filesystem MCP, then structured extraction with the 4B model.
   - `score_gap`: deterministic FastMCP `compute_skill_overlap`, no LLM.
   - `generate_questions`: structured interview questions (`what_to_prepare`, `study_plan`, `resume_suggestions`) and `save_prep_sheet` via FastMCP.
5. Show results across the dashboard:
   - Readiness tier badge, 4 KPI metrics (**90.91%**, 10/11 JD skills matched, 1 missing `node.js`, 1 extra `redux`), and the ECharts donut breakdown.
   - Tabs: **What's missing & skill breakdown**, **What to prepare & interview questions**, **Suggestions & study checklist** (tick a checkbox!), and **Prep sheet & trace** (download button + `outputs/<pair_id>_prep_sheet.md`).
6. (Optional if time) Run a second scenario, e.g. `demo_zero_overlap` or click a different sample, to show robustness; keep it brief.
7. Mention that `recursion_limit=6` bounds the 3-node graph so it always terminates.

## 4:15–5:45 — Langfuse trace walkthrough

Open the trace link shown in the app results (or the Langfuse project → Tracing):

1. Show the **trace** for the demo run:
   - trace name `resume-jd-pipeline`, **session_id** `eval-...`/UI session id, **tags** (`agent`, `sequential`, `resume-jd`, `model:qwen3:4b`, `prompt:v2`), metadata (pair_id, orchestration, prompt version).
   - Trace tree: root chain with 3 LangGraph node spans (`extract_skills`, `score_gap`, `generate_questions`).
   - Under `extract_skills`: **Filesystem MCP tool spans** `list_directory` / `read_text_file` with exact arguments and outputs, and the two generation spans with token usage.
   - Under `score_gap`: **FastMCP tool span** `compute_skill_overlap` with arguments and deterministic JSON output.
   - Under `generate_questions`: LLM generation span, then **FastMCP tool span** `save_prep_sheet` with args/output.
   - Point out per-span **latency** and **token counts** (`input`/`output`/`total`), aggregated at trace level.
2. Show Langfuse **Prompts**: `resume-extract-skills`, `jd-extract-skills`, `generate-interview-questions` with production label (v2), and note local fallback.
3. Show exported JSON/tree proof in `docs/langfuse_traces/final-v2/traces/case_04_tree.txt` (optional quick look).

## 5:45–7:30 — Automated evaluation + failure-to-fix post-mortem

1. Open `eval/dataset.json`: 12 curated resume/JD pairs (strong, partial, cross-role, zero-overlap) with exact ground truth generated by `eval/build_dataset.py`.
2. Explain deterministic metrics in `eval/run_eval.py` (no LLM-as-judge):
   - `coverage_exact_match` (exact numeric match)
   - matched / missing / extra skill lists, skill counts, full overlap JSON exact match
   - Pydantic `schema_valid`
   - `gap_targeted_questions` (every missing skill has a targeted question)
   - `prep_sheet_saved` (file exists and contains expected overlap)
3. Show **Langfuse Dataset & Experiment** results: dataset `resume-jd-skill-gap-eval`, runs `baseline-before-fix` and `final-v3` (and exported traces in `final-v2`); scores attached per item and aggregated run-level means. Read final pass rates: **12/12 coverage exact-match (100%), 12/12 core all-pass (100%)**; baseline was 11/12 coverage and 9/12 core all-pass.
4. Failure-to-fix story (`eval/failure_case.md`):
   - **What failed:** baseline run scored **11/12 coverage exact-match**; `case_02` expected **100.0%** but got **91.67%** (also corrupted `missing_skills`/questions on `case_07` and `case_12`).
   - **Root cause:** 4B model extracted `"PyT:orch"` instead of `"PyTorch"` from JD 2; canonicalization produced a bogus `"pyt orch"` skill, so the real `pytorch` showed as missing.
   - **Why it slipped through:** schema only checked `list[str]`; no source-grounding validation.
   - **Fix:** concise v2 extraction prompts + deterministic `validate_extracted_skills` (grounding + section completeness) and `validate_prep_sheet` (target coverage + missing-skill framing) with one repair retry; unit/integration/UI tests in `tests/`; legacy v1 prompts + no guardrail selectable via `RESUME_JD_PROMPT_VARIANT=v1` for reproduction.
   - **After:** `final-v2` run: **12/12 all metrics pass (100% coverage, 12/12 core all-pass)**.
   - Show Langfuse baseline trace for `case_02` vs fixed trace, plus exported artifacts under `docs/langfuse_traces/`.

## 7:30–8:30 — Reproducibility, limitations, close

- Show README "One-command run" commands: pull `qwen3:4b`, install requirements, configure `.env`, upload prompts, run Streamlit, run eval.
- Mention tests: all 7 suites (`test_overlap.py`, `test_grounding.py`, `test_eval_scoring.py`, `test_pipeline_helpers.py`, `test_graph_integration.py`, `test_jd_fetcher.py`, `test_app_ui.py`).
- Honest limitations: curated/de-identified `.txt` eval samples + real `.pdf`/public JD URL ingestion (`src/jd_fetcher.py`); scanned image-only PDFs and JS-only/login/CAPTCHA portals prompt the user to paste JD text instead of bypassing access controls; 4B local model takes ~30–60s on curated pairs (longer on dense prose JDs); generated questions and suggestions are practice aids, not verified facts.
- Close: "4 MCP tools, 3 deterministic graph nodes, real MCP tool-call tracing in Langfuse, 12-case deterministic eval, and a documented failure-to-fix loop."

---

### Useful commands while recording

```powershell
# Terminal 1 (if Ollama is not already running)
ollama serve

# Terminal 2 (repo root)
.\.venv\Scripts\python.exe -m streamlit run src/app.py

# Optional: show eval results JSON summary
.\.venv\Scripts\python.exe -c "import json; r=json.load(open('eval/results.json',encoding='utf-8')); print(r['summary']['coverage_exact_match_rate'], r['summary']['core_all_pass_rate'])"
```
