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

- "I built Project 9 on the **Agent track**: the **Resume vs. JD Skill Gap & Interview Prep Agent**."
- Problem: candidates and coaches manually compare a resume against a job description, misjudge keyword coverage, and then practice generic questions instead of targeting real gaps.
- What it does: reads a resume and JD with the official Filesystem MCP server, extracts skills with a **local 4B Ollama model (`qwen3:4b`, `num_ctx=8192`, temperature 0)**, computes a **deterministic skill-overlap score**, and generates **gap-targeted interview questions + study plan + downloadable prep sheet**.
- Stack headline: LangChain + LangGraph (3-node sequential Plan-and-Execute) + `langchain-mcp-adapters` + official Filesystem MCP + local FastMCP server + Langfuse observability/eval.

## 0:45–2:15 — GitHub repository walkthrough

Show the repo tree in VS Code / GitHub and briefly open:

1. `README.md` — track declaration, architecture, one-command run, eval pass rate, trace proof links, demo video link.
2. `data/` — 6 curated, de-identified sample resumes + 6 JDs, plus `sample_queries.json`; explain the `SKILLS` / `Required Skills` sections and deliberate aliases (`Postgres`, `K8s`, `JS`, `TS`).
3. `src/config.py` — Ollama config (`num_ctx=8192`, `temperature=0`) and shared Langfuse `CallbackHandler` setup (`session_id`, tags, metadata, flush).
4. `src/skills.py` — deterministic canonicalization + overlap math (single source of truth for tool, dataset, and evaluator).
5. `src/prompts.py` — versioned prompts (`v2` active, `v1` kept for baseline reproduction), mirrored in Langfuse Prompt Management, with local fallback.
6. `src/agent/mcp_client.py` + `src/agent/mcp_server.py` — two stdio MCP servers wired via `MultiServerMCPClient`; **exactly 4 whitelisted tools**:
   - Filesystem MCP: `list_directory`, `read_text_file`
   - Local FastMCP: `compute_skill_overlap`, `save_prep_sheet`
7. `src/agent/graph.py` — `StateGraph` with 3 deterministic nodes `extract_skills → score_gap → generate_questions`, compiled linearly, invoked with `recursion_limit=6`; Pydantic schemas (`SkillExtraction`, `OverlapResult`, `InterviewPrepSheet`); source-grounding guardrail.
8. `src/app.py` — Streamlit UI (also supports `--cli`).
9. `eval/` + `docs/langfuse_traces/` — dataset, deterministic evaluator, failure-to-fix write-up, exported trace/eval proof.

## 2:15–4:15 — Live run (Streamlit)

1. Start app: `python -m streamlit run src/app.py`.
2. In the sidebar, point out: model `qwen3:4b`, Ollama URL, 4 active tools, Langfuse configured, prompt variant `v2`, `session_id`.
3. Choose sample scenario **`demo_frontend_alias_match`** (Frontend resume vs Frontend Engineer JD) — preview: alias handling for `JS`/`TS`, and one real gap (`Node.js`). Click **Run pipeline**.
4. While it runs (~30–60s), narrate the 3 nodes:
   - `extract_skills`: `list_directory` + `read_text_file` via Filesystem MCP, then structured extraction with the 4B model.
   - `score_gap`: deterministic FastMCP `compute_skill_overlap`, no LLM.
   - `generate_questions`: structured interview questions and `save_prep_sheet` via FastMCP.
5. Show results:
   - Coverage metric **90.91% (10/11 JD skills)**; matched skills; missing skill `node.js`; extra resume skill `redux`.
   - Targeted interview questions for the gap and matched skills; study plan.
   - "Prep sheet markdown" tab and download button; show `outputs/<pair_id>_prep_sheet.md` saved on disk.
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
3. Show exported JSON/tree proof in `docs/langfuse_traces/fixed-after-fix/traces/case_04_tree.txt` (optional quick look).

## 5:45–7:30 — Automated evaluation + failure-to-fix post-mortem

1. Open `eval/dataset.json`: 12 curated resume/JD pairs (strong, partial, cross-role, zero-overlap) with exact ground truth generated by `eval/build_dataset.py`.
2. Explain deterministic metrics in `eval/run_eval.py` (no LLM-as-judge):
   - `coverage_exact_match` (exact numeric match)
   - matched / missing / extra skill lists, skill counts, full overlap JSON exact match
   - Pydantic `schema_valid`
   - `gap_targeted_questions` (every missing skill has a targeted question)
   - `prep_sheet_saved` (file exists and contains expected overlap)
3. Show **Langfuse Dataset & Experiment** results: dataset `resume-jd-skill-gap-eval`, runs `baseline-before-fix` and `fixed-after-fix`; scores attached per item and aggregated run-level means. Read final pass rates: **12/12 coverage exact-match (100%), 12/12 core all-pass (100%)**; baseline was 11/12 coverage and 9/12 core all-pass.
4. Failure-to-fix story (`eval/failure_case.md`):
   - **What failed:** baseline run scored **11/12 coverage exact-match**; `case_02` expected **100.0%** but got **91.67%** (also corrupted `missing_skills`/questions on `case_07` and `case_12`).
   - **Root cause:** 4B model extracted `"PyT:orch"` instead of `"PyTorch"` from JD 2; canonicalization produced a bogus `"pyt orch"` skill, so the real `pytorch` showed as missing.
   - **Why it slipped through:** schema only checked `list[str]`; no source-grounding validation.
   - **Fix:** concise v2 extraction prompts + deterministic `validate_grounded_skills` guardrail with one repair retry and explicit feedback; deterministic explicit question target plan; unit tests in `tests/test_grounding.py` and `tests/test_pipeline_helpers.py`; legacy v1 prompts + no guardrail selectable via `RESUME_JD_PROMPT_VARIANT=v1` for reproduction.
   - **After:** `fixed-after-fix` run: **12/12 all metrics pass (100% coverage, 12/12 core all-pass)**.
   - Show Langfuse baseline trace for `case_02` vs fixed trace, plus exported artifacts under `docs/langfuse_traces/`.

## 7:30–8:30 — Reproducibility, limitations, close

- Show README "One-command run" commands: pull `qwen3:4b`, install requirements, configure `.env`, upload prompts, run Streamlit, run eval.
- Mention tests: `python tests/test_overlap.py`, `python tests/test_grounding.py`, `python tests/test_eval_scoring.py`, `python tests/test_pipeline_helpers.py`.
- Honest limitations: documents are curated/de-identified `.txt` samples modeled on Kaggle resume categories (not scanned PDFs); 4B local model can be slow (~30–60s/pair on laptop GPU); deterministic overlap depends on explicit skills sections and canonicalization map; generated questions are practice prompts, not verified facts about the candidate.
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
