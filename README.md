# Resumera — Resume vs. JD Skill Gap & Interview Prep Agent

> **Demo video (5–10 min):** https://drive.google.com/file/d/181dmkfxRMsGEdE1QAdCMfNR_56v4e9qh/view?usp=sharing  
> Walkthrough script + recording checklist: [`docs/demo_video_script.md`](docs/demo_video_script.md)

## Submission declaration

| Field | Value |
|---|---|
| **Project name** | **Resumera** (`Project 9 — Resume vs. JD Skill Gap & Interview Prep Agent`) |
| **Track** | Agent |
| **Orchestration pattern** | Sequential Plan-and-Execute, deterministic 3-node LangGraph (`extract_skills → score_gap → generate_questions`), `recursion_limit=6` |
| **Local 4B model** | Ollama **`qwen3:4b`** (`num_ctx=8192`, `num_predict=3072`, `temperature=0`, `seed=42`); any pulled 4B model can be selected with `OLLAMA_MODEL` (e.g. `gemma3:4b`) |
| **MCP servers** | Official Filesystem MCP server (stdio) + local FastMCP server (stdio) |
| **Active tools (capped at ≤ 4)** | `list_directory`, `read_text_file`, `compute_skill_overlap`, `save_prep_sheet` |
| **Observability** | Langfuse `CallbackHandler` traces (`session_id`, tags, metadata, tool spans, generations, latency, tokens), Langfuse Prompt Management, Langfuse Dataset experiment |

Resumera takes one resume (uploaded `.pdf`/`.txt`/`.md` or pasted text) and one job description
(extracted automatically from a public job URL or pasted/uploaded), stages them cleanly under
`data/`, reads them through the official Filesystem MCP server, extracts explicitly listed or
prose skills with a local 4B Ollama model, computes an exact deterministic skill overlap, and
generates a gap-targeted interview prep sheet (what is missing, what to prepare, practice questions,
interactive study checklist, resume improvement suggestions, and downloadable Markdown) saved through
a local FastMCP tool. Every step is traced to Langfuse and the same pipeline is scored
deterministically on a 12-case Langfuse Dataset.

---

## 1. Problem and product

Candidates and career coaches compare resumes to job descriptions by hand: it is easy to
misread keyword coverage, miss real gaps, or practise generic questions instead of preparing
for the gaps. This agent automates the full loop:

1. **Ingest & Read** a resume (`.pdf`/`.txt`/`.md`/paste) and job description (live public JD URL via `src/jd_fetcher.py`, file upload, or paste), staged under `data/` and read through the sandboxed official Filesystem MCP server (keeping active agent MCP tools strictly at `≤ 4`).
2. **Extract** skills with a local 4B Ollama model using Pydantic structured output (with prose-JD support and verbatim grounding guardrails).
3. **Score** coverage with deterministic alias-aware canonicalization (`Postgres → postgresql`, `JS → javascript`, `TS → typescript`, `K8s → kubernetes`, `RAG → rag`, `SLM → slm`, `LoRA fine-tuning → fine-tuning`, …).
4. **Prepare & Act** with gap-targeted interview questions (every missing skill + matched-skill validation questions), per-question `what_to_prepare` topics, an interactive study checklist, and tailored `resume_suggestions`.
5. **Visualize & Save** a readiness tier, Apache ECharts skill breakdown, and Markdown prep sheet under `outputs/<pair_id>_prep_sheet.md` with a one-click download button.

The 4B model is only used for language extraction and question wording; **all arithmetic,
alias handling, matching, and pass/fail evaluation is deterministic Python**.

---

## 2. Architecture

```text
                    ┌────────────────────────── Streamlit UI / CLI ──────────────────────────┐
                    │  src/app.py  (sample scenarios, session_id, results, saved prep sheet)  │
                    └───────────────────────────────────┬────────────────────────────────────┘
                                                        │ run_pipeline()
┌────────────────────────────── LangGraph StateGraph (sequential) ───────────────────────────────┐
│                                                                                                 │
│  START ──▶ extract_skills ──▶ score_gap ──▶ generate_questions ──▶ END                          │
│              │                  │                  │                                            │
│              │                  │                  ├─ 4B LLM structured output (Pydantic)       │
│              │                  │                  └─ save_prep_sheet (FastMCP) ──▶ outputs/*.md │
│              │                  └─ compute_skill_overlap (FastMCP, NO LLM)                      │
│              │                                                                                  │
│              ├─ list_directory / read_text_file (official Filesystem MCP, scoped to data/)     │
│              ├─ 4B LLM structured output: SkillExtraction (resume + JD)                         │
│              └─ deterministic grounding guardrail + one repair retry                            │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
   Every node / MCP tool / ChatOllama generation is traced to Langfuse with shared session_id,
   tags, metadata, latency and token usage; `recursion_limit=6` bounds the 3-node graph.
```

### Active toolset — exactly 4 tools

| Tool | MCP server | Transport | Purpose |
|---|---|---|---|
| `list_directory` | Official `@modelcontextprotocol/server-filesystem` | stdio via `langchain-mcp-adapters` | Lists sandboxed `data/` directory (exercised on every run) |
| `read_text_file` | Official `@modelcontextprotocol/server-filesystem` | stdio via `langchain-mcp-adapters` | Reads the selected resume and JD `.txt` files |
| `compute_skill_overlap` | Local `FastMCP` (`src/agent/mcp_server.py`) | stdio | Deterministic alias-aware matching, counts, coverage percent |
| `save_prep_sheet` | Local `FastMCP` (`src/agent/mcp_server.py`) | stdio | Safely validates `pair_id` and writes `outputs/<pair_id>_prep_sheet.md` |

`src/config.py` defines the whitelist, `src/agent/mcp_client.py` loads both servers and filters
to these four tools (asserting `len <= 4`), and all other Filesystem MCP tools (write/edit/etc.)
are discarded.

### LangGraph nodes

| Node | What it does | LLM? | MCP tools used |
|---|---|---|---|
| `extract_skills` | Derives target role; renders versioned prompts (selecting the prose-JD extractor when no explicit skills header is present); extracts skills from resume and JD via `SkillExtraction` structured output; validates grounding + prose atomicity + explicit section completeness (with one repair retry and grounded-atomic fallback for prose JDs) | `qwen3:4b` | `list_directory`, `read_text_file` |
| `score_gap` | Validates tool payload as `OverlapResult`; stores matched/missing/extra skills, counts and coverage | No | `compute_skill_overlap` |
| `generate_questions` | Builds explicit `(MISSING)` vs `(MATCHED)` question target plan (all missing skills + up to 2 matched validation skills; zero-gap cases use 4 matched skills); generates questions, `what_to_prepare` guidance, 3–4 step `study_plan`, and `resume_suggestions` (with one repair retry + deterministic fallback); renders Markdown and saves it | `qwen3:4b` | `save_prep_sheet` |

### Prompts and prompt versions

Local versioned prompts live in `src/prompts.py` and are mirrored into **Langfuse Prompt
Management** by `scripts/upload_prompts.py`:

- `resume-extract-skills`
- `jd-extract-skills`
- `jd-extract-skills-prose`
- `generate-interview-questions`

At runtime `render_prompt()` fetches the `production` label from Langfuse first and falls back
to the local templates so the repo stays reproducible offline. Active local prompt variant is
**`v2`**. For reproducibility of the documented failure, `RESUME_JD_PROMPT_VARIANT=v1` selects
the archived `v1` prompts **and** disables the grounding guardrail, recreating the original
before-fix pipeline. (Legacy `v1` local prompts are distinct from Langfuse Prompt Management
version numbers, which start at `1` for the first upload.)

---

## 3. Repository structure

```text
Resumera-Resume-Vs-JD-Skill-Gap-Agent/
├── README.md
├── .env.example                 # all config keys (copy to .env)
├── .streamlit/config.toml       # dual-mode light/dark Streamlit theme + chart palette
├── .github/workflows/ci.yml     # automated test CI workflow (7 deterministic test suites)
├── requirements.txt             # pinned dependencies
├── data/
│   ├── README.md                # provenance + de-identification caveats
│   ├── resumes/                 # 6 curated synthetic .txt resumes
│   ├── jds/                     # 6 curated synthetic .txt job descriptions
│   ├── custom/                  # gitignored staging folder for UI uploads & fetched JD links
│   └── sample_queries.json      # 6 demo scenarios shown in Streamlit
├── src/
│   ├── config.py                # Ollama 4B config (num_ctx=8192, num_predict=3072), Langfuse + tool whitelist
│   ├── prompts.py               # versioned prompts (v2 + prose JD prompt active, v1 archived) + Langfuse fetch
│   ├── skills.py                # deterministic alias canonicalization + overlap math
│   ├── jd_fetcher.py            # SSRF-safe public JD URL extractor (JSON-LD JobPosting + semantic HTML)
│   ├── app_helpers.py           # JD URL staging, PDF/text extraction, readiness tiers, skill matrix helpers
│   ├── app.py                   # Polished Streamlit UI (Resume upload & JD link default, ECharts, checklist) + --cli
│   └── agent/
│       ├── mcp_server.py        # local FastMCP server (compute_skill_overlap, save_prep_sheet)
│       ├── mcp_client.py        # MultiServerMCPClient wiring, 4-tool cap, TaskGroup exception unwrapping
│       └── graph.py             # Pydantic schemas, 3-node async LangGraph, guardrails, suggestions, run_pipeline
├── eval/
│   ├── build_dataset.py         # regenerates dataset ground truth from data/
│   ├── dataset.json             # 12 eval cases with exact expected overlap outputs
│   ├── run_eval.py              # deterministic evaluator + Langfuse Dataset experiment harness
│   ├── results.json             # FINAL after-fix results (Langfuse-enabled run)
│   ├── failure_case.md          # problem → root cause → fix → before/after evidence
│   └── runs/                    # archived local + Langfuse eval JSON runs
├── scripts/
│   ├── upload_prompts.py        # mirrors prompts into Langfuse Prompt Management
│   └── export_langfuse_proof.py # exports trace trees, tokens, latencies, scores + experiment JSON
├── docs/
│   ├── demo_video_script.md     # 5–10 min video script / recording checklist
│   └── langfuse_traces/         # exported proof from real Langfuse runs
├── tests/
│   ├── test_overlap.py          # deterministic overlap / alias tests
│   ├── test_grounding.py        # extraction grounding, prose atomicity & PDF wrap guardrail tests
│   ├── test_eval_scoring.py     # eval metric tests (catches wrong coverage, missing questions, etc.)
│   ├── test_pipeline_helpers.py # question target plan, framing validation, suggestions & summary tests
│   ├── test_graph_integration.py# async 3-node LangGraph integration + repair retry tests (mocked MCP/LLM)
│   ├── test_jd_fetcher.py       # SSRF check, JSON-LD JobPosting, semantic HTML & authwall detection tests
│   └── test_app_ui.py           # Streamlit AppTest UI (all 3 modes, JD URL mock, errors) + app_helpers tests
└── outputs/                     # generated prep sheets (gitignored)
```

---

## 4. Setup and one-command run

### Prerequisites

- Python **3.12** (3.11+ should work)
- **Ollama** running locally with `qwen3:4b` pulled:
  ```powershell
  ollama pull qwen3:4b
  ollama list          # must show qwen3:4b
  ollama serve         # if the Ollama service is not already running
  ```
- **Node.js / npx** available on PATH (the official Filesystem MCP server is started with `npx -y @modelcontextprotocol/server-filesystem`).
- A Langfuse project (free Hobby cloud tier works) for traces, Prompt Management and Dataset experiments.
  The app/eval still run locally if Langfuse keys are absent.

### One-time setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
python scripts\upload_prompts.py
```

`.env.example` defaults to `OLLAMA_MODEL=qwen3:4b`, `OLLAMA_NUM_CTX=8192`, `OLLAMA_BASE_URL=http://127.0.0.1:11434`.
To use the fallback 4B model instead, set `OLLAMA_MODEL=gemma3:4b`.

### One-command run (Streamlit demo)

After setup, launch the app from the repo root with **one command**:

```powershell
python -m streamlit run src/app.py
```

By default the app opens on **Resume upload & JD link**: upload your resume (`.pdf`, `.txt`, `.md`)
or paste text, paste a public job posting URL and click **Extract JD** (or paste/upload JD text),
review or tweak the extracted JD in the editable box, and click **Run pipeline**. You can then
explore the readiness badge, Apache ECharts skill breakdown, missing skills table, `what_to_prepare`
guidance per question, tailored `resume_suggestions`, an interactive **study checklist**, trace
timings, and the downloadable Markdown prep sheet. Switch to **Sample scenarios** (try
`demo_frontend_alias_match`) or **Data files** at any time to run the deterministic curated pairs.

### Optional CLI run (no Streamlit)

```powershell
python -m src.app --cli --resume resumes/resume_04_frontend_dev.txt `
  --jd jds/jd_04_frontend_engineer.txt --pair-id demo_frontend_cli
```

### Run tests

```powershell
python tests\test_overlap.py
python tests\test_grounding.py
python tests\test_eval_scoring.py
python tests\test_pipeline_helpers.py
python tests\test_graph_integration.py
python tests\test_jd_fetcher.py
python tests\test_app_ui.py
```

---

## 5. Langfuse observability

Every `run_pipeline()` call creates a Langfuse trace named `resume-jd-pipeline` using
`CallbackHandler` (see `src/config.py`). Trace-level context is passed via invoke config and
appears throughout the trace tree:

- **session_id:** Streamlit session / `eval-<run>-<case>`; shared across all runs in one UI session.
- **tags:** `agent`, `sequential`, `resume-jd`, `model:qwen3:4b`, `prompt:v2`, plus eval tags (`eval`, `run:<run_name>`, `case:<case_id>`, dataset tags).
- **metadata:** `pair_id`, `model`, `orchestration`, `prompt_version`, `track`, `eval_run`, `case_id`, `suite`.
- **trace tree:** LangGraph node spans `extract_skills`, `score_gap`, `generate_questions`; MCP tool spans `list_directory`, `read_text_file`, `compute_skill_overlap`, `save_prep_sheet` with real arguments and outputs; `ChatOllama` generation spans with model, prompt/completion tokens, latency and metadata.
- **scores:** deterministic item-level scores from the Langfuse Dataset experiment are attached to the same traces.

### Real trace & experiment proof

| Evidence | Link / file |
|---|---|
| **Final eval experiment (Langfuse Dataset, 12 cases, `final-v3`)** | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=bcf0f75909f440b7` |
| **Previous final eval experiment (`final-v2`)** | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=dc3e46ba9082cce1` |
| **Before-fix baseline experiment (12 cases)** | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=ab008446dfe41bc6` |
| **Final trace export (12 traces + tree text + scores)** | [`docs/langfuse_traces/final-v2/`](docs/langfuse_traces/final-v2/) |
| **Before-fix trace export (12 traces + tree text + scores)** | [`docs/langfuse_traces/baseline-before-fix/`](docs/langfuse_traces/baseline-before-fix/) |
| Final eval summary JSON | [`eval/results.json`](eval/results.json) |
| Langfuse Dataset (12 items) | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/datasets/cmxqd2uw100rgad0mxsubltey` |

Representative direct trace links (viewer needs access to the Langfuse project):

- **After fix — `case_02` (PyTorch fixed, full coverage):** `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/traces/46cdde0ea0a8480febe1dfba8ee3e8d3`
- **After fix — `case_04` (Node.js gap, 3 targeted questions + FastMCP save):** `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/traces/17b0db9f25dddc2505f644db2d80cab1`
- **Before fix — `case_02` (`PyT:orch` slip → 91.67%):** `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/traces/bdcdc142e3688e049026a8a5bfc4b96a`

Each exported `traces/<case_id>_tree.txt` shows the indented observation tree with latency,
token counts, tool args/results and attached deterministic scores; the matching `.json` keeps
the full observation payload for audit.

---

## 6. Evaluation — deterministic Langfuse Dataset run

`eval/run_eval.py` runs the **real pipeline** (real 4B model + MCP servers) over the 12 curated
cases in `eval/dataset.json` (within the required 10–15 queries) and saves them to the Langfuse
Dataset **`resume-jd-skill-gap-eval`** (inputs = resume/JD file paths, expected output = exact
overlap ground truth). It calls `client.run_experiment(...)` with a deterministic item evaluator
and a deterministic run evaluator. **No LLM-as-a-judge is used.**

### Deterministic metrics (10 item-level + run aggregates)

| Metric | Type | What must match exactly |
|---|---|---|
| `coverage_exact_match` | numeric | `coverage_percent` (2-decimal exact equality) |
| `matched_skills_exact_match` | state | exact sorted list of matched canonical skills |
| `missing_skills_exact_match` | state | exact sorted list of missing canonical skills |
| `extra_skills_exact_match` | state | exact sorted list of extra resume skills |
| `skill_counts_exact_match` | state | tuple `(resume count, jd count, matched count, missing count)` |
| `extraction_exact_match` | state | exact canonical resume skills AND JD skills lists |
| `full_overlap_exact_match` | JSON state | every expected `OverlapResult` field equals ground truth |
| `schema_valid` | Pydantic | `OverlapResult` and `InterviewPrepSheet` validate with no empty required fields |
| `gap_targeted_questions` | structural | every missing skill has ≥ 1 question whose `skill` targets it, with all fields non-empty |
| `prep_sheet_saved` | filesystem state | saved file exists, filename matches `pair_id`, contains `pair_id`, coverage line, questions section, non-empty |

Run-level evaluators record the mean of each metric and `core_all_pass_rate` (a case passes
core when all 8 core metrics = 1.0). Results are archived to `eval/runs/<run_name>.json`.

### Results (12 cases, local `qwen3:4b`)

Baseline = archived `v1` prompts and **no grounding guardrail** (`RESUME_JD_PROMPT_VARIANT=v1`).
Final = active `v2` + prose-JD prompts + grounding/atomicity guardrails + explicit question plan + `what_to_prepare`/`resume_suggestions`.
Final Langfuse-enabled numbers (`final-v3`) are in [`eval/results.json`](eval/results.json); the baseline is
archived in [`eval/runs/baseline-before-fix.json`](eval/runs/baseline-before-fix.json) and
[`eval/runs/baseline-v1.json`](eval/runs/baseline-v1.json) (offline copy).

| Metric | Baseline `v1` (before fix) | Final `v3` (after fix) |
|---|---|---|
| `coverage_exact_match` | 11/12 (91.67%) | **12/12 (100%)** |
| `matched_skills_exact_match` | 11/12 (91.67%) | **12/12 (100%)** |
| `missing_skills_exact_match` | 9/12 (75.00%) | **12/12 (100%)** |
| `extra_skills_exact_match` | 11/12 (91.67%) | **12/12 (100%)** |
| `skill_counts_exact_match` | 11/12 (91.67%) | **12/12 (100%)** |
| `extraction_exact_match` | 9/12 (75.00%) | **12/12 (100%)** |
| `full_overlap_exact_match` | 9/12 (75.00%) | **12/12 (100%)** |
| `schema_valid` | 12/12 (100%) | **12/12 (100%)** |
| `gap_targeted_questions` | 10/12 (83.33%) | **12/12 (100%)** |
| `prep_sheet_saved` | 12/12 (100%) | **12/12 (100%)** |
| **Core all-pass cases** | **9/12 (75.00%)** | **12/12 (100%)** |

Ground-truth coverage spans strong matches (100%), partial matches (90.91%–91.67%), low
overlap (16.67%–41.67%) and zero overlap (0.00%), including alias JDs (`Postgres`, `JS`, `TS`,
`K8s`). Ground truth is generated by `eval/build_dataset.py` using the same public
`src/skills.py::compute_overlap` function exposed through the FastMCP tool.

### Reproduce the evaluation

```powershell
# Final run (Langfuse Dataset experiment when keys are configured; else local)
python eval\run_eval.py --run-name final-v3 --output eval\results.json

# Baseline reproduction (before-fix prompts + no guardrail)
$env:RESUME_JD_PROMPT_VARIANT="v1"
python eval\run_eval.py --run-name baseline-repro --output eval\results_baseline_repro.json
Remove-Item Env:\RESUME_JD_PROMPT_VARIANT

# Export trace trees + scores + experiment proof from Langfuse
python scripts\export_langfuse_proof.py --results eval\results.json --out-dir docs\langfuse_traces

# Force fully local run (no Langfuse)
python eval\run_eval.py --run-name local-run --no-langfuse --output eval\results_local.json
```

---

## 7. Failure → root cause → fix → after

Full write-up with before/after evidence: [`eval/failure_case.md`](eval/failure_case.md).

**Summary:** In the baseline `v1` run, 4B extraction of JD 2 produced `"PyT:orch"` instead of
`"PyTorch"`. Canonicalization lowercases and strips punctuation, turning that typo into the
bogus skill `"pyt orch"`, so the real `pytorch` skill became *missing* and coverage fell from
100% to 91.67% on `case_02`; the same slip corrupted `missing_skills` and gap-question targeting
on `case_07` and `case_12`. Schema validation passed because `list[str]` only checked the type.

**Fix:** (1) concise `v2` extraction prompts copied verbatim from the skills sections, plus
(2) deterministic `validate_grounded_skills` guardrail in `extract_skills` that rejects any
extracted skill not literally present in the source document, with one explicit repair retry;
(3) deterministic explicit question target planning so every gap and matched validation skill
gets a question; (4) deterministic factual summary. The archived `v1` path remains available
for reproduction. After the fix: **12/12 cases pass every core metric (100%)**, including exact
overlap percentages and gap-targeted questions.

---

## 8. Data provenance, limitations, and honesty notes

- `data/` contains **curated, de-identified synthetic** `.txt` resumes and JDs; no real people,
  emails, phone numbers, or employers. Format/role categories are modelled on the public Kaggle
  Resume Dataset categories; see [`data/README.md`](data/README.md). The Streamlit UI also accepts
  pasted text, `.txt`/`.md`/text-based `.pdf` uploads, and public JD URLs (parsed via `src/jd_fetcher.py`
  and staged under `data/custom/`); scanned image-only PDFs without OCR are rejected with a clear
  message, and JS-rendered, login-walled, private-network, or CAPTCHA-gated job portals prompt the
  user to paste the JD text instead of bypassing access controls.
- Explicit `SKILLS` / `Required Skills` / `Preferred Skills` sections keep deterministic
  evaluation reproducible for a 4B local model; unstructured prose JDs (such as scraped job links)
  use the dedicated `jd-extract-skills-prose` prompt with atomicity validation and editable preview
  before execution.
- The overlap score is exact for skills the extractor returns; real-world resumes with implicit
  skills or synonyms outside `src/skills.py`'s alias map will not be canonicalized.
- Generated interview questions are practice prompts, not verified facts about a candidate.
- `qwen3:4b` runs locally on CPU/GPU (about 30–60 s per 3-node pipeline run on the demo laptop
  GPU); first run may be slower while MCP/model load.
- Langfuse is optional at runtime: without keys the app and evaluation still work locally, but
  no cloud traces/scores are produced.

---

## 9. Requirement checklist (rubric mapping)

| Requirement | Where |
|---|---|
| Agent track, declared topic, pattern, local 4B model | Top declaration table, §2; Streamlit sidebar |
| MCP servers (official Filesystem + local FastMCP), ≤ 4 active tools | `src/agent/mcp_client.py`, `src/agent/mcp_server.py`, `src/config.py`; §2 table |
| LangGraph orchestration with explicit `recursion_limit` | `src/agent/graph.py` (`RECURSION_LIMIT = 6`, 3 nodes, sequential edges) |
| Langfuse `CallbackHandler` with session_id / tags / metadata | `src/config.py`, `src/agent/graph.py::run_pipeline`; exported trace JSON/tree in `docs/langfuse_traces/` |
| Langfuse Dataset run with 10–15 queries, deterministic metrics | `eval/run_eval.py`, `eval/dataset.json` (12 cases); experiment link in §5; results in §6 |
| Documented failure-to-fix with before/after evidence | `eval/failure_case.md`; baseline vs final experiments/traces |
| Repo quality, README, `.env.example`, `requirements.txt` | This README, `.env.example`, `requirements.txt`, unit tests, modular `src/` |
| 5–10 min demo video | Placeholder at top + script in `docs/demo_video_script.md` (record + Drive link before submission) |
