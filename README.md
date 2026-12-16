# Project 9 — Resume vs. JD Skill Gap & Interview Prep Agent

> **Demo video (5–10 min):** `TODO — paste the Google Drive link here (share: Anyone with the link – Viewer)`  
> Walkthrough script + recording checklist: [`docs/demo_video_script.md`](docs/demo_video_script.md)

## Submission declaration

| Field | Value |
|---|---|
| **Track** | Agent |
| **Project** | Project 9 — Resume vs. JD Skill Gap & Interview Prep Agent |
| **Orchestration pattern** | Sequential Plan-and-Execute, deterministic 3-node LangGraph (`extract_skills → score_gap → generate_questions`), `recursion_limit=6` |
| **Local 4B model** | Ollama **`qwen3:4b`** (`num_ctx=8192`, `temperature=0`, `seed=42`); any pulled 4B model can be selected with `OLLAMA_MODEL` (e.g. `gemma3:4b`) |
| **MCP servers** | Official Filesystem MCP server (stdio) + local FastMCP server (stdio) |
| **Active tools (capped at ≤ 4)** | `list_directory`, `read_text_file`, `compute_skill_overlap`, `save_prep_sheet` |
| **Observability** | Langfuse `CallbackHandler` traces (session_id, tags, metadata, tool spans, generations, latency, tokens), Langfuse Prompt Management, Langfuse Dataset experiment |

The agent takes one resume and one job description as input, reads them through the official
Filesystem MCP server, extracts the explicitly listed skills with a local 4B Ollama model,
computes an exact deterministic skill overlap, and generates a gap-targeted interview prep
sheet (questions + study plan + downloadable Markdown) which is saved to disk through a local
FastMCP tool. Every step is traced to Langfuse and the same pipeline is scored deterministically
on a 12-case Langfuse Dataset.

---

## 1. Problem and product

Candidates and career coaches compare resumes to job descriptions by hand: it is easy to
misread keyword coverage, miss real gaps, or practise generic questions instead of preparing
for the gaps. This agent automates the full loop:

1. **Read** a resume and JD from the sandboxed `data/` directory via the official Filesystem MCP server.
2. **Extract** explicitly listed skills with a local 4B Ollama model using Pydantic structured output.
3. **Score** coverage with deterministic alias-aware canonicalization (`Postgres → postgresql`, `JS → javascript`, `TS → typescript`, `K8s → kubernetes`, …).
4. **Prepare** targeted interview questions (every missing skill + matched-skill validation questions) and study plan.
5. **Save** a Markdown prep sheet under `outputs/<pair_id>_prep_sheet.md` and show it in Streamlit with a download button.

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
| `extract_skills` | Derives target role; renders versioned prompts; extracts skills from resume and JD via `SkillExtraction` structured output; validates every extracted skill literally appears in the source document (with one repair retry) | `qwen3:4b` | `list_directory`, `read_text_file` |
| `score_gap` | Validates tool payload as `OverlapResult`; stores matched/missing/extra skills, counts and coverage | No | `compute_skill_overlap` |
| `generate_questions` | Builds deterministic question target plan (all missing skills + up to 2 matched validation skills; zero-gap cases use 4 matched skills); generates `InterviewPrepSheet`; fixes deterministic fields + factual summary; renders Markdown; saves it | `qwen3:4b` | `save_prep_sheet` |

### Prompts and prompt versions

Local versioned prompts live in `src/prompts.py` and are mirrored into **Langfuse Prompt
Management** by `scripts/upload_prompts.py`:

- `resume-extract-skills`
- `jd-extract-skills`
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
gagan-agent-capstone/
├── README.md
├── .env.example                 # all config keys (copy to .env)
├── requirements.txt             # pinned dependencies
├── data/
│   ├── README.md                # provenance + de-identification caveats
│   ├── resumes/                 # 6 curated synthetic .txt resumes
│   ├── jds/                     # 6 curated synthetic .txt job descriptions
│   └── sample_queries.json      # 6 demo scenarios shown in Streamlit
├── src/
│   ├── config.py                # Ollama 4B config, Langfuse singleton + CallbackHandler, tool whitelist
│   ├── prompts.py               # versioned prompts (v2 active, v1 archived) + Langfuse fetch
│   ├── skills.py                # deterministic alias canonicalization + overlap math
│   ├── app.py                   # Streamlit UI + optional --cli mode
│   └── agent/
│       ├── mcp_server.py        # local FastMCP server (compute_skill_overlap, save_prep_sheet)
│       ├── mcp_client.py        # MultiServerMCPClient wiring, 4-tool cap
│       └── graph.py             # Pydantic schemas, 3-node LangGraph, grounding guardrail, run_pipeline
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
│   ├── test_grounding.py        # extraction source-grounding guardrail tests
│   ├── test_eval_scoring.py     # eval metric tests (catches wrong coverage, missing questions, etc.)
│   └── test_pipeline_helpers.py # question target plan + deterministic summary tests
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

Pick a sample scenario (try `demo_frontend_alias_match` to see aliases `JS`/`TS` canonicalized
with one real gap `Node.js`), click **Run pipeline**, then inspect the coverage metrics,
targeted questions, study plan, and downloadable Markdown prep sheet.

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
| **Final eval experiment (Langfuse Dataset, 12 cases)** | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=e75c0858d879cf85` |
| **Before-fix baseline experiment (12 cases)** | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=ab008446dfe41bc6` |
| **Final trace export (12 traces + tree text + scores)** | [`docs/langfuse_traces/fixed-after-fix/`](docs/langfuse_traces/fixed-after-fix/) |
| **Before-fix trace export (12 traces + tree text + scores)** | [`docs/langfuse_traces/baseline-before-fix/`](docs/langfuse_traces/baseline-before-fix/) |
| Final eval summary JSON | [`eval/results.json`](eval/results.json) |
| Langfuse Dataset (12 items) | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/datasets/cmxqd2uw100rgad0mxsubltey` |

Representative direct trace links (viewer needs access to the Langfuse project):

- **After fix — `case_02` (PyTorch fixed, full coverage):** `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/traces/6a3891f61a77ee799bcc03474919a970`
- **After fix — `case_04` (Node.js gap, 3 targeted questions + FastMCP save):** `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/traces/9bc1f11b35d87f7c15f9c2249970eada`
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
Final = active `v2` prompts + grounding guardrail + explicit question plan.
Final Langfuse-enabled numbers are in [`eval/results.json`](eval/results.json); the baseline is
archived in [`eval/runs/baseline-before-fix.json`](eval/runs/baseline-before-fix.json) and
[`eval/runs/baseline-v1.json`](eval/runs/baseline-v1.json) (offline copy).

| Metric | Baseline `v1` (before fix) | Final `v2` (after fix) |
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
python eval\run_eval.py --run-name fixed-after-fix --output eval\results.json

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
  Resume Dataset categories; see [`data/README.md`](data/README.md). Not scanned PDFs.
- Explicit `SKILLS` / `Required Skills` / `Preferred Skills` sections keep deterministic
  evaluation fair for a 4B local model; arbitrary free-form resumes may need broader parsing.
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
