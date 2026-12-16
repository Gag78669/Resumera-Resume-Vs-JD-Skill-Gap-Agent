# Langfuse Trace & Evaluation Proof

These artifacts were exported from the real Langfuse cloud project with
`scripts/export_langfuse_proof.py` after Langfuse-enabled evaluation runs of the pipeline
(local Ollama `qwen3:4b`, 12 dataset cases per run). Nothing here is fabricated or hand-edited:
each JSON was fetched from the Langfuse public API (`observations.get_many`, `scores.get_many`,
`experiments.list`, `experiments.list_items`) and converted from camelCase to snake_case for
readability. Langfuse Dataset: `resume-jd-skill-gap-eval`
(`https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/datasets/cmxqd2uw100rgad0mxsubltey`,
12 items).

## Runs

| Run directory | Purpose | Langfuse experiment | Export summary |
|---|---|---|---|
| [`baseline-before-fix/`](baseline-before-fix/) | Archived `v1` prompts + no grounding guardrail (before fix) | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=ab008446dfe41bc6` | [eval_summary.json](baseline-before-fix/eval_summary.json) |
| [`fixed-after-fix/`](fixed-after-fix/) | Active `v2` prompts + grounding guardrail + explicit question plan (after fix) | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=e75c0858d879cf85` | [eval_summary.json](fixed-after-fix/eval_summary.json) |

## Contents of each run directory

```text
<run>/
├── index.json            # run-level index: trace URLs, counts, latency, tokens, score count
├── eval_summary.json     # deterministic metric scores per case + summary
├── experiment.json       # Langfuse experiment metadata, run-level scores and items (with scores)
└── traces/
    ├── case_01.json      # full observation tree (id, parent, latency, tokens, model, inputs/outputs)
    ├── case_01_tree.txt  # human-readable indented tree with tool args/results + attached scores
    └── ... (all 12 cases)
```

## What the traces prove

Each exported trace contains:

- the experiment wrapper (`experiment-item-run` → `experiment-item-task`) and pipeline root
  `resume-jd-pipeline` (on direct runs the pipeline chain is the root);
- all three LangGraph node spans: `extract_skills`, `score_gap`, `generate_questions`;
- real MCP tool spans with arguments and outputs:
  `list_directory`, `read_text_file` (twice), `compute_skill_overlap`, `save_prep_sheet`;
- three `ChatOllama` generation spans (`qwen3:4b`) with prompt/completion/total token usage and
  latency, plus the deterministic Pydantic parser spans;
- trace `session_id`, tags (`agent`, `sequential`, `resume-jd`, `model:qwen3:4b`, `prompt:v2`,
  eval tags) and metadata (`pair_id`, `case_id`, `prompt_version`, `orchestration`, …);
- deterministic numeric scores attached to the trace (`coverage_exact_match = 1/0`, etc.) and
  the item evaluator observation.

The experiment-level `experiment.json` additionally records run-level mean scores and
`core_all_pass_rate` computed by the Langfuse run evaluator.

## Re-export

```powershell
python scripts\export_langfuse_proof.py --results eval\results.json --out-dir docs\langfuse_traces
python scripts\export_langfuse_proof.py --results eval\results_baseline_langfuse.json --out-dir docs\langfuse_traces
```
