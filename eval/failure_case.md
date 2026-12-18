# Failure Case — 4B Skill Extraction Slip and Fix

**Project 9: Resume vs. JD Skill Gap & Interview Prep Agent**  
Model: Ollama `qwen3:4b` (`num_ctx=8192`, `temperature=0`, `seed=42`)

## TL;DR

| | Baseline (before) | Final (after) |
|---|---|---|
| Prompt variant / guardrail | archived `v1`, no grounding guardrail | active `v2` + `validate_extracted_skills` (grounding + completeness) + `validate_prep_sheet` + one repair retry |
| `case_02` coverage | **91.67%** (11/12; expected **100%**) | **100.0%** (12/12) |
| `case_02` extracted JD skill | `"PyT:orch"` → canonical `"pyt orch"` | `"PyTorch"` → canonical `"pytorch"` |
| Coverage exact-match cases | 11/12 (91.67%) | **12/12 (100%)** |
| Core all-pass cases | 9/12 (75.00%) | **12/12 (100%)** |
| Langfuse experiment | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=ab008446dfe41bc6` | `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=dc3e46ba9082cce1` |
| Exported proof | [`docs/langfuse_traces/baseline-before-fix/`](../docs/langfuse_traces/baseline-before-fix/) | [`docs/langfuse_traces/final-v2/`](../docs/langfuse_traces/final-v2/) |

---

## 1. What failed

The baseline run (`run_name=baseline-before-fix` with `RESUME_JD_PROMPT_VARIANT=v1`; archived
offline copy in `eval/runs/baseline-v1.json`) passed Pydantic schema validation on all 12
cases but failed exact deterministic scoring on 3 cases:

- **`case_02` — ML Engineer resume vs. ML Engineer JD (expected 100.0%)**
  - Extracted JD skills from the model:
    `["Python", "PyT:orch", "TensorFlow", "scikit-learn", "Machine Learning", "Deep Learning", "MLOps", "SQL", "Docker", "Kubernetes", "AWS", "Git"]`
  - Canonical JD list contained `"pyt orch"` instead of `"pytorch"`.
  - `matched_count` became 11/12 → coverage **91.67%** instead of **100.0%**.
  - Because the malformed skill was absent from the resume, it appeared as both a false
    missing JD skill (`"pyt orch"`) and a false extra resume skill (`"pytorch"`).
  - Failed metrics: `coverage_exact_match`, `matched_skills_exact_match`,
    `missing_skills_exact_match`, `extra_skills_exact_match`, `skill_counts_exact_match`,
    `extraction_exact_match`, `full_overlap_exact_match`.

- **`case_07` (data analyst resume vs. ML JD, expected 25.0%)** — coverage happened to stay
  25.0%, but `missing_skills` contained `"pyt orch"` instead of `"pytorch"`, so
  `missing_skills_exact_match`, `extraction_exact_match`, `full_overlap_exact_match` failed,
  and `gap_targeted_questions` failed because no question targeted `"pytorch"`.

- **`case_12` (Java resume vs. ML JD, expected 25.0%)** — same malformed missing skill
  (`"pyt orch"`), failing `missing_skills_exact_match`, `extraction_exact_match`,
  `full_overlap_exact_match`, and `gap_targeted_questions`.

Secondary quality weakness observed in the baseline question prompt: on partial-gap cases the
4B model generated only **one** question (for the missing skill) and skipped the requested
matched-skill validation questions (e.g. `case_04` produced only a `node.js` question). The
structural `gap_targeted_questions` metric still passed those cases because every *missing*
skill was targeted, but the prep sheet was thinner than promised.

Example failing trace: `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/traces/bdcdc142e3688e049026a8a5bfc4b96a` (exported tree:
`docs/langfuse_traces/baseline-before-fix/traces/case_02_tree.txt`).

## 2. Root cause

1. **4B generation slip:** When copying the short bullet `- PyTorch` from JD 2, the 4B model
   inserted a colon and split the word into `"PyT:orch"`. With temperature 0 and a fixed seed
   this was reproducible.
2. **Canonicalization is deterministic but not clairvoyant:** `src/skills.py` lowercases and
   strips punctuation, turning `"PyT:orch"` into `"pyt orch"`. Since that is not an accepted
   alias of `"pytorch"`, it propagated as a separate skill and corrupted the deterministic
   overlap result.
3. **No source-grounding check:** `SkillExtraction` is `list[str]`; Pydantic only validated the
   type. Nothing checked that every extracted skill actually appeared in the document, so the
   typo was accepted on the first attempt and never retried.
4. **Loose question plan:** The baseline question prompt asked in prose for "1–2 validation
   questions for matched skills", which the 4B model ignored when gaps existed. There was no
   explicit per-question target list.

## 3. Reproducing the failure

The archived baseline is kept in `src/prompts.py` (`LEGACY_V1_*`) and selecting variant `v1`
also disables the grounding guardrail, recreating the original before-fix pipeline:

```powershell
# One failing case with Langfuse tracing
$env:RESUME_JD_PROMPT_VARIANT="v1"
python eval\run_eval.py --case case_02 --run-name baseline-repro `
  --output eval\results_baseline_repro.json
Remove-Item Env:\RESUME_JD_PROMPT_VARIANT
```

The full 12-case baseline run is archived in `eval/runs/baseline-before-fix.json` and
`eval/results_baseline_langfuse.json`.

## 4. Fix implemented

All changes are generic (no case IDs, expected values, or answers are hard-coded):

1. **Source-grounding and completeness guardrail (`src/agent/graph.py::validate_extracted_skills`)**  
   After structured output, every extracted skill must appear **literally** (case/whitespace
   normalized) in the source resume or JD text (`validate_grounded_skills`), and explicit
   `SKILLS` / `Required Skills` / `Preferred Skills` section items are checked against the
   extraction (`find_missing_section_skills`) so neither typos (`"PyT:orch"`, `"scikit-"`) nor
   silent omissions pass through. On rejection, `_structured_llm_call` makes **exactly one
   repair attempt** with the validation error in the prompt. Tests: `tests/test_grounding.py`
   (7 tests).
2. **Concise `v2` extraction prompts (`src/prompts.py`)**  
   The resume prompt copies skills from the `SKILLS` section in order; the JD prompt copies
   `Required Skills` followed by `Preferred Skills` exactly as written, preserving spelling and
   punctuation. Prompts are mirrored in Langfuse Prompt Management (`production` label) with
   local fallback.
3. **Explicit `(MISSING)` vs `(MATCHED)` question target plan & framing guardrail (`_format_question_targets`, `validate_prep_sheet`)**  
   For gap cases: all missing skills first, then up to 2 matched skills as validation
   questions. For zero-gap cases: 4 matched skills. Numbered targets are explicitly tagged
   `(MISSING ...)` or `(MATCHED ...)` so the 4B model does not ask past-experience questions
   for skills the candidate lacks (verified on `case_10` zero-overlap). `validate_prep_sheet`
   verifies target coverage and rejects past-experience phrasing on missing skills with one
   repair retry. Tests: `tests/test_pipeline_helpers.py` (9 tests).
4. **Deterministic summary (`_build_summary`)**  
   The factual two-sentence coverage/gap summary is derived from `OverlapResult` so coverage
   numbers and missing-skill names cannot be garbled by the 4B model.

The LLM still performs extraction and question wording; deterministic code only validates,
plans, and computes state.

## 5. After-fix evidence

Fixed run: `run_name=final-v2` (active `v2` prompts fetched from Langfuse Prompt
Management + grounding/completeness guardrail + explicit `(MISSING)`/`(MATCHED)` question plan
+ `validate_prep_sheet`). Results: `eval/results.json` (exported trace proof under
`docs/langfuse_traces/final-v2/`).

| Metric | Baseline `v1` | Final `v2` |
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
| **Core all-pass** | **9/12 (75.00%)** | **12/12 (100%)** |

- **`case_02` before:** JD skills included `PyT:orch` → `pyt orch`; coverage 91.67%; 7 failed metrics.  
  **`case_02` after:** JD skills include `PyTorch` → `pytorch`; coverage 100.0%; all 10 metrics pass.
- **`case_07` / `case_12` after:** missing lists contain `"pytorch"` and every missing skill has a targeted question.
- **`case_04` after:** 3 questions (`node.js` gap + `css` and `git` validation) instead of only 1 gap question.
- Langfuse Dataset experiment links (same dataset `resume-jd-skill-gap-eval`, 12 items, deterministic evaluators):
  - Before: `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=ab008446dfe41bc6`
  - After: `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/experiments/results?baseline=dc3e46ba9082cce1`
- Example fixed trace: `https://cloud.langfuse.com/project/cmxqcoiqx00imad0jet3mo1pr/traces/46cdde0ea0a8480febe1dfba8ee3e8d3` (exported tree: `docs/langfuse_traces/final-v2/traces/case_02_tree.txt`).

## 6. Why this is a genuine fix, not metric gaming

- The guardrail does not know ground truth; it only checks that extracted strings exist in the
  input document and retries once with feedback. The model still has to read and copy skills.
- Ground truth in `eval/dataset.json` is built by `eval/build_dataset.py` from the public
  datasets using `src/skills.py::compute_overlap`; evaluator metrics remain exact-match against
  that independent expected output. No expected values or case IDs appear in production code.
- The same generic guardrail catches other extraction corruptions covered by unit tests
  (hallucinated punctuation, truncated tokens, duplicates, empty extractions), not just
  `PyT:orch`.
- The deterministic question plan is generic (missing + matched targets) and fixes the thin
  question sheets across all gap cases.

## 7. Residual limitations / next steps

- Completeness verification targets explicit `SKILLS` / `Required Skills` / `Preferred Skills`
  sections; completely free-form prose resumes fall back to literal source grounding only.
- When a repair retry is consumed, latency increases (one extra 4B generation call). The final
  run averaged ~25.6s per case (`306.8s` total across 12 cases); per-trace latencies are recorded
  in the Langfuse exports.
- Interview question quality is evaluated structurally (target coverage, non-empty fields,
  saved sheet) plus the runtime missing-skill framing check, not with an LLM judge, per the
  capstone constraints. Human review of the demo scenarios confirms the questions and study
  plan are relevant and specific.
