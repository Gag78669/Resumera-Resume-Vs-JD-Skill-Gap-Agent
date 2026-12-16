# Sample Data — Resume vs. JD Skill Gap & Interview Prep Agent

This folder contains **curated, de-identified sample resumes and job descriptions** created for the capstone demo and deterministic evaluation.

- Format and role categories are modelled on the public **Kaggle Resume Dataset** (`snehaanbhawal/resume-dataset`) — e.g., Data Science, Python Developer, Java Developer, Information Technology, and Web Designing categories.
- All names, emails, phone numbers, companies, and education entries in this folder are **synthetic placeholders** (`example.com`, `Example University`). Do not treat them as real people or real employers.
- Each resume has an explicit `SKILLS` section and each JD has explicit `Required Skills` / `Preferred Skills` sections. This intentionally keeps the "exact deterministic overlap score match" evaluation fair for a 4B local model.
- Several JDs use deliberate aliases (`Postgres`, `K8s`, `JS`, `TS`) to exercise deterministic skill canonicalization.

## Files

- `resumes/` — 6 sample resumes (`.txt`, readable directly by the official Filesystem MCP server)
- `jds/` — 6 sample job descriptions (`.txt`)
- `sample_queries.json` — sample runs shown in the Streamlit demo

## Replacing with real Kaggle data

If you export rows from the Kaggle Resume Dataset, save each resume as a `.txt` file under `data/resumes/`, add matching JDs under `data/jds/`, and update `eval/dataset.json` accordingly. Never commit real personal data.
