"""Versioned prompts for the Resume vs. JD Skill Gap & Interview Prep Agent.

Active prompts are ``v2`` (concise extraction instructions that avoid the 4B
model's typo/skip failure documented in ``eval/failure_case.md``). They are
mirrored in Langfuse Prompt Management under the names below. At runtime the
app tries to fetch the ``production`` label from Langfuse first and falls back
to the local v2 templates so the repo remains reproducible offline.

The original ``v1`` extraction prompts are kept as ``LEGACY_V1_*`` constants so
the baseline failure can be reproduced on demand with::

    RESUME_JD_PROMPT_VARIANT=v1 python eval/run_eval.py --run-name baseline-repro

Usage (from repo root):
    python scripts/upload_prompts.py
"""

from __future__ import annotations

import os
import re
from typing import Any

from src.config import get_langfuse_client, langfuse_enabled

PROMPT_VERSION = "v2"
SUPPORTED_PROMPT_VARIANTS = ("v1", "v2")
PROMPT_LABEL = os.getenv("LANGFUSE_PROMPT_LABEL", "production")

RESUME_EXTRACT_PROMPT_NAME = "resume-extract-skills"
JD_EXTRACT_PROMPT_NAME = "jd-extract-skills"
QUESTION_GEN_PROMPT_NAME = "generate-interview-questions"

# Templates use {{variable}} placeholders so the exact same text can be stored
# in and compiled by Langfuse Prompt Management.
RESUME_EXTRACT_PROMPT = """Read the SKILLS section of the RESUME below and copy every listed skill exactly as written.

- Keep the same spelling, capitalization, and punctuation for each skill.
- Keep the same order.
- Do not add, remove, or rename skills.

RESUME:
{{resume_text}}"""

JD_EXTRACT_PROMPT = """Copy the skill names listed under the "Required Skills" and "Preferred Skills" sections of the JOB DESCRIPTION below.
Output each skill exactly as written, in order, without the leading "- ". Do not change spelling or add punctuation.

JOB DESCRIPTION:
{{jd_text}}"""

QUESTION_GEN_PROMPT = """You are an interview preparation coach.
Create a focused, practical interview prep sheet for the target role below.

Target role: {{target_role}}
Matched skills: {{matched_skills}}
Missing skills: {{missing_skills}}
Skill coverage: {{coverage_percent}}% ({{matched_count}} of {{jd_count}} JD skills matched)

Write exactly {{question_count}} interview questions, one for each target skill in this list, in this order: {{question_targets}}
Standard:
- The "skill" field of each question must equal the target skill it covers (lowercase as listed).
- For a missing skill, ask how the candidate would apply or learn it on the job.
- For a matched skill, ask for a concrete example that validates real experience.
- Make each question practical and specific to the target role; keep "question", "why_it_matters", and "follow_up" to one concise sentence each.
- Output every question in the target list in order; do not skip any.
- Copy target_role, matched_skills, missing_skills, and coverage_percent exactly as given above.
- Provide a study_plan with 3 concise, actionable items focused on the missing skills (or deepening matched skills if none are missing).
- Do not invent skills, experience, or personal details about the candidate."""

# ---------------------------------------------------------------------------
# Archived v1 prompts (baseline). Used only when RESUME_JD_PROMPT_VARIANT=v1
# to reproduce the documented failure in eval/failure_case.md.
# ---------------------------------------------------------------------------
LEGACY_V1_RESUME_EXTRACT_PROMPT = """You are a precise resume parser.
Extract the candidate's skills from the RESUME below.

Rules:
- Return ONLY the concrete technical/professional skills explicitly listed in the SKILLS section.
- Copy each skill name exactly as written (for example "Postgres", "JS", "scikit-learn"). Do not translate, expand, merge, or infer aliases.
- Ignore the summary, job titles, company names, degrees, dates, and soft skills.
- Return every listed skill exactly once, in the same order as written.
- Keep each skill as a short string (1-4 words).
- Do not add commentary or skills that are not in the document.

RESUME:
{{resume_text}}"""

LEGACY_V1_JD_EXTRACT_PROMPT = """You are a precise job-description parser.
Extract the skills required or preferred by the JOB DESCRIPTION below.

Rules:
- Read ONLY the "Required Skills" and "Preferred Skills" sections.
- Copy each skill name exactly as written (for example "Postgres", "K8s", "JS"). Do not translate, expand, merge, or infer aliases.
- Ignore the job title, company, location, about text, and responsibilities.
- Return every listed skill exactly once: Required Skills first, then Preferred Skills.
- Keep each skill as a short string (1-4 words).
- Do not add commentary or skills that are not listed in those two sections.

JOB DESCRIPTION:
{{jd_text}}"""

LEGACY_V1_QUESTION_GEN_PROMPT = """You are an interview preparation coach.
Create a focused, practical interview prep sheet for the target role below.

Target role: {{target_role}}
Matched skills: {{matched_skills}}
Missing skills: {{missing_skills}}
Skill coverage: {{coverage_percent}}% ({{matched_count}} of {{jd_count}} JD skills matched)

Rules:
- Generate targeted interview questions:
  * For EACH missing skill, include at least one question whose "skill" field is that exact missing skill name (lowercase as listed).
  * Also include 1-2 validation questions for matched skills.
  * If there are no missing skills, generate 4 questions on matched skills.
- Each question must be concrete and practical, and test understanding relevant to the target role.
- Keep every text field concise: one sentence for "question", "why_it_matters", and "follow_up".
- In the output, copy the matched skills, missing skills, target role, and coverage percent exactly as given above.
- Provide a study_plan with 3 concise, actionable items focused on the missing skills (or deepening matched skills if none are missing).
- Do not invent skills, experience, or personal details about the candidate."""

LEGACY_V1_PROMPTS: dict[str, str] = {
    RESUME_EXTRACT_PROMPT_NAME: LEGACY_V1_RESUME_EXTRACT_PROMPT,
    JD_EXTRACT_PROMPT_NAME: LEGACY_V1_JD_EXTRACT_PROMPT,
    QUESTION_GEN_PROMPT_NAME: LEGACY_V1_QUESTION_GEN_PROMPT,
}


def active_prompt_variant() -> str:
    """Return the prompt variant selected via RESUME_JD_PROMPT_VARIANT (default v2)."""
    raw = (os.getenv("RESUME_JD_PROMPT_VARIANT") or PROMPT_VERSION).strip().lower()
    return raw if raw in SUPPORTED_PROMPT_VARIANTS else PROMPT_VERSION


def _render_local(template: str, variables: dict[str, Any]) -> str:
    rendered = template
    for key, value in variables.items():
        rendered = rendered.replace("{{" + key + "}}", str(value))
    return rendered


def render_prompt(name: str, local_template: str, **variables: Any) -> tuple[str, str]:
    """Render a prompt from Langfuse Prompt Management with local fallback.

    Returns ``(compiled_prompt_text, prompt_version)``.

    When ``RESUME_JD_PROMPT_VARIANT=v1`` is set, the archived local v1
    extraction prompts are used directly (bypassing Langfuse Prompt
    Management) so the baseline failure can be reproduced deterministically.
    """
    variant = active_prompt_variant()
    if variant == "v1":
        template = LEGACY_V1_PROMPTS.get(name, local_template)
        return _render_local(template, variables), "local-v1"

    if langfuse_enabled() and os.getenv("LANGFUSE_PROMPTS_ENABLED", "true").lower() == "true":
        try:
            client = get_langfuse_client()
            if client is not None:
                prompt = client.get_prompt(
                    name,
                    label=PROMPT_LABEL,
                    fallback=local_template,
                    fetch_timeout_seconds=3,
                )
                compiled = prompt.compile(**variables)
                version = getattr(prompt, "version", None)
                label = f"langfuse-v{version}" if version is not None else f"langfuse-{PROMPT_VERSION}"
                return str(compiled), label
        except Exception:
            # Offline / prompt-not-found fallback keeps the pipeline reproducible.
            pass
    return _render_local(local_template, variables), f"local-{PROMPT_VERSION}"


def extract_placeholders(template: str) -> list[str]:
    return sorted(set(re.findall(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}", template)))
