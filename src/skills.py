"""Shared deterministic skill canonicalization and overlap scoring.

This module is the single source of truth used by:
- the custom FastMCP ``compute_skill_overlap`` tool,
- the evaluation dataset builder / evaluator, and
- unit tests.

No LLM is involved here, so every score is fully reproducible.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

# Canonical skill name -> accepted aliases (including the canonical name itself).
_ALIAS_GROUPS: dict[str, list[str]] = {
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "python": ["python", "py", "python3"],
    "postgresql": ["postgresql", "postgres", "psql"],
    "kubernetes": ["kubernetes", "k8s"],
    "power bi": ["power bi", "powerbi"],
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "rest apis": ["rest apis", "rest api", "restful apis", "restful api"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "ci/cd": ["ci/cd", "cicd", "ci cd"],
    "tailwind css": ["tailwind css", "tailwind", "tailwindcss"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "react": ["react", "react.js", "reactjs"],
    "vue.js": ["vue.js", "vuejs", "vue"],
    "node.js": ["node.js", "nodejs", "node js", "node"],
    "next.js": ["next.js", "nextjs", "next js"],
    "express.js": ["express.js", "expressjs", "express"],
    "spring boot": ["spring boot", "springboot"],
    "microservices": ["microservices", "microservice"],
    "a/b testing": ["a/b testing", "ab testing", "a b testing"],
    "data cleaning": ["data cleaning", "data cleansing"],
    "go": ["go", "golang"],
    "c#": ["c#", "csharp", "c sharp"],
    "c++": ["c++", "cpp"],
    ".net": [".net", "dotnet", "asp.net", "aspnet"],
    "sql": ["sql", "structured query language"],
    "nosql": ["nosql", "no sql"],
    "nlp": ["nlp", "natural language processing"],
    "llm": ["llm", "llms", "large language model", "large language models"],
    "slm": ["slm", "slms", "small language model", "small language models"],
    "rag": ["rag", "retrieval-augmented generation", "retrieval augmented generation"],
    "transformers": ["transformers", "transformer"],
    "diffusion models": [
        "diffusion models",
        "diffusion model",
        "diffusion",
        "stable diffusion",
        "stable diffusion xl",
        "stable diffusion xl (sdxl)",
        "sdxl",
    ],
    "fine-tuning": ["fine-tuning", "fine tuning", "lora", "lora fine-tuning"],
    "prompt engineering": ["prompt engineering", "prompting"],
    "vector databases": ["vector databases", "vector database", "vector search"],
    "github actions": ["github actions", "gh actions"],
}


def normalize_text(value: str) -> str:
    """Lowercase and normalize punctuation/spacing before alias lookup."""
    text = value.strip().lower()
    text = text.replace("&", " and ")
    # Preserve ".net" as "dotnet" before dots are converted to spaces.
    text = re.sub(r"(?<!\w)\.net\b", "dotnet", text)
    # Unify common separators so "scikit-learn", "scikit_learn", "Node.js" match.
    text = re.sub(r"[-_.]", " ", text)
    text = re.sub(r"[^a-z0-9/+# ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Normalize spacing around slashes so "A / B" and "A/B" are equal.
    text = re.sub(r"\s*/\s*", "/", text)
    return text


def _build_alias_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, variants in _ALIAS_GROUPS.items():
        for variant in [canonical, *variants]:
            lookup[normalize_text(variant)] = canonical
    return lookup


_ALIAS_LOOKUP = _build_alias_lookup()


def canonicalize_skill(value: str) -> str:
    """Return the canonical lowercase form of a single skill, or '' if blank."""
    if not isinstance(value, str):
        return ""
    normalized = normalize_text(value)
    if not normalized:
        return ""
    return _ALIAS_LOOKUP.get(normalized, normalized)


def normalize_skills(skills: Iterable[str]) -> list[str]:
    """Canonicalize, deduplicate, and sort a collection of skills."""
    if isinstance(skills, str):
        skills = [part for part in skills.split(",")]
    cleaned = {canonicalize_skill(skill) for skill in skills}
    cleaned.discard("")
    return sorted(cleaned)


def explain_canonicalization(skills: Iterable[str]) -> list[dict[str, Any]]:
    """Return raw -> canonical skill mappings, flagging alias normalizations."""
    if isinstance(skills, str):
        skills = [part for part in skills.split(",")]
    entries: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for raw in skills:
        if not isinstance(raw, str):
            continue
        raw_clean = raw.strip()
        canonical = canonicalize_skill(raw_clean)
        if not canonical:
            continue
        pair = (raw_clean, canonical)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        entries.append(
            {
                "raw": raw_clean,
                "canonical": canonical,
                "aliased": raw_clean.lower() != canonical,
            }
        )
    return entries


def compute_overlap(resume_skills: Iterable[str], jd_skills: Iterable[str]) -> dict[str, Any]:
    """Deterministically compare resume skills against JD skills.

    Matching is set-based on canonical skill names. Coverage is the percentage
    of normalized JD skills matched by the resume, rounded to 2 decimals.
    """
    normalized_resume = normalize_skills(resume_skills)
    normalized_jd = normalize_skills(jd_skills)

    resume_set = set(normalized_resume)
    jd_set = set(normalized_jd)

    matched = sorted(resume_set & jd_set)
    missing = sorted(jd_set - resume_set)
    extra = sorted(resume_set - jd_set)

    jd_count = len(jd_set)
    matched_count = len(matched)
    coverage_percent = round(100.0 * matched_count / jd_count, 2) if jd_count else 0.0

    return {
        "normalized_resume_skills": normalized_resume,
        "normalized_jd_skills": normalized_jd,
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_resume_skills": extra,
        "resume_skill_count": len(resume_set),
        "jd_skill_count": jd_count,
        "matched_count": matched_count,
        "missing_count": len(missing),
        "coverage_percent": coverage_percent,
        "empty_jd_skills": jd_count == 0,
    }
