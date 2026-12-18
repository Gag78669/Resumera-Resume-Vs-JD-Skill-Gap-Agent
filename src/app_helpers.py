"""UI-independent helpers for the Streamlit demo and CLI."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

from urllib.parse import urlparse

from src.config import DATA_DIR
from src.jd_fetcher import fetch_jd_from_url
from src.skills import canonicalize_skill, explain_canonicalization

_PAIR_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_PDF_INVISIBLE_RE = re.compile(r"[\u00ad\u200b\ufeff]")
_PDF_UNICODE_HYPHENS_RE = re.compile(r"[\u2010\u2011\u2012]")
_PDF_HYPHEN_WRAP_RE = re.compile(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)")


def _clean_pdf_text(text: str) -> str:
    """Clean common PDF text extraction artifacts while preserving section structure."""
    cleaned = _PDF_INVISIBLE_RE.sub("", text).replace("\u00a0", " ")
    cleaned = _PDF_UNICODE_HYPHENS_RE.sub("-", cleaned)
    return _PDF_HYPHEN_WRAP_RE.sub("-", cleaned)


def sanitize_pair_id(value: str) -> str:
    """Sanitize a pair identifier to match save_prep_sheet's filename contract."""
    cleaned = _PAIR_ID_RE.sub("_", value.strip())[:64].strip("_")
    return cleaned or "custom_pair"


def fetch_jd_link(url: str) -> dict[str, str]:
    """Fetch a public JD URL and return normalized text + metadata for the UI."""
    fetched = fetch_jd_from_url(url)
    domain = (urlparse(fetched.final_url).hostname or "").replace("www.", "")
    return {
        "url": fetched.url,
        "final_url": fetched.final_url,
        "title": fetched.title,
        "company": fetched.company,
        "location": fetched.location,
        "text": fetched.text,
        "source_type": fetched.source_type,
        "domain": domain,
    }


def suggest_pair_id(resume_name: str = "", target_role: str = "", fallback: str = "custom_pair") -> str:
    """Build a readable, safe default pair_id from uploaded filename and target role."""
    parts: list[str] = []
    if resume_name:
        parts.append(Path(resume_name).stem)
    if target_role:
        parts.append(target_role)
    if not parts:
        return sanitize_pair_id(fallback)
    return sanitize_pair_id("_vs_".join(parts))


def readiness_tier(coverage_percent: float, missing_count: int, jd_skill_count: int) -> tuple[str, str]:
    """Return a human-friendly readiness badge label and color from deterministic coverage."""
    if jd_skill_count <= 0:
        return "Needs JD skills", "gray"
    if missing_count == 0 or coverage_percent >= 85.0:
        return "Strong match", "green"
    if coverage_percent >= 60.0:
        return "Good fit — targeted prep", "blue"
    if coverage_percent >= 35.0:
        return "Partial fit — bridge priority gaps", "orange"
    return "Early stretch — foundational prep needed", "red"


def load_samples(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Load curated sample scenarios from data/sample_queries.json."""
    path = data_dir / "sample_queries.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def list_relative_files(subdir: str, data_dir: Path = DATA_DIR) -> list[str]:
    """List curated .txt files under a subdirectory relative to data_dir."""
    base = data_dir / subdir
    if not base.exists():
        return []
    return sorted(p.relative_to(data_dir).as_posix() for p in base.glob("*.txt"))


def read_data_preview(relative_path: str, data_dir: Path = DATA_DIR) -> str:
    """Safely read text content from inside data_dir for UI preview."""
    if not relative_path:
        return ""
    resolved_root = data_dir.resolve()
    candidate = (resolved_root / relative_path).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError:
        return ""
    if not candidate.is_file():
        return ""
    return candidate.read_text(encoding="utf-8")


def extract_uploaded_text(filename: str, raw_bytes: bytes) -> str:
    """Extract UTF-8 text from an uploaded .txt/.md or text-based .pdf file."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [(_clean_pdf_text(page.extract_text() or "")).strip() for page in reader.pages]
        text = "\n\n".join(page for page in pages if page).strip()
        if not text:
            raise ValueError(
                f"Could not extract selectable text from '{filename}'. "
                "Scanned image PDFs are not supported without OCR."
            )
        return text

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = raw_bytes.decode(encoding).strip()
            if text:
                return text
            break
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Uploaded file '{filename}' is empty or not readable text.")


def stage_custom_pair(
    *,
    resume_text: str,
    jd_text: str,
    pair_id: str,
    data_dir: Path = DATA_DIR,
) -> tuple[str, str]:
    """Write custom UI inputs inside data/custom/ so Filesystem MCP reads them."""
    clean_resume = resume_text.strip()
    clean_jd = jd_text.strip()
    if not clean_resume or not clean_jd:
        raise ValueError("Both resume text and job description text are required.")

    safe_id = sanitize_pair_id(pair_id)
    custom_dir = data_dir / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)

    resume_path = custom_dir / f"{safe_id}_resume.txt"
    jd_path = custom_dir / f"{safe_id}_jd.txt"
    resume_path.write_text(clean_resume + "\n", encoding="utf-8")
    jd_path.write_text(clean_jd + "\n", encoding="utf-8")
    return f"custom/{safe_id}_resume.txt", f"custom/{safe_id}_jd.txt"


def build_skill_matrix(
    overlap: dict[str, Any],
    resume_skills: list[str],
    jd_skills: list[str],
) -> list[dict[str, str]]:
    """Build a unified skill-by-skill comparison table for display."""
    resume_by_canon: dict[str, list[str]] = {}
    for raw in resume_skills:
        canon = canonicalize_skill(raw)
        if canon:
            resume_by_canon.setdefault(canon, []).append(raw.strip())

    jd_by_canon: dict[str, list[str]] = {}
    for raw in jd_skills:
        canon = canonicalize_skill(raw)
        if canon:
            jd_by_canon.setdefault(canon, []).append(raw.strip())

    rows: list[dict[str, str]] = []
    for status, key in (
        ("Missing", "missing_skills"),
        ("Matched", "matched_skills"),
        ("Extra", "extra_resume_skills"),
    ):
        for skill in overlap.get(key) or []:
            rows.append(
                {
                    "Skill": skill,
                    "Status": status,
                    "Resume raw": ", ".join(resume_by_canon.get(skill, [])) or "—",
                    "JD raw": ", ".join(jd_by_canon.get(skill, [])) or "—",
                }
            )
    return rows


def build_alias_rows(resume_skills: list[str], jd_skills: list[str]) -> list[dict[str, str]]:
    """List raw skills whose names differed from their canonical form."""
    rows: list[dict[str, str]] = []
    for source, items in (("Resume", resume_skills), ("JD", jd_skills)):
        for entry in explain_canonicalization(items):
            if entry["aliased"]:
                rows.append(
                    {
                        "Source": source,
                        "Extracted": str(entry["raw"]),
                        "Canonical": str(entry["canonical"]),
                    }
                )
    return rows
