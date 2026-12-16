"""Custom local FastMCP server (stdio transport).

Exposes exactly two narrowly typed tools:
1. compute_skill_overlap(resume_skills, jd_skills) -> deterministic overlap dict
2. save_prep_sheet(pair_id, markdown_content) -> writes outputs/<pair_id>_prep_sheet.md

Run standalone (usually launched automatically by src/agent/mcp_client.py):
    python -m src.agent.mcp_server
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from src.config import OUTPUT_DIR, REPO_ROOT
from src.skills import compute_overlap

# stdio MCP servers must never print to stdout; log only to stderr.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("resume_jd_mcp")

mcp = FastMCP(
    "resume-jd-tools",
    instructions=(
        "Deterministic tools for the Resume vs. JD Skill Gap agent: "
        "compute canonical skill overlap and save interview prep sheets."
    ),
)

_PAIR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@mcp.tool
def compute_skill_overlap(resume_skills: list[str], jd_skills: list[str]) -> dict[str, Any]:
    """Compute deterministic skill overlap between resume skills and JD skills.

    Canonicalizes aliases (e.g., JS -> javascript, Postgres -> postgresql),
    deduplicates, and returns matched/missing/extra skills plus coverage percent.
    """
    logger.info(
        "compute_skill_overlap called (resume=%d items, jd=%d items)",
        len(resume_skills),
        len(jd_skills),
    )
    return compute_overlap(resume_skills, jd_skills)


@mcp.tool
def save_prep_sheet(pair_id: str, markdown_content: str) -> dict[str, Any]:
    """Save an interview prep sheet as outputs/<pair_id>_prep_sheet.md."""
    if not isinstance(pair_id, str) or not _PAIR_ID_RE.match(pair_id):
        raise ValueError(
            "pair_id must match ^[A-Za-z0-9_-]{1,64}$ (letters, digits, underscore, hyphen)."
        )
    if not isinstance(markdown_content, str) or not markdown_content.strip():
        raise ValueError("markdown_content must be a non-empty string.")

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{pair_id}_prep_sheet.md"
    target.write_text(markdown_content, encoding="utf-8")

    try:
        display_path = str(target.resolve().relative_to(REPO_ROOT))
    except ValueError:
        display_path = str(target.resolve())

    logger.info("save_prep_sheet wrote %s (%d bytes)", display_path, len(markdown_content.encode("utf-8")))
    return {
        "saved": True,
        "path": display_path,
        "absolute_path": str(target.resolve()),
        "bytes_written": len(markdown_content.encode("utf-8")),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
