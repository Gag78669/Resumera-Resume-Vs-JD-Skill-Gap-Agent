"""Mirror the versioned local prompts in Langfuse Prompt Management.

Creates (new versions of) the three text prompts used by the agent and labels
them ``production`` so ``src/prompts.py`` compiles them at runtime. The local
templates in ``src/prompts.py`` remain the deterministic fallback.

Usage (from repo root):
    python scripts/upload_prompts.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import flush_langfuse, get_langfuse_client, langfuse_enabled  # noqa: E402
from src.prompts import (  # noqa: E402
    JD_EXTRACT_PROMPT,
    JD_EXTRACT_PROMPT_NAME,
    JD_PROSE_EXTRACT_PROMPT,
    JD_PROSE_EXTRACT_PROMPT_NAME,
    PROMPT_LABEL,
    PROMPT_VERSION,
    QUESTION_GEN_PROMPT,
    QUESTION_GEN_PROMPT_NAME,
    RESUME_EXTRACT_PROMPT,
    RESUME_EXTRACT_PROMPT_NAME,
)

PROMPTS: list[dict[str, Any]] = [
    {
        "name": RESUME_EXTRACT_PROMPT_NAME,
        "prompt": RESUME_EXTRACT_PROMPT,
        "tags": ["agent", "resume-jd", "extraction", "resume", f"local-{PROMPT_VERSION}"],
        "commit_message": "Resume skills extraction (exact strings from SKILLS section)",
        "config": {"temperature": 0, "num_ctx": 8192, "schema": "SkillExtraction"},
    },
    {
        "name": JD_EXTRACT_PROMPT_NAME,
        "prompt": JD_EXTRACT_PROMPT,
        "tags": ["agent", "resume-jd", "extraction", "jd", f"local-{PROMPT_VERSION}"],
        "commit_message": "JD skills extraction (Required Skills then Preferred Skills)",
        "config": {"temperature": 0, "num_ctx": 8192, "schema": "SkillExtraction"},
    },
    {
        "name": JD_PROSE_EXTRACT_PROMPT_NAME,
        "prompt": JD_PROSE_EXTRACT_PROMPT,
        "tags": ["agent", "resume-jd", "extraction", "jd-prose", f"local-{PROMPT_VERSION}"],
        "commit_message": "Atomic JD skills extraction for unstructured prose job descriptions",
        "config": {"temperature": 0, "num_ctx": 8192, "schema": "SkillExtraction"},
    },
    {
        "name": QUESTION_GEN_PROMPT_NAME,
        "prompt": QUESTION_GEN_PROMPT,
        "tags": ["agent", "resume-jd", "generation", "questions", f"local-{PROMPT_VERSION}"],
        "commit_message": "Gap-targeted interview questions, preparation guidance, study plan, and resume suggestions",
        "config": {"temperature": 0, "num_ctx": 8192, "schema": "InterviewPrepSheet"},
    },
]


def main() -> int:
    if not langfuse_enabled():
        print("LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not configured; nothing uploaded.")
        return 1

    client = get_langfuse_client()
    assert client is not None
    if not client.auth_check():
        print("Langfuse auth_check() failed; verify keys and LANGFUSE_HOST.")
        return 1

    for item in PROMPTS:
        created = client.create_prompt(
            name=item["name"],
            prompt=item["prompt"],
            labels=[PROMPT_LABEL],
            tags=item["tags"],
            type="text",
            config=item["config"],
            commit_message=item["commit_message"],
        )
        print(
            f"Uploaded {item['name']} -> version {getattr(created, 'version', '?')} "
            f"labels={getattr(created, 'labels', [PROMPT_LABEL])}"
        )

    flush_langfuse()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
