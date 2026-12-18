"""Shared configuration: Ollama model setup, paths, and Langfuse handler."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR") or (REPO_ROOT / "data")).resolve()
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR") or (REPO_ROOT / "outputs")).resolve()
EVAL_DIR = REPO_ROOT / "eval"

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "3072"))
OLLAMA_SEED = int(os.getenv("OLLAMA_SEED", "42"))

LANGFUSE_PUBLIC_KEY = (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip()
LANGFUSE_SECRET_KEY = (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()
LANGFUSE_HOST = (os.getenv("LANGFUSE_HOST") or "").strip() or None

# Custom FastMCP server identity (stdio).
MCP_SERVER_MODULE = "src.agent.mcp_server"
FILESYSTEM_MCP_PACKAGE = "@modelcontextprotocol/server-filesystem"

# The agent is capped at <= 4 narrowly typed tools in total.
ALLOWED_MCP_TOOLS = (
    "list_directory",
    "read_text_file",
    "compute_skill_overlap",
    "save_prep_sheet",
)

_langfuse_client: Optional[Any] = None


def langfuse_enabled() -> bool:
    """True when Langfuse credentials are configured."""
    return bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)


def get_langfuse_client() -> Optional[Any]:
    """Return a singleton Langfuse client, or None if not configured."""
    global _langfuse_client
    if not langfuse_enabled():
        return None
    if _langfuse_client is None:
        from langfuse import Langfuse

        _langfuse_client = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
    return _langfuse_client


def get_langfuse_handler() -> Optional[Any]:
    """Return a Langfuse LangChain CallbackHandler, or None if unavailable."""
    if not langfuse_enabled():
        return None
    get_langfuse_client()  # ensure singleton registered with the SDK
    from langfuse.langchain import CallbackHandler

    return CallbackHandler(public_key=LANGFUSE_PUBLIC_KEY)


def flush_langfuse() -> None:
    """Flush buffered Langfuse events (important for short CLI/eval scripts)."""
    if _langfuse_client is not None:
        try:
            _langfuse_client.flush()
        except Exception:
            pass


def get_chat_model() -> Any:
    """Create the shared local 4B ChatOllama model (num_ctx=8192, temp=0)."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        num_ctx=NUM_CTX,
        num_predict=OLLAMA_NUM_PREDICT,
        temperature=0,
        seed=OLLAMA_SEED,
        reasoning=False,
        validate_model_on_init=False,
    )
