"""Export Langfuse trace + eval proof artifacts for a completed eval run.

Reads ``eval/results.json`` (produced by ``eval/run_eval.py`` with Langfuse
enabled), pulls each case's trace observations/scores and the experiment
summary from the Langfuse public API, and writes JSON + readable trace trees
under ``docs/langfuse_traces/<run_name>/``.

Usage (from repo root):
    python scripts/export_langfuse_proof.py --results eval/results.json
    python scripts/export_langfuse_proof.py --results eval/runs/fixed-v2.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import flush_langfuse, get_langfuse_client, langfuse_enabled  # noqa: E402

MAX_IO_CHARS = 4000


def _snake_key(key: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower()


def _snake_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {_snake_key(str(k)): _snake_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_snake_keys(v) for v in obj]
    return obj


def _plain(obj: Any) -> Any:
    """Recursively convert SDK models / datetimes to snake_case JSON types."""
    if hasattr(obj, "model_dump"):
        return _snake_keys(obj.model_dump(mode="json"))
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_plain(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def _preview(value: Any, limit: int = MAX_IO_CHARS) -> Any:
    """Trim very large strings/objects while keeping the essential content."""
    if value is None:
        return None
    plain = _plain(value)
    if isinstance(plain, str):
        stripped = plain.strip()
        if stripped[:1] in ("{", "["):
            try:
                decoded = json.loads(stripped)
            except (ValueError, TypeError):
                decoded = None
            if decoded is not None:
                plain = decoded
        else:
            if len(plain) <= limit:
                return plain
            return plain[:limit] + f"\n... [truncated {len(plain) - limit} chars]"
    serialized = json.dumps(plain, ensure_ascii=False)
    if len(serialized) <= limit:
        return plain
    return serialized[:limit] + f" ... [truncated {len(serialized) - limit} chars]"


OBSERVATION_FIELDS = (
    "core,basic,time,io,metadata,model,usage,prompt,metrics,trace_context"
)


def _fetch_observations(client: Any, trace_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor: Optional[str] = None
    for _ in range(20):
        kwargs: dict[str, Any] = {
            "trace_id": trace_id,
            "limit": 100,
            "fields": OBSERVATION_FIELDS,
        }
        if cursor:
            kwargs["cursor"] = cursor
        response = _plain(client.api.observations.get_many(**kwargs))
        rows.extend(response.get("data") or [])
        cursor = (response.get("meta") or {}).get("cursor")
        if not cursor:
            break
    return rows


def _fetch_scores(client: Any, trace_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor: Optional[str] = None
    for _ in range(20):
        kwargs: dict[str, Any] = {"trace_id": trace_id, "limit": 100}
        if cursor:
            kwargs["cursor"] = cursor
        response = _plain(client.api.scores.get_many(**kwargs))
        rows.extend(response.get("data") or [])
        cursor = (response.get("meta") or {}).get("cursor")
        if not cursor:
            break
    return rows


def _usage_tokens(usage_details: Any) -> dict[str, int]:
    usage = usage_details if isinstance(usage_details, dict) else {}
    input_tokens = usage.get("input", usage.get("input_tokens"))
    output_tokens = usage.get("output", usage.get("output_tokens"))
    total_tokens = usage.get("total", usage.get("total_tokens"))
    if total_tokens is None and (input_tokens is not None or output_tokens is not None):
        total_tokens = int(input_tokens or 0) + int(output_tokens or 0)
    return {
        "input": int(input_tokens) if input_tokens is not None else 0,
        "output": int(output_tokens) if output_tokens is not None else 0,
        "total": int(total_tokens) if total_tokens is not None else 0,
    }


def _latency_seconds(node: dict[str, Any]) -> float:
    latency = node.get("latency")
    if isinstance(latency, (int, float)):
        return round(float(latency), 3)
    start = node.get("start_time")
    end = node.get("end_time")
    if start and end:
        try:
            s = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
            e = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
            return round((e - s).total_seconds(), 3)
        except ValueError:
            return 0.0
    return 0.0


def _node_summary(node: dict[str, Any]) -> dict[str, Any]:
    tokens = _usage_tokens(node.get("usage_details"))
    return {
        "id": node.get("id"),
        "parent_observation_id": node.get("parent_observation_id"),
        "name": node.get("name"),
        "type": node.get("type"),
        "level": node.get("level"),
        "session_id": node.get("session_id"),
        "tags": node.get("tags"),
        "trace_name": node.get("trace_name"),
        "start_time": node.get("start_time"),
        "end_time": node.get("end_time"),
        "latency_s": _latency_seconds(node),
        "model": node.get("model"),
        "prompt_name": node.get("prompt_name"),
        "prompt_version": node.get("prompt_version"),
        "tokens": tokens,
        "usage_details": node.get("usage_details"),
        "cost_details": node.get("cost_details"),
        "total_cost": node.get("total_cost"),
        "metadata": node.get("metadata"),
        "status_message": node.get("status_message"),
        "input": _preview(node.get("input")),
        "output": _preview(node.get("output")),
    }


def build_trace_export(
    *,
    case_row: dict[str, Any],
    observations: list[dict[str, Any]],
    scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a compact, readable trace export (tree + totals + scores)."""
    nodes = [_node_summary(obs) for obs in observations]
    nodes.sort(key=lambda n: str(n.get("start_time") or ""))
    by_id = {n["id"]: n for n in nodes if n.get("id")}

    children: dict[Optional[str], list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        parent = node.get("parent_observation_id")
        children[parent if parent in by_id else None].append(node)

    tokens_total = {"input": 0, "output": 0, "total": 0}
    cost_total = 0.0
    for node in nodes:
        for key in tokens_total:
            tokens_total[key] += int((node.get("tokens") or {}).get(key) or 0)
        cost = node.get("total_cost")
        if isinstance(cost, (int, float)):
            cost_total += float(cost)

    start_values = [str(n["start_time"]) for n in nodes if n.get("start_time")]
    end_values = [str(n["end_time"]) for n in nodes if n.get("end_time")]
    root = (children.get(None) or [nodes[0] if nodes else {}])[0]

    def attach(node: dict[str, Any], path: set[str]) -> dict[str, Any]:
        copy = dict(node)
        child_nodes = [c for c in children.get(node.get("id"), []) if c.get("id") not in path]
        copy["children"] = [attach(c, path | {str(c.get("id"))}) for c in child_nodes]
        return copy

    tree = [attach(root, {str(root.get("id"))})] if root else []

    score_rows = []
    for score in scores:
        score_rows.append(
            {
                "name": score.get("name"),
                "value": score.get("value"),
                "data_type": score.get("data_type"),
                "source": score.get("source"),
                "comment": score.get("comment"),
                "timestamp": score.get("timestamp"),
                "observation_id": score.get("observation_id"),
            }
        )

    return {
        "case": {
            "case_id": case_row.get("case_id"),
            "pair_id": case_row.get("pair_id"),
            "tags": case_row.get("tags"),
            "target_role": case_row.get("target_role"),
            "expected_coverage_percent": case_row.get("expected_coverage_percent"),
            "actual_coverage_percent": case_row.get("actual_coverage_percent"),
            "expected_missing_skills": case_row.get("expected_missing_skills"),
            "actual_missing_skills": case_row.get("actual_missing_skills"),
            "trace_id": case_row.get("trace_id"),
            "trace_url": case_row.get("trace_url"),
        },
        "trace": {
            "id": case_row.get("trace_id"),
            "url": case_row.get("trace_url"),
            "name": root.get("name"),
            "session_id": root.get("session_id") or next((n.get("session_id") for n in nodes if n.get("session_id")), None),
            "tags": root.get("tags") or next((n.get("tags") for n in nodes if n.get("tags")), None),
            "start_time": min(start_values) if start_values else None,
            "end_time": max(end_values) if end_values else None,
            "total_latency_s": _latency_seconds(root) if root else None,
            "observation_count": len(nodes),
            "tokens": tokens_total,
            "total_cost": round(cost_total, 8),
        },
        "scores": score_rows,
        "observations": nodes,
        "tree": tree,
    }


def render_tree_text(export: dict[str, Any]) -> str:
    """Render an indented, human-readable trace tree with latency + tokens."""
    lines: list[str] = []
    trace = export.get("trace") or {}
    case = export.get("case") or {}
    lines.append(f"Trace {trace.get('id')} ({trace.get('name')})")
    lines.append(f"Case {case.get('case_id')} | expected={case.get('expected_coverage_percent')}% actual={case.get('actual_coverage_percent')}%")
    lines.append(
        f"session_id={trace.get('session_id')} | tags={trace.get('tags')} | "
        f"latency={trace.get('total_latency_s')}s | tokens={trace.get('tokens')}"
    )
    lines.append(f"url: {trace.get('url')}")
    lines.append("")

    def walk(nodes: list[dict[str, Any]], depth: int) -> None:
        for node in nodes:
            tokens = node.get("tokens") or {}
            token_part = (
                f" tokens(in/out/total)={tokens.get('input')}/{tokens.get('output')}/{tokens.get('total')}"
                if tokens.get("total")
                else ""
            )
            model_part = f" model={node.get('model')}" if node.get("model") else ""
            prompt_part = (
                f" prompt={node.get('prompt_name')}@{node.get('prompt_version')}" if node.get("prompt_name") else ""
            )
            lines.append(
                f"{'  ' * depth}- [{node.get('type')}] {node.get('name')} "
                f"({node.get('latency_s')}s){token_part}{model_part}{prompt_part}"
            )
            metadata = node.get("metadata")
            if metadata:
                meta_text = json.dumps(metadata, ensure_ascii=False)
                if len(meta_text) > 220:
                    meta_text = meta_text[:220] + "..."
                lines.append(f"{'  ' * (depth + 1)}metadata: {meta_text}")
            if node.get("type") == "TOOL":
                lines.append(f"{'  ' * (depth + 1)}args: {json.dumps(node.get('input'), ensure_ascii=False)[:300]}")
                lines.append(f"{'  ' * (depth + 1)}result: {json.dumps(node.get('output'), ensure_ascii=False)[:300]}")
            walk(node.get("children") or [], depth + 1)

    walk(export.get("tree") or [], 0)
    lines.append("")
    lines.append("Scores:")
    for score in export.get("scores") or []:
        lines.append(f"  - {score.get('name')} = {score.get('value')} ({score.get('source')})")
    return "\n".join(lines) + "\n"


def export_experiment(client: Any, *, experiment_id: Optional[str], run_name: str, start_time: datetime) -> dict[str, Any]:
    """Best-effort export of the Langfuse experiment summary and its items."""
    out: dict[str, Any] = {"run_name": run_name, "experiment_id": experiment_id}
    try:
        experiments = _plain(
            client.api.experiments.list(
                from_start_time=start_time,
                fields="core,metadata,scores",
                score_limit=50,
                limit=100,
            )
        )
        rows = experiments.get("data") or []
        matched = [e for e in rows if experiment_id and e.get("id") == experiment_id]
        if not matched:
            matched = [e for e in rows if e.get("id") == run_name or e.get("name") == run_name]
        if not matched and rows:
            matched = rows[-1:]
        out["experiments"] = matched
    except Exception as exc:  # noqa: BLE001
        out["experiments_error"] = f"{type(exc).__name__}: {exc}"

    try:
        kwargs: dict[str, Any] = {
            "from_start_time": start_time,
            "fields": "core,dataset,itemMetadata,experimentMetadata,scores",
            "score_limit": 50,
            "limit": 100,
        }
        if experiment_id:
            kwargs["experiment_id"] = experiment_id
        items = _plain(client.api.experiments.list_items(**kwargs))
        item_rows = items.get("data") or []
        out["items"] = item_rows
        out["items_count"] = len(item_rows)
    except Exception as exc:  # noqa: BLE001
        out["items_error"] = f"{type(exc).__name__}: {exc}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Langfuse trace + eval proof JSON.")
    parser.add_argument("--results", default="eval/results.json", help="Eval results JSON (Langfuse-enabled run).")
    parser.add_argument("--out-dir", default="docs/langfuse_traces", help="Directory for exported proof artifacts.")
    parser.add_argument("--case", action="append", default=None, help="Only export specific case id(s); repeatable.")
    parser.add_argument("--no-experiment", action="store_true", help="Skip the experiment summary export.")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = REPO_ROOT / results_path
    results = json.loads(results_path.read_text(encoding="utf-8"))

    if not langfuse_enabled():
        print("LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not configured.")
        return 1
    client = get_langfuse_client()
    assert client is not None
    if not client.auth_check():
        print("Langfuse auth_check() failed; verify keys and LANGFUSE_HOST.")
        return 1

    run_name = results.get("run_name") or "run"
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir = out_dir / run_name
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    cases = results.get("cases") or []
    if args.case:
        wanted = set(args.case)
        cases = [c for c in cases if c.get("case_id") in wanted]

    index_rows: list[dict[str, Any]] = []
    for row in cases:
        case_id = row.get("case_id") or "case"
        trace_id = row.get("trace_id")
        if not trace_id:
            print(f"  skip {case_id}: no trace_id recorded in results (was Langfuse enabled at eval time?)")
            continue
        observations = _fetch_observations(client, trace_id)
        scores = _fetch_scores(client, trace_id)
        export = build_trace_export(case_row=row, observations=observations, scores=scores)
        trace_json = traces_dir / f"{case_id}.json"
        tree_txt = traces_dir / f"{case_id}_tree.txt"
        trace_json.write_text(json.dumps(export, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tree_txt.write_text(render_tree_text(export), encoding="utf-8")
        index_rows.append(
            {
                "case_id": case_id,
                "trace_id": trace_id,
                "trace_url": row.get("trace_url"),
                "trace_json": f"traces/{case_id}.json",
                "trace_tree_txt": f"traces/{case_id}_tree.txt",
                "observation_count": export["trace"]["observation_count"],
                "total_latency_s": export["trace"]["total_latency_s"],
                "tokens": export["trace"]["tokens"],
                "scores_attached": len(export["scores"]),
            }
        )
        print(
            f"  exported {case_id}: trace={trace_id} obs={export['trace']['observation_count']} "
            f"tokens={export['trace']['tokens']['total']} scores={len(export['scores'])}"
        )

    experiment_export: dict[str, Any] = {}
    if not args.no_experiment:
        try:
            ts = results.get("timestamp_utc")
            base_time = (
                datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else datetime.now(timezone.utc)
            )
            start_time = base_time - timedelta(hours=2)
            experiment_export = export_experiment(
                client,
                experiment_id=(results.get("langfuse") or {}).get("experiment_id"),
                run_name=run_name,
                start_time=start_time,
            )
            (out_dir / "experiment.json").write_text(
                json.dumps(experiment_export, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  experiment export warning: {type(exc).__name__}: {exc}")

    summary = {
        "run_name": run_name,
        "timestamp_utc": results.get("timestamp_utc"),
        "model": results.get("model"),
        "dataset_name": results.get("dataset_name"),
        "experiment_url": (results.get("langfuse") or {}).get("experiment_url"),
        "experiment_id": (results.get("langfuse") or {}).get("experiment_id"),
        "summary": results.get("summary"),
        "cases": [
            {
                "case_id": c.get("case_id"),
                "pair_id": c.get("pair_id"),
                "target_role": c.get("target_role"),
                "expected_coverage_percent": c.get("expected_coverage_percent"),
                "actual_coverage_percent": c.get("actual_coverage_percent"),
                "expected_missing_skills": c.get("expected_missing_skills"),
                "actual_missing_skills": c.get("actual_missing_skills"),
                "question_skills": c.get("question_skills"),
                "trace_id": c.get("trace_id"),
                "trace_url": c.get("trace_url"),
                "scores": c.get("scores"),
            }
            for c in (results.get("cases") or [])
        ],
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    index = {
        "run_name": run_name,
        "experiment_url": summary["experiment_url"],
        "experiment_id": summary["experiment_id"],
        "eval_summary": "eval_summary.json",
        "experiment_export": "experiment.json" if experiment_export else None,
        "traces": index_rows,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    flush_langfuse()
    print(f"Exported {len(index_rows)} trace(s) + summary to {out_dir}")
    if summary["experiment_url"]:
        print(f"Experiment URL: {summary['experiment_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
