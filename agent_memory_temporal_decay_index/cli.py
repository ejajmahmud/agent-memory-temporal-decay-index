"""CLI entrypoint for agent-memory-temporal-decay-index."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import MemoryIndexError, TemporalMemoryIndex


def _demo_payload() -> Dict[str, Any]:
    return {
        "now": 120.0,
        "query": "deploy target environment",
        "records": [
            {"memory_id": "m1", "content": "Deploy target environment is staging", "kind": "semantic", "subject": "deploy", "predicate": "env", "now": 0.0, "importance": 0.7},
            {"memory_id": "m2", "content": "Deploy target environment is production", "kind": "semantic", "subject": "deploy", "predicate": "env", "now": 48.0, "importance": 0.9},
            {"memory_id": "m3", "content": "Transient test flake in CI run", "kind": "episodic", "now": 2.0, "importance": 0.2},
        ],
        "reinforce": [{"memory_id": "m2", "now": 96.0}],
    }


def _run_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    records = payload.get("records", [])
    if not isinstance(records, list) or not records:
        raise MemoryIndexError("Payload must include non-empty 'records' list.")
    idx = TemporalMemoryIndex()
    for item in records:
        idx.add(**item)
    for ref in payload.get("reinforce", []):
        idx.reinforce(ref["memory_id"], float(ref["now"]))
    now = float(payload.get("now", 0.0))
    hits = idx.search(payload["query"], now=now, top_k=int(payload.get("top_k", 5)))
    pruned = idx.prune(now=now, min_retention=float(payload.get("min_retention", 0.1)))
    return {
        "query": payload["query"],
        "now": now,
        "hits": [h.to_dict() for h in hits],
        "pruned_ids": pruned,
        "remaining_count": idx.count(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-memory-temporal-decay-index", description="Temporal decay & conflict-superseding memory index.")
    parser.add_argument("--demo", action="store_true", help="Run built-in temporal decay demo")
    parser.add_argument("--input", type=str, help="Path to JSON memory records payload")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            out = _run_payload(_demo_payload())
        elif args.input:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            out = _run_payload(payload)
        else:
            parser.error("Provide --input <path> or --demo")
            return 2
    except (OSError, json.JSONDecodeError, TypeError, KeyError, MemoryIndexError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json or args.demo:
        print(json.dumps(out, indent=2))
    else:
        print(f"hits={len(out['hits'])} pruned={len(out['pruned_ids'])} remaining={out['remaining_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
