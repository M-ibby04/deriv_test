from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
QUERIES_PATH = ROOT / "queries.json"

ALLOWED_ANSWER_LABELS = {
    "grounded_answer",
    "insufficient_context",
    "conflicting_context",
}
ALLOWED_RETRIEVAL_STATUSES = {"hit", "partial_hit", "miss"}
REQUIRED_ARTIFACTS = [
    ARTIFACTS_DIR / "chunks.json",
    ARTIFACTS_DIR / "retrieval.json",
    ARTIFACTS_DIR / "answers.json",
    ARTIFACTS_DIR / "eval.json",
    ARTIFACTS_DIR / "grounding_check.json",
    ARTIFACTS_DIR / "chunking_comparison.json",
]


def load_json(path: Path, errors: list[str]) -> Any:
    if not path.exists():
        errors.append(f"Missing required file: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in {path}: {exc}")
        return None


def parse_citation(citation: str) -> tuple[str, str] | None:
    match = re.fullmatch(r"\[(.+) §(chunk_\d+)\]", citation)
    if not match:
        return None
    return match.group(1), match.group(2)


def validate_outputs() -> list[str]:
    errors: list[str] = []
    queries = load_json(QUERIES_PATH, errors)
    chunks = load_json(ARTIFACTS_DIR / "chunks.json", errors)
    retrieval = load_json(ARTIFACTS_DIR / "retrieval.json", errors)
    answers = load_json(ARTIFACTS_DIR / "answers.json", errors)
    evaluation = load_json(ARTIFACTS_DIR / "eval.json", errors)
    grounding = load_json(ARTIFACTS_DIR / "grounding_check.json", errors)
    comparison = load_json(ARTIFACTS_DIR / "chunking_comparison.json", errors)

    for artifact in REQUIRED_ARTIFACTS:
        if not artifact.exists():
            errors.append(f"Required artifact is missing: {artifact}")

    if errors:
        return errors

    if not isinstance(queries, list):
        errors.append("queries.json must contain a list")
        return errors

    query_ids = {query.get("query_id") for query in queries}
    retrieval_by_id = {item.get("query_id"): item for item in retrieval or []}
    answer_by_id = {item.get("query_id"): item for item in answers or []}
    eval_records = (evaluation or {}).get("records", [])
    eval_by_id = {item.get("query_id"): item for item in eval_records}

    for query_id in sorted(query_ids):
        if query_id not in retrieval_by_id:
            errors.append(f"Missing retrieval result for query: {query_id}")
        if query_id not in answer_by_id:
            errors.append(f"Missing answer for query: {query_id}")
        if query_id not in eval_by_id:
            errors.append(f"Missing evaluation record for query: {query_id}")

    chunk_ids = {chunk.get("chunk_id") for chunk in chunks or []}
    for chunk in chunks or []:
        required_keys = {"chunk_id", "doc_title", "section", "text", "start_char", "end_char"}
        missing = required_keys - set(chunk)
        if missing:
            errors.append(f"Chunk {chunk.get('chunk_id')} missing keys: {sorted(missing)}")
        if chunk.get("chunk_id") not in chunk_ids:
            errors.append(f"Invalid chunk id: {chunk.get('chunk_id')}")

    for item in retrieval or []:
        top_k = item.get("top_k", [])
        if len(top_k) < 3:
            errors.append(f"{item.get('query_id')} has fewer than 3 retrieved chunks")
        for chunk in top_k:
            if not isinstance(chunk.get("score"), (int, float)):
                errors.append(
                    f"{item.get('query_id')} retrieval score is not numeric for {chunk.get('chunk_id')}"
                )

    for answer in answers or []:
        query_id = answer.get("query_id")
        label = answer.get("answer_label")
        if label not in ALLOWED_ANSWER_LABELS:
            errors.append(f"{query_id} uses invalid answer label: {label}")

        citations = answer.get("citations", [])
        used_chunk_ids = set(answer.get("used_chunk_ids", []))
        retrieved = {
            chunk.get("chunk_id"): chunk
            for chunk in retrieval_by_id.get(query_id, {}).get("top_k", [])
        }

        if label == "grounded_answer" and not citations:
            errors.append(f"{query_id} grounded answer has no citations")

        for citation in citations:
            parsed = parse_citation(citation)
            if not parsed:
                errors.append(f"{query_id} invalid citation format: {citation}")
                continue
            doc_title, chunk_id = parsed
            if chunk_id not in retrieved:
                errors.append(f"{query_id} citation refers to non-retrieved chunk: {chunk_id}")
                continue
            if chunk_id not in used_chunk_ids:
                errors.append(f"{query_id} citation chunk missing from used_chunk_ids: {chunk_id}")
            if retrieved[chunk_id].get("doc_title") != doc_title:
                errors.append(f"{query_id} citation doc title does not match retrieval: {citation}")

    aggregate = (evaluation or {}).get("aggregate")
    if not isinstance(aggregate, dict):
        errors.append("Evaluation aggregate summary is missing")
    else:
        for key in ["top3_hit_rate", "total_queries", "hits", "partial_hits", "misses"]:
            if key not in aggregate:
                errors.append(f"Evaluation aggregate missing key: {key}")

    for record in eval_records:
        status = record.get("retrieval_status")
        if status not in ALLOWED_RETRIEVAL_STATUSES:
            errors.append(f"{record.get('query_id')} invalid retrieval status: {status}")

    if not isinstance(grounding, dict) or "records" not in grounding:
        errors.append("grounding_check.json must contain records")
    else:
        for record in grounding["records"]:
            if not record.get("passed"):
                errors.append(
                    f"{record.get('query_id')} failed grounding check: {record.get('explanation')}"
                )

    if not isinstance(comparison, dict) or "strategies" not in comparison:
        errors.append("chunking_comparison.json must contain strategies")
    elif len(comparison["strategies"]) < 2:
        errors.append("chunking_comparison.json must compare at least two strategies")

    return errors


def main() -> int:
    errors = validate_outputs()
    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Validation passed: all required artifacts are present and consistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
