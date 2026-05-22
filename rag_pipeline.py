from __future__ import annotations

import json
import math
import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ALLOWED_ANSWER_LABELS = {
    "grounded_answer",
    "insufficient_context",
    "conflicting_context",
}
ALLOWED_RETRIEVAL_STATUSES = {"hit", "partial_hit", "miss"}

STAGES = [
    "INIT",
    "DOCUMENTS_LOADED",
    "DOCUMENTS_CHUNKED",
    "INDEX_BUILT",
    "RETRIEVAL_COMPLETE",
    "ANSWERS_GENERATED",
    "EVALUATION_COMPLETE",
    "VALIDATION_COMPLETE",
    "RESULTS_FINALISED",
]

ROOT = Path(__file__).resolve().parent
KB_DIR = ROOT / "kb"
ARTIFACTS_DIR = ROOT / "artifacts"
QUERIES_PATH = ROOT / "queries.json"


class StageTracker:
    def __init__(self) -> None:
        self.index = 0
        self.completed = [STAGES[self.index]]

    @property
    def current(self) -> str:
        return STAGES[self.index]

    def advance(self, next_stage: str) -> None:
        expected_index = self.index + 1
        if expected_index >= len(STAGES) or STAGES[expected_index] != next_stage:
            raise RuntimeError(
                f"Invalid stage transition from {self.current} to {next_stage}"
            )
        self.index = expected_index
        self.completed.append(next_stage)

    def require(self, stage: str) -> None:
        if stage not in self.completed:
            raise RuntimeError(f"Stage {stage} must complete before this operation")


@dataclass(frozen=True)
class Document:
    doc_title: str
    section: str
    body: str
    path: Path


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_documents(kb_dir: Path = KB_DIR) -> list[Document]:
    if not kb_dir.exists() or not kb_dir.is_dir():
        raise FileNotFoundError(f"Missing knowledge base directory: {kb_dir}")

    paths = sorted(kb_dir.glob("*.txt"), key=lambda item: item.name.lower())
    if not paths:
        raise ValueError(f"No .txt knowledge base documents found in {kb_dir}")

    documents: list[Document] = []
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines(keepends=True)
        title = ""
        section = ""
        body_start_line = 0

        for index, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("Title:"):
                title = stripped.removeprefix("Title:").strip()
                body_start_line = index + 1
            elif stripped.startswith("Section:"):
                section = stripped.removeprefix("Section:").strip()
                body_start_line = index + 1
            elif stripped:
                if title and section:
                    body_start_line = index
                    break
            else:
                if title and section:
                    body_start_line = index + 1

        if not title or not section:
            raise ValueError(f"{path} must include Title: and Section: metadata")

        body = "".join(lines[body_start_line:])
        body = body.lstrip("\r\n")
        documents.append(Document(title, section, body, path))

    return documents


def split_long_text(
    text: str,
    base_start: int,
    size: int = 500,
    overlap: int = 80,
) -> list[tuple[str, int, int]]:
    if len(text) <= size:
        return [(text, base_start, base_start + len(text))]

    chunks: list[tuple[str, int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk_text = text[start:end]
        chunks.append((chunk_text, base_start + start, base_start + end))
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def paragraph_chunks(documents: list[Document]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    chunk_number = 1

    for document in documents:
        matches = list(re.finditer(r"\S(?:.*(?:\n(?!\s*\n).*)*)?", document.body))
        for match in matches:
            paragraph = match.group(0).strip("\r\n")
            if not paragraph.strip():
                continue
            start = document.body.find(paragraph, match.start())
            for text, start_char, end_char in split_long_text(paragraph, start):
                chunks.append(
                    {
                        "chunk_id": f"chunk_{chunk_number}",
                        "doc_title": document.doc_title,
                        "section": document.section,
                        "text": text,
                        "start_char": start_char,
                        "end_char": end_char,
                    }
                )
                chunk_number += 1

    return chunks


def fixed_size_chunks(
    documents: list[Document], size: int = 300, overlap: int = 60
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    chunk_number = 1

    for document in documents:
        body = document.body
        start = 0
        while start < len(body):
            while start < len(body) and body[start].isspace():
                start += 1
            if start >= len(body):
                break
            end = min(start + size, len(body))
            while end > start and body[end - 1].isspace():
                end -= 1
            chunks.append(
                {
                    "chunk_id": f"chunk_{chunk_number}",
                    "doc_title": document.doc_title,
                    "section": document.section,
                    "text": body[start:end],
                    "start_char": start,
                    "end_char": end,
                }
            )
            chunk_number += 1
            if end >= len(body):
                break
            start = max(end - overlap, start + 1)

    return chunks


def chunk_for_index(chunk: dict[str, Any]) -> str:
    return f"{chunk['doc_title']} {chunk['section']} {chunk['text']}"


def build_index(chunks: list[dict[str, Any]]) -> tuple[TfidfVectorizer, Any]:
    if not chunks:
        raise ValueError("Cannot build retrieval index without chunks")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform([chunk_for_index(chunk) for chunk in chunks])
    return vectorizer, matrix


def retrieve(
    queries: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    vectorizer: TfidfVectorizer,
    matrix: Any,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    limit = min(top_k, len(chunks))

    for query in queries:
        query_vector = vectorizer.transform([query["question"]])
        scores = cosine_similarity(query_vector, matrix).flatten()
        ranked_indexes = sorted(
            range(len(chunks)),
            key=lambda index: (-float(scores[index]), chunks[index]["chunk_id"]),
        )[:limit]
        top_chunks = []
        for rank, chunk_index in enumerate(ranked_indexes, start=1):
            chunk = chunks[chunk_index]
            top_chunks.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "doc_title": chunk["doc_title"],
                    "score": float(scores[chunk_index]),
                    "chunk_text": chunk["text"],
                }
            )
        results.append(
            {
                "query_id": query["query_id"],
                "question": query["question"],
                "top_k": top_chunks,
            }
        )

    return results


def normalize_tokens(text: str) -> set[str]:
    translation = str.maketrans({char: " " for char in string.punctuation})
    cleaned = text.lower().translate(translation)
    tokens: set[str] = set()
    for token in cleaned.split():
        if token in ENGLISH_STOP_WORDS or len(token) < 2:
            continue
        if len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        tokens.add(token)
    return tokens


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def best_sentence(question: str, chunk_text: str) -> tuple[str, float]:
    question_tokens = normalize_tokens(question)
    if not question_tokens:
        return "", 0.0

    best = ""
    best_score = 0.0
    for sentence in split_sentences(chunk_text):
        sentence_tokens = normalize_tokens(sentence)
        if not sentence_tokens:
            continue
        overlap = question_tokens & sentence_tokens
        score = len(overlap) / math.sqrt(len(question_tokens) * len(sentence_tokens))
        if score > best_score:
            best = sentence
            best_score = score
    return best, best_score


def citation_for(doc_title: str, chunk_id: str) -> str:
    return f"[{doc_title} §{chunk_id}]"


def generate_answers(
    retrieval_results: list[dict[str, Any]],
    min_retrieval_score: float = 0.03,
    min_sentence_score: float = 0.08,
) -> list[dict[str, Any]]:
    answers: list[dict[str, Any]] = []

    for item in retrieval_results:
        best: dict[str, Any] | None = None
        best_text = ""
        best_sentence_score = 0.0

        for chunk in item["top_k"]:
            sentence, sentence_score = best_sentence(item["question"], chunk["chunk_text"])
            combined_score = float(chunk["score"]) + sentence_score
            if sentence and (
                best is None
                or combined_score > float(best["score"]) + best_sentence_score
            ):
                best = chunk
                best_text = sentence
                best_sentence_score = sentence_score

        if (
            best is None
            or float(best["score"]) < min_retrieval_score
            or best_sentence_score < min_sentence_score
        ):
            answers.append(
                {
                    "query_id": item["query_id"],
                    "answer_label": "insufficient_context",
                    "answer": "The retrieved context is insufficient to answer this question.",
                    "citations": [],
                    "used_chunk_ids": [],
                }
            )
            continue

        citation = citation_for(best["doc_title"], best["chunk_id"])
        answers.append(
            {
                "query_id": item["query_id"],
                "answer_label": "grounded_answer",
                "answer": f"{best_text} {citation}",
                "citations": [citation],
                "used_chunk_ids": [best["chunk_id"]],
            }
        )

    return answers


def evaluate_retrieval(
    queries: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
) -> dict[str, Any]:
    retrieval_by_id = {item["query_id"]: item for item in retrieval_results}
    records: list[dict[str, Any]] = []
    counts = {"hit": 0, "partial_hit": 0, "miss": 0}

    for query in queries:
        query_id = query["query_id"]
        expected = query.get("expected_doc_titles", [])
        top3 = retrieval_by_id[query_id]["top_k"][:3]
        retrieved_titles = [item["doc_title"] for item in top3]
        matched_titles = [title for title in expected if title in retrieved_titles]

        if expected and len(matched_titles) == len(expected):
            status = "hit"
        elif matched_titles:
            status = "partial_hit"
        else:
            status = "miss"
        counts[status] += 1

        if matched_titles:
            first_rank = min(retrieved_titles.index(title) + 1 for title in matched_titles)
            explanation = f"Expected title found at rank {first_rank}"
        else:
            explanation = "Expected title not found in top 3"

        records.append(
            {
                "query_id": query_id,
                "expected_doc_titles": expected,
                "retrieved_doc_titles_top3": retrieved_titles,
                "retrieval_status": status,
                "matched_expected_title": bool(matched_titles),
                "explanation": explanation,
            }
        )

    total = len(queries)
    aggregate = {
        "top3_hit_rate": counts["hit"] / total if total else 0.0,
        "total_queries": total,
        "hits": counts["hit"],
        "partial_hits": counts["partial_hit"],
        "misses": counts["miss"],
    }
    return {"records": records, "aggregate": aggregate}


def parse_citation(citation: str) -> tuple[str, str] | None:
    match = re.fullmatch(r"\[(.+) §(chunk_\d+)\]", citation)
    if not match:
        return None
    return match.group(1), match.group(2)


def answer_text_without_citations(answer: str) -> str:
    return re.sub(r"\[[^\]]+ §chunk_\d+\]", "", answer).strip()


def grounding_check(
    answers: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
) -> dict[str, Any]:
    retrieval_by_id = {item["query_id"]: item for item in retrieval_results}
    records: list[dict[str, Any]] = []

    for answer in answers:
        query_id = answer["query_id"]
        retrieved_chunks = {
            chunk["chunk_id"]: chunk for chunk in retrieval_by_id[query_id]["top_k"]
        }
        errors: list[str] = []
        overlap_ratios: list[float] = []

        if answer["answer_label"] == "grounded_answer" and not answer["citations"]:
            errors.append("Grounded answer has no citation")

        if answer["answer_label"] == "insufficient_context":
            if answer["citations"] or answer["used_chunk_ids"]:
                errors.append("Insufficient context answer should not cite chunks")

        for citation in answer["citations"]:
            parsed = parse_citation(citation)
            if not parsed:
                errors.append(f"Invalid citation format: {citation}")
                continue
            doc_title, chunk_id = parsed
            if chunk_id not in retrieved_chunks:
                errors.append(f"Cited chunk was not retrieved: {chunk_id}")
                continue
            if chunk_id not in answer["used_chunk_ids"]:
                errors.append(f"Cited chunk missing from used_chunk_ids: {chunk_id}")
            chunk = retrieved_chunks[chunk_id]
            if chunk["doc_title"] != doc_title:
                errors.append(f"Citation title does not match retrieved chunk: {citation}")

            answer_tokens = normalize_tokens(answer_text_without_citations(answer["answer"]))
            chunk_tokens = normalize_tokens(chunk["chunk_text"])
            ratio = len(answer_tokens & chunk_tokens) / len(answer_tokens) if answer_tokens else 0.0
            overlap_ratios.append(ratio)
            if ratio < 0.5:
                errors.append(f"Low answer-to-cited-chunk token overlap for {chunk_id}")

        records.append(
            {
                "query_id": query_id,
                "passed": not errors,
                "answer_label": answer["answer_label"],
                "checked_citations": answer["citations"],
                "overlap_ratio": max(overlap_ratios) if overlap_ratios else 0.0,
                "explanation": "Passed grounding checks"
                if not errors
                else "; ".join(errors),
            }
        )

    return {
        "records": records,
        "aggregate": {
            "total_answers": len(records),
            "passed": sum(1 for record in records if record["passed"]),
            "failed": sum(1 for record in records if not record["passed"]),
        },
    }


def compare_chunking(
    documents: list[Document],
    queries: list[dict[str, Any]],
    top_k: int = 3,
) -> dict[str, Any]:
    comparisons = []
    strategies = [
        ("paragraph", paragraph_chunks(documents)),
        ("fixed_size", fixed_size_chunks(documents)),
    ]

    for name, chunks in strategies:
        vectorizer, matrix = build_index(chunks)
        retrieval_results = retrieve(queries, chunks, vectorizer, matrix, top_k=top_k)
        evaluation = evaluate_retrieval(queries, retrieval_results)
        aggregate = evaluation["aggregate"]
        explanation = (
            "Paragraph chunks preserve natural support passages and citations."
            if name == "paragraph"
            else "Fixed-size chunks give more uniform windows but can split related facts."
        )
        comparisons.append(
            {
                "strategy": name,
                "total_chunks": len(chunks),
                "top3_hit_rate": aggregate["top3_hit_rate"],
                "hits": aggregate["hits"],
                "partial_hits": aggregate["partial_hits"],
                "misses": aggregate["misses"],
                "tradeoff": explanation,
            }
        )

    return {"strategies": comparisons}


def basic_pipeline_validation() -> None:
    required = [
        ARTIFACTS_DIR / "chunks.json",
        ARTIFACTS_DIR / "retrieval.json",
        ARTIFACTS_DIR / "answers.json",
        ARTIFACTS_DIR / "eval.json",
        ARTIFACTS_DIR / "grounding_check.json",
        ARTIFACTS_DIR / "chunking_comparison.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Pipeline did not create required artifacts: {missing}")
    for path in required:
        read_json(path)


def run_pipeline(top_k: int = 3) -> None:
    tracker = StageTracker()
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    documents = load_documents()
    tracker.advance("DOCUMENTS_LOADED")

    chunks = paragraph_chunks(documents)
    write_json(ARTIFACTS_DIR / "chunks.json", chunks)
    tracker.advance("DOCUMENTS_CHUNKED")

    vectorizer, matrix = build_index(chunks)
    tracker.advance("INDEX_BUILT")

    queries = read_json(QUERIES_PATH)
    retrieval_results = retrieve(queries, chunks, vectorizer, matrix, top_k=top_k)
    write_json(ARTIFACTS_DIR / "retrieval.json", retrieval_results)
    tracker.advance("RETRIEVAL_COMPLETE")

    tracker.require("RETRIEVAL_COMPLETE")
    answers = generate_answers(retrieval_results)
    write_json(ARTIFACTS_DIR / "answers.json", answers)
    tracker.advance("ANSWERS_GENERATED")

    evaluation = evaluate_retrieval(queries, retrieval_results)
    write_json(ARTIFACTS_DIR / "eval.json", evaluation)
    tracker.advance("EVALUATION_COMPLETE")

    grounding = grounding_check(answers, retrieval_results)
    write_json(ARTIFACTS_DIR / "grounding_check.json", grounding)
    comparison = compare_chunking(documents, queries, top_k=top_k)
    write_json(ARTIFACTS_DIR / "chunking_comparison.json", comparison)

    basic_pipeline_validation()
    tracker.advance("VALIDATION_COMPLETE")
    tracker.advance("RESULTS_FINALISED")

    print("Pipeline completed successfully.")
    print(f"Stages: {' -> '.join(tracker.completed)}")
    print(f"Artifacts written to: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    run_pipeline()
