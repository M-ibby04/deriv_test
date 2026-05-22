# Deterministic Mini-RAG Pipeline

This project builds a replayable mini-RAG pipeline for a local product knowledge base. It loads text files from `kb/`, chunks them, builds a TF-IDF retrieval index, answers questions with citation-strict extractive responses, evaluates retrieval quality, and validates the generated artifacts.

No LLM is used. There are no Groq calls and no external API calls. Answers are selected deterministically from retrieved chunks, so the pipeline can be replayed from a clean checkout.

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Run

```bash
make run
```

or:

```bash
python rag_pipeline.py
```

## Validate

```bash
make validate
```

or:

```bash
python validate.py
```

## Generated Artifacts

The pipeline creates:

- `artifacts/chunks.json`
- `artifacts/retrieval.json`
- `artifacts/answers.json`
- `artifacts/eval.json`
- `artifacts/grounding_check.json`
- `artifacts/chunking_comparison.json`

Generated artifacts can be deleted and regenerated with `python rag_pipeline.py`.

## Chunking Strategy

The primary pipeline uses paragraph-based chunking. Each document is parsed for `Title:` and `Section:` metadata, and the remaining body text is split into non-empty paragraphs. Long paragraphs are split into fixed-size overlapping chunks while preserving exact text substrings and body-relative character offsets.

The comparison artifact also evaluates fixed-size chunking to show the tradeoff between natural passages and uniform windows.

## Retrieval Method

Retrieval uses `scikit-learn`'s `TfidfVectorizer` with `ngram_range=(1, 2)` and English stop words. The index text combines each chunk's title, section, and body text. Queries are ranked by cosine similarity. This keeps retrieval and ranking local, deterministic, and inspectable.

## Answer Citation Rules

Answers are extractive. For each query, the pipeline selects the most relevant sentence from retrieved chunks using lexical overlap. A grounded answer must cite a retrieved chunk using:

```text
[doc_title §chunk_id]
```

If retrieved context is not strong enough, the answer label is `insufficient_context` and no factual claim is invented.

## Evaluation Metrics

Retrieval evaluation checks whether the expected document title from `queries.json` appears in the top 3 retrieved chunks. Per-query statuses are:

- `hit`
- `partial_hit`
- `miss`

The aggregate summary reports top-3 hit rate, total queries, hits, partial hits, and misses.

## Design Choices

TF-IDF was chosen because it is lightweight, deterministic, explainable, and good enough for small product knowledge bases.

Paragraph-based chunking is the default because support articles usually contain complete facts in natural paragraphs, which makes citations easier to inspect.

Citation strictness is enforced by generating answers only after retrieval completes, only citing retrieved chunks, and validating citation format and chunk membership.

Clean-checkout replayability is supported by reading only `kb/` and `queries.json`, creating `artifacts/` automatically, avoiding hardcoded filenames or answers, and regenerating all outputs from code.

## Assumptions and Limitations

The knowledge base documents are plain text and include `Title:` and `Section:` metadata. The retrieval method is lexical, so it may miss heavily paraphrased questions that do not share useful terms with the source text. The answer generator is intentionally conservative and extractive rather than conversational.
