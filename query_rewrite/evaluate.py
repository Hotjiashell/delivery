"""Two-stage query rewrite evaluation.

Run the stages independently:

    python evaluate.py generate
    python evaluate.py retrieve

The first command calls the LLM and writes a generated-query artifact. The
second command reads that artifact, calls only the retrieval service, and
writes retrieval traces and Recall@K metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

# Support both direct CLI execution and package imports.
if __name__ == "__main__" and __spec__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from query_rewrite.gen_query import (
    CUSTOM_METHOD,
    SUPPORTED_QUERY_METHODS,
    LLMConfig,
    MultiQueryGenerator,
    QueryGenerator,
    create_query_generator,
    normalize_query_method,
)
from query_rewrite.search import DEFAULT_RETRIEVAL_URL, RetrievalRequestError, test_retrieval
from workflow import read_json as _load_json, run_batch, save_json


METRIC_CUTOFFS = (1, 3, 5, 10)
TOP_KEY_PATTERN = re.compile(r"^top(\d+)$", re.IGNORECASE)
QUERY_ARTIFACT_TYPE = "generated_queries"
RETRIEVAL_ARTIFACT_TYPE = "retrieval_evaluation"


class Retriever(Protocol):
    """Retrieval dependency used by the second stage."""

    def retrieve(self, query: str) -> Mapping[str, Any]:
        """Return the raw retrieval response for one query."""


@dataclass(frozen=True)
class DialogueSample:
    """A source dialogue, including any error isolated during input parsing."""

    index: int
    call_sno: str | None
    dialogue: str | None
    expected_case_id: str | None
    input_error: str | None = None


@dataclass(frozen=True)
class GeneratedQueryRecord:
    """The portable result of query generation for one input sample."""

    sample_index: int
    call_sno: str | None
    expected_case_id: str | None
    query: str | None
    status: str
    error: str | None
    chat_content: str | None = None
    queries: list[str] | None = None


@dataclass(frozen=True)
class RetrievedCase:
    """Safe, compact retrieval trace retained in result artifacts."""

    rank: int
    case_id: str
    case_title: str
    score: float | None = None


@dataclass(frozen=True)
class QueryGenerationConfig:
    """Resolved settings for the LLM-backed query-generation stage."""

    input_path: str
    output_path: str
    llm: LLMConfig
    method: str
    concurrency: int
    prompt_file: str | None = None


@dataclass(frozen=True)
class RetrievalConfig:
    """Resolved settings for the retrieval and metric-calculation stage."""

    input_path: str
    output_path: str
    url: str
    timeout: float
    concurrency: int
    fusion_method: str
    top_k: int


class SearchRetriever:
    """Adapter that makes the existing ``search.py`` endpoint injectable."""

    def __init__(self, url: str = DEFAULT_RETRIEVAL_URL, timeout: float = 30.0) -> None:
        self._url = url
        self._timeout = timeout

    def retrieve(self, query: str) -> Mapping[str, Any]:
        return test_retrieval(query, url=self._url, timeout=self._timeout)


def _normalise_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    normalised = str(value).strip()
    return normalised or None


def load_dialogue_samples(path: str | Path) -> list[DialogueSample]:
    """Load source data and isolate malformed entries rather than aborting a run."""

    payload = _load_json(path, "input file")
    if not isinstance(payload, list):
        raise ValueError("input JSON must be a list of dialogue objects")

    samples: list[DialogueSample] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            samples.append(
                DialogueSample(
                    index=index,
                    call_sno=None,
                    dialogue=None,
                    expected_case_id=None,
                    input_error="InvalidInput: sample must be a JSON object",
                )
            )
            continue

        dialogue = item.get("chat_content")
        case_id = _normalise_optional_string(item.get("caseID"))
        errors: list[str] = []
        if not isinstance(dialogue, str) or not dialogue.strip():
            dialogue = None
            errors.append("empty or missing 'chat_content'")
        if case_id is None:
            errors.append("empty or missing 'caseID'")
        samples.append(
            DialogueSample(
                index=index,
                call_sno=_normalise_optional_string(item.get("call_sno")),
                dialogue=dialogue,
                expected_case_id=case_id,
                input_error=f"InvalidInput: {'; '.join(errors)}" if errors else None,
            )
        )
    return samples


class QueryGenerationRunner:
    """First-stage runner that produces a query artifact without retrieval."""

    def __init__(self, generator: QueryGenerator) -> None:
        self._generator = generator

    def generate_sample(self, sample: DialogueSample) -> GeneratedQueryRecord:
        if sample.input_error:
            return GeneratedQueryRecord(
                sample_index=sample.index,
                call_sno=sample.call_sno,
                expected_case_id=sample.expected_case_id,
                query=None,
                status="failed",
                error=sample.input_error,
                chat_content=sample.dialogue,
            )

        try:
            queries: list[str] | None = None
            if isinstance(self._generator, MultiQueryGenerator):
                generated = self._generator.generate_queries(sample.dialogue or "")
                if not generated or not isinstance(generated[0], str) or not generated[0].strip():
                    raise ValueError("query generator returned an empty query")
                queries = [item.strip() for item in generated if isinstance(item, str) and item.strip()]
                query = queries[0]
            else:
                query = self._generator.generate(sample.dialogue or "")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("query generator returned an empty query")
            return GeneratedQueryRecord(
                sample_index=sample.index,
                call_sno=sample.call_sno,
                expected_case_id=sample.expected_case_id,
                query=query.strip(),
                status="success",
                error=None,
                chat_content=sample.dialogue,
                queries=queries,
            )
        except Exception as exc:  # A model failure must not stop other samples.
            return GeneratedQueryRecord(
                sample_index=sample.index,
                call_sno=sample.call_sno,
                expected_case_id=sample.expected_case_id,
                query=None,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                chat_content=sample.dialogue,
            )

    def generate(
        self,
        samples: Sequence[DialogueSample],
        concurrency: int = 1,
        *,
        progress: bool = False,
    ) -> list[GeneratedQueryRecord]:
        records = run_batch(samples, self.generate_sample, concurrency,
                            stage="generate" if progress else None,
                            succeeded=lambda record: record.status == "success")
        return sorted(records, key=lambda record: record.sample_index) if concurrency > 1 else records


def calculate_stage_summary(records: Sequence[GeneratedQueryRecord]) -> dict[str, int]:
    """Summarise first-stage records without treating failures as successes."""

    successful = sum(record.status == "success" for record in records)
    return {
        "total_samples": len(records),
        "successful_samples": successful,
        "failed_samples": len(records) - successful,
    }


def build_query_artifact(
    records: Sequence[GeneratedQueryRecord],
    *,
    input_path: str | Path,
    model_name: str,
    concurrency: int,
    method: str = CUSTOM_METHOD,
    prompt_file: str | None = None,
) -> dict[str, Any]:
    """Build the first-stage artifact, deliberately excluding dialogue and keys."""

    canonical_method = normalize_query_method(method)
    return {
        "schema_version": 1,
        "artifact_type": QUERY_ARTIFACT_TYPE,
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            # ``generator`` is retained for compatibility with earlier query
            # artifacts; ``method`` makes the configured prompt explicit.
            "generator": canonical_method,
            "method": canonical_method,
            "model_name": model_name,
            "input_path": str(input_path),
            "concurrency": concurrency,
            "prompt_file": prompt_file,
        },
        "summary": calculate_stage_summary(records),
        "records": [asdict(record) for record in records],
    }


def load_generated_query_records(path: str | Path) -> list[GeneratedQueryRecord]:
    """Load a query artifact and isolate malformed records for the next stage."""

    payload = _load_json(path, "query artifact")
    if not isinstance(payload, Mapping):
        raise ValueError("query artifact root must be a JSON object")
    if payload.get("artifact_type") != QUERY_ARTIFACT_TYPE:
        raise ValueError(f"input is not a '{QUERY_ARTIFACT_TYPE}' artifact")
    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        raise ValueError("query artifact 'records' must be a JSON array")

    records: list[GeneratedQueryRecord] = []
    for position, item in enumerate(raw_records):
        if not isinstance(item, Mapping):
            records.append(
                GeneratedQueryRecord(
                    sample_index=position,
                    call_sno=None,
                    expected_case_id=None,
                    query=None,
                    status="failed",
                    error="InvalidQueryArtifact: record must be a JSON object",
                    chat_content=None,
                )
            )
            continue

        raw_index = item.get("sample_index")
        sample_index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else position
        expected_case_id = _normalise_optional_string(item.get("expected_case_id"))
        query = item.get("query")
        query = query.strip() if isinstance(query, str) and query.strip() else None
        raw_queries = item.get("queries")
        queries: list[str] | None = None
        if isinstance(raw_queries, list):
            cleaned = [value.strip() for value in raw_queries if isinstance(value, str) and value.strip()]
            queries = cleaned or None
        source_status = item.get("status")
        source_error = _normalise_optional_string(item.get("error"))
        errors: list[str] = []
        if source_status != "success":
            errors.append(source_error or "query generation did not succeed")
        if query is None:
            errors.append("missing or empty query")
        if expected_case_id is None:
            errors.append("missing expected_case_id")
        records.append(
            GeneratedQueryRecord(
                sample_index=sample_index,
                call_sno=_normalise_optional_string(item.get("call_sno")),
                expected_case_id=expected_case_id,
                query=query,
                status="failed" if errors else "success",
                error="; ".join(dict.fromkeys(errors)) or None,
                chat_content=_normalise_optional_string(item.get("chat_content")),
                queries=queries,
            )
        )
    return records


def extract_retrieval_trace(response: Mapping[str, Any]) -> list[RetrievedCase]:
    """Extract every numbered ``top*`` entry in numeric rank order."""

    retrieval_result = response.get("retrieval_result")
    if not isinstance(retrieval_result, Mapping):
        raise ValueError("retrieval response has no object-valued 'retrieval_result'")

    numbered_cases: list[tuple[int, Mapping[str, Any]]] = []
    for key, value in retrieval_result.items():
        match = TOP_KEY_PATTERN.fullmatch(str(key))
        if match and isinstance(value, Mapping):
            numbered_cases.append((int(match.group(1)), value))

    trace: list[RetrievedCase] = []
    for rank, case in sorted(numbered_cases, key=lambda item: item[0]):
        case_id = case.get("case_id")
        if case_id is None:
            continue
        raw_score = case.get("score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else None
        trace.append(
            RetrievedCase(
                rank=rank,
                case_id=str(case_id),
                case_title=str(case.get("case_title") or ""),
                score=score,
            )
        )
    return trace


def _matched_rank(expected_case_id: str, trace: Sequence[RetrievedCase]) -> int | None:
    for case in trace:
        if case.case_id == expected_case_id:
            return case.rank
    return None


def fuse_round_robin(traces: Sequence[Sequence[RetrievedCase]], top_k: int) -> list[RetrievedCase]:
    """Interleave per-query traces in their original rank order, deduplicated by case_id."""

    seen: set[str] = set()
    fused: list[RetrievedCase] = []
    cursors = [0] * len(traces)
    remaining = True
    while remaining and len(fused) < top_k:
        remaining = False
        for trace_index, trace in enumerate(traces):
            cursor = cursors[trace_index]
            while cursor < len(trace):
                case = trace[cursor]
                cursor += 1
                if case.case_id in seen:
                    continue
                seen.add(case.case_id)
                fused.append(case)
                remaining = True
                break
            cursors[trace_index] = cursor
            if len(fused) >= top_k:
                break
    return [replace(case, rank=index + 1) for index, case in enumerate(fused[:top_k])]


def fuse_by_score(traces: Sequence[Sequence[RetrievedCase]], top_k: int) -> list[RetrievedCase]:
    """Deduplicate by case_id keeping the highest score, then sort by score descending."""

    best: dict[str, RetrievedCase] = {}
    for trace in traces:
        for case in trace:
            current = best.get(case.case_id)
            if current is None or (case.score or float("-inf")) > (current.score or float("-inf")):
                best[case.case_id] = case
    ordered = sorted(best.values(), key=lambda case: case.score if case.score is not None else float("-inf"), reverse=True)
    return [replace(case, rank=index + 1) for index, case in enumerate(ordered[:top_k])]


FUSION_METHODS = {
    "round_robin": fuse_round_robin,
    "score": fuse_by_score,
}
DEFAULT_FUSION_METHOD = "round_robin"
DEFAULT_TOP_K = 10


class RetrievalEvaluator:
    """Second-stage runner that consumes generated queries without using an LLM."""

    def __init__(
        self,
        retriever: Retriever,
        *,
        fusion_method: str = DEFAULT_FUSION_METHOD,
        top_k: int = DEFAULT_TOP_K,
        parallel_queries: bool = True,
    ) -> None:
        if fusion_method not in FUSION_METHODS:
            supported = ", ".join(sorted(FUSION_METHODS))
            raise ValueError(f"unsupported fusion method '{fusion_method}'; supported methods: {supported}")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self._retriever = retriever
        self._fusion_method = fusion_method
        self._top_k = top_k
        self._parallel_queries = parallel_queries

    def _retrieve_many(self, queries: Sequence[str]) -> tuple[list[list[RetrievedCase]], list[str]]:
        """Retrieve every query for one sample, tolerating partial failure."""

        def retrieve(query):
            try:
                return extract_retrieval_trace(self._retriever.retrieve(query)), None
            except Exception as exc:
                return None, f"{query!r}: {type(exc).__name__}: {exc}"

        results = run_batch(queries, retrieve, len(queries) if self._parallel_queries and queries else 1)
        return ([trace for trace, _ in results if trace is not None],
                [error for _, error in results if error is not None])

    def evaluate_query(self, query_record: GeneratedQueryRecord) -> dict[str, Any]:
        record: dict[str, Any] = {
            "sample_index": query_record.sample_index,
            "call_sno": query_record.call_sno,
            "expected_case_id": query_record.expected_case_id,
            "chat_content": query_record.chat_content,
            "gt_case_title": None,
            "query": query_record.query,
            # Preserve every generated query in the retrieval artifact.  The
            # first query remains in ``query`` for compatibility with older
            # consumers, while multi-query badcase reports can inspect the
            # complete generation output.
            "queries": query_record.queries,
            "query_status": query_record.status,
            "query_error": query_record.error,
            "retrieval_status": "skipped",
            "retrieval_error": None,
            "retrieval_trace": [],
            "matched_rank": None,
            "union_matched_rank": None,
            "union_top_k": {str(k): False for k in sorted({*METRIC_CUTOFFS, self._top_k})},
            "per_query_traces": [],
            "status": "failed",
            "error": query_record.error,
        }
        if query_record.status != "success" or not query_record.query or not query_record.expected_case_id:
            record["retrieval_error"] = "not attempted because query generation did not succeed"
            return record

        queries = query_record.queries
        try:
            if queries and len(queries) > 1:
                traces, retrieval_errors = self._retrieve_many(queries)
                if not traces:
                    raise RetrievalRequestError(f"all queries failed: {'; '.join(retrieval_errors)}")
                trace = FUSION_METHODS[self._fusion_method](traces, self._top_k)
                retrieval_status = "partial_success" if retrieval_errors else "success"
                retrieval_error = "; ".join(retrieval_errors) or None
            else:
                trace = extract_retrieval_trace(self._retriever.retrieve(query_record.query))
                traces = [trace]
                retrieval_status = "success"
                retrieval_error = None
            # Keep ranks from each original query, before fusion/truncation.
            union_rank = min(
                (case.rank for per_query in traces for case in per_query
                 if case.case_id == query_record.expected_case_id),
                default=None,
            )
            record.update({
                "per_query_traces": [[asdict(case) for case in per_query] for per_query in traces],
                "union_matched_rank": union_rank,
                "union_top_k": {str(k): union_rank is not None and union_rank <= k
                                for k in sorted({*METRIC_CUTOFFS, self._top_k})},
            })
            gt_case_title = next(
                (case.case_title for case in trace if case.case_id == query_record.expected_case_id),
                None,
            )
            record.update(
                {
                    "retrieval_status": retrieval_status,
                    "retrieval_error": retrieval_error,
                    "retrieval_trace": [asdict(case) for case in trace],
                    "matched_rank": _matched_rank(query_record.expected_case_id, trace),
                    "gt_case_title": gt_case_title,
                    "status": "success",
                    "error": None,
                }
            )
        except Exception as exc:  # One retrieval failure must not stop other queries.
            error = f"{type(exc).__name__}: {exc}"
            record.update(
                {
                    "retrieval_status": "failed",
                    "retrieval_error": error,
                    "error": error,
                }
            )
        return record

    def evaluate(
        self,
        query_records: Sequence[GeneratedQueryRecord],
        concurrency: int = 1,
        *,
        progress: bool = False,
    ) -> list[dict[str, Any]]:
        records = run_batch(query_records, self.evaluate_query, concurrency,
                            stage="retrieve" if progress else None,
                            succeeded=lambda record: record["status"] == "success")
        return sorted(records, key=lambda record: int(record["sample_index"])) if concurrency > 1 else records


class Evaluator:
    """Compatibility helper for in-process callers that want both stages.

    CLI use should prefer the separate ``generate`` and ``retrieve`` commands,
    which persist the query artifact between the two API-bound operations.
    """

    def __init__(
        self,
        generator: QueryGenerator,
        retriever: Retriever,
        *,
        fusion_method: str = DEFAULT_FUSION_METHOD,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._query_runner = QueryGenerationRunner(generator)
        self._retrieval_evaluator = RetrievalEvaluator(retriever, fusion_method=fusion_method, top_k=top_k)

    def evaluate_sample(self, sample: DialogueSample) -> dict[str, Any]:
        return self._retrieval_evaluator.evaluate_query(self._query_runner.generate_sample(sample))

    def evaluate(self, samples: Sequence[DialogueSample], concurrency: int = 1) -> list[dict[str, Any]]:
        generated_queries = self._query_runner.generate(samples, concurrency=concurrency)
        return self._retrieval_evaluator.evaluate(generated_queries, concurrency=concurrency)


def calculate_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Calculate Recall@K using every query-artifact record as the denominator."""

    total = len(records)
    successful = sum(record.get("status") == "success" for record in records)
    metrics: dict[str, Any] = {
        "total_samples": total,
        "successful_samples": successful,
        "failed_samples": total - successful,
    }
    for cutoff in METRIC_CUTOFFS:
        hits = sum(
            record.get("status") == "success"
            and isinstance(record.get("matched_rank"), int)
            and record["matched_rank"] <= cutoff
            for record in records
        )
        metrics[f"recall_at_{cutoff}"] = hits / total if total else 0.0
        metrics[f"hits_at_{cutoff}"] = hits
    return metrics


def calculate_annotated_metrics(
    records: Sequence[Mapping[str, Any]], samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Rescore saved traces against annotations without calling any service.

    Recall retains the existing sample-hit definition: any acceptable case in
    top K counts once. Failed samples remain in the selected denominator.
    """
    if not isinstance(samples, list) or any(not isinstance(s, Mapping) for s in samples):
        raise ValueError("annotated dataset must be a JSON array of objects")
    seen = set()
    original, multi, retrievable, multi_retrievable = [], [], [], []
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("retrieval records must be objects")
        index = record.get("sample_index")
        if type(index) is not int or not 0 <= index < len(samples) or index in seen:
            raise ValueError(f"invalid, duplicate or out-of-range sample_index: {index}")
        seen.add(index)
        sample = samples[index]
        gt = _normalise_optional_string(sample.get("caseID"))
        if not gt or gt != _normalise_optional_string(record.get("expected_case_id")):
            raise ValueError(f"sample {index}: caseID does not match retrieval result")
        for field in ("chat_content", "call_sno"):
            if record.get(field) is not None and _normalise_optional_string(record[field]) != _normalise_optional_string(sample.get(field)):
                raise ValueError(f"sample {index}: {field} does not match retrieval result")
        ids = sample.get("m_caseID")
        if not isinstance(ids, list) or any(not isinstance(cid, str) or not cid.strip() for cid in ids):
            raise ValueError(f"sample {index}: m_caseID must be an array of nonempty case IDs")
        if type(sample.get("can_retrieve")) is not bool:
            raise ValueError(f"sample {index}: can_retrieve must be a JSON boolean")
        accepted = {gt, *(cid.strip() for cid in ids)}
        trace = record.get("retrieval_trace")
        if not isinstance(trace, list) or any(
            not isinstance(c, Mapping) or type(c.get("rank")) is not int or c["rank"] < 1
            or not isinstance(c.get("case_id"), str) for c in trace
        ):
            raise ValueError(f"sample {index}: invalid retrieval_trace")
        original_rank = min((c["rank"] for c in trace if c["case_id"] == gt), default=None)
        multi_rank = min((c["rank"] for c in trace if c["case_id"] in accepted), default=None)
        original_record = {**record, "matched_rank": original_rank}
        multi_record = {**record, "matched_rank": multi_rank}
        original.append(original_record)
        multi.append(multi_record)
        if sample["can_retrieve"]:
            retrievable.append(original_record)
            multi_retrievable.append(multi_record)
    return {
        "original": calculate_metrics(original),
        "multi_case": calculate_metrics(multi),
        "retrievable_only": calculate_metrics(retrievable),
        "multi_case_retrievable_only": calculate_metrics(multi_retrievable),
        "coverage": {"dataset_samples": len(samples), "evaluated_samples": len(records),
                     "dataset_samples_without_results": len(samples) - len(seen),
                     "excluded_can_retrieve_false": len(original) - len(retrievable)},
    }


def _attach_annotated_metrics(artifact: dict[str, Any], dataset_path: str) -> None:
    artifact["annotated_metrics"] = calculate_annotated_metrics(
        artifact["records"], _load_json(dataset_path, "annotated dataset"),
    )
    artifact.setdefault("configuration", {})["annotated_dataset_path"] = str(dataset_path)


def _print_annotated_metrics(metrics: Mapping[str, Any]) -> None:
    for name in ("original", "multi_case", "retrievable_only", "multi_case_retrievable_only"):
        group = metrics[name]
        recalls = " ".join(f"R@{k}={group[f'recall_at_{k}']:.4f}" for k in METRIC_CUTOFFS)
        print(f"{name}: total={group['total_samples']} failed={group['failed_samples']} {recalls}")
    print("Coverage: " + json.dumps(metrics["coverage"], ensure_ascii=False))


def _print_union_metrics(artifact: Mapping[str, Any]) -> None:
    metrics = artifact["union_top_k"]
    cutoffs = sorted({*METRIC_CUTOFFS, artifact["configuration"]["top_k"]})
    print("Union Top-K (any query): " + " ".join(
        f"R@{k}={metrics[f'recall_at_{k}']:.4f}" for k in cutoffs
    ))


def _run_metrics(args: argparse.Namespace) -> int:
    if not args.input or not args.output or not args.dataset:
        raise ValueError("metrics requires --input, --dataset and --output")
    if Path(args.output).resolve() in {Path(args.input).resolve(), Path(args.dataset).resolve()}:
        raise ValueError("metrics output must not overwrite the input artifact or dataset")
    artifact = _load_json(args.input, "retrieval artifact")
    if not isinstance(artifact, dict) or artifact.get("artifact_type") != RETRIEVAL_ARTIFACT_TYPE or not isinstance(artifact.get("records"), list):
        raise ValueError("metrics input must be a retrieval_evaluation artifact with records")
    _attach_annotated_metrics(artifact, args.dataset)
    write_json_atomically(artifact, args.output)
    _print_annotated_metrics(artifact["annotated_metrics"])
    print(f"Metrics saved to {args.output}")
    return 0


def build_retrieval_artifact(
    records: Sequence[Mapping[str, Any]],
    *,
    input_path: str | Path,
    retrieval_url: str,
    timeout: float,
    concurrency: int,
    fusion_method: str = DEFAULT_FUSION_METHOD,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Build the final artifact containing traces and recall metrics."""

    artifact = {
        "schema_version": 1,
        "artifact_type": RETRIEVAL_ARTIFACT_TYPE,
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "source_query_path": str(input_path),
            "retrieval_url": retrieval_url,
            "timeout": timeout,
            "concurrency": concurrency,
            "fusion_method": fusion_method,
            "top_k": top_k,
        },
        "metrics": calculate_metrics(records),
        "records": list(records),
    }
    union_records = [{**record, "matched_rank": record.get("union_matched_rank")}
                     for record in records]
    union_metrics = calculate_metrics(union_records)
    # Include the configured cutoff even when it is not a standard metric K.
    hits = sum(record.get("status") == "success"
               and type(record.get("union_matched_rank")) is int
               and 1 <= record["union_matched_rank"] <= top_k for record in records)
    union_metrics[f"hits_at_{top_k}"] = hits
    union_metrics[f"recall_at_{top_k}"] = hits / len(records) if records else 0.0
    artifact["union_top_k"] = union_metrics
    return artifact


def write_json_atomically(payload: Mapping[str, Any], output_path: str | Path) -> None:
    """Write a complete artifact, leaving no partial JSON after interruption."""

    target = Path(output_path)
    try:
        save_json(target, payload)
    except OSError as exc:
        raise RuntimeError(f"could not write result file: {target}: {exc}") from exc


def load_config_file(path: str | Path) -> Mapping[str, Any]:
    """Read a JSON configuration file and ensure its root is an object."""

    payload = _load_json(path, "configuration file")
    if not isinstance(payload, Mapping):
        raise ValueError("configuration file root must be a JSON object")
    return payload


def _config_section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = config.get(name, {})
    if not isinstance(section, Mapping):
        raise ValueError(f"configuration section '{name}' must be an object")
    return section


def _first_defined(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _string_setting(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid configuration value: {name}")
    return value.strip()


def _integer_setting(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"configuration value '{name}' must be an integer greater than zero")
    return value


def _positive_number_setting(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"configuration value '{name}' must be a number greater than zero")
    return float(value)


def _temperature_setting(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
        raise ValueError(f"configuration value '{name}' must be between 0 and 2")
    return float(value)


def _fusion_method_setting(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"configuration value '{name}' must be a non-empty string")
    normalized = value.strip().lower()
    if normalized not in FUSION_METHODS:
        supported = ", ".join(sorted(FUSION_METHODS))
        raise ValueError(f"configuration value '{name}' must be one of: {supported}")
    return normalized


def _resolve_llm_config(args: argparse.Namespace, config: Mapping[str, Any]) -> LLMConfig:
    llm_section = _config_section(config, "llm")
    configured_key_env = llm_section.get("api_key_env")
    if configured_key_env is not None and (
        not isinstance(configured_key_env, str) or not configured_key_env.strip()
    ):
        raise ValueError("configuration value 'llm.api_key_env' must be a non-empty string")
    configured_key = os.getenv(configured_key_env.strip()) if configured_key_env else None
    return LLMConfig(
        base_url=_string_setting(
            "llm.base_url",
            _first_defined(args.base_url, llm_section.get("base_url"), os.getenv("OPENAI_BASE_URL")),
        ),
        model_name=_string_setting(
            "llm.model_name",
            _first_defined(args.model, llm_section.get("model_name"), os.getenv("OPENAI_MODEL")),
        ),
        temperature=_temperature_setting(
            "llm.temperature",
            _first_defined(args.temperature, llm_section.get("temperature"), 0.0),
        ),
        api_key=_string_setting(
            "llm.api_key",
            _first_defined(args.api_key, llm_section.get("api_key"), configured_key, os.getenv("OPENAI_API_KEY")),
        ),
    )


def _resolve_stage_settings(args, section, section_name, extra_settings):
    settings = (
        ("input_path", "input", _string_setting, None),
        ("output_path", "output", _string_setting, None),
        ("concurrency", "concurrency", _integer_setting, 1),
        *extra_settings,
    )
    return {
        name: validate(f"{section_name}.{name}", _first_defined(getattr(args, cli), section.get(name), default))
        for name, cli, validate, default in settings
    }


def resolve_query_generation_config(args: argparse.Namespace, config=None) -> QueryGenerationConfig:
    """Resolve settings for ``generate`` with CLI taking precedence over JSON."""

    config = load_config_file(args.config) if config is None else config
    section = _config_section(config, "query_generation")
    settings = _resolve_stage_settings(args, section, "query_generation", (
        ("prompt_file", "prompt_file", _string_setting, None),
    ))
    method = normalize_query_method(_first_defined(args.method, section.get("method"), CUSTOM_METHOD))
    return QueryGenerationConfig(**settings, llm=_resolve_llm_config(args, config), method=method)


def resolve_retrieval_config(args: argparse.Namespace, config=None) -> RetrievalConfig:
    """Resolve settings for ``retrieve`` with CLI taking precedence over JSON."""

    config = load_config_file(args.config) if config is None else config
    section = _config_section(config, "retrieval")
    settings = _resolve_stage_settings(args, section, "retrieval", (
        ("url", "retrieval_url", _string_setting, DEFAULT_RETRIEVAL_URL),
        ("timeout", "timeout", _positive_number_setting, 30.0),
        ("fusion_method", "fusion_method", _fusion_method_setting, DEFAULT_FUSION_METHOD),
        ("top_k", "top_k", _integer_setting, DEFAULT_TOP_K),
    ))
    return RetrievalConfig(**settings)


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    forced_stage: str | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one stage of query-rewrite evaluation.")
    if forced_stage is None:
        parser.add_argument("stage", choices=("generate", "retrieve", "all", "metrics"), help="Stage to run")
    parser.add_argument("--dataset", help="Annotated source dataset with m_caseID and can_retrieve; required for metrics, optional for retrieve/all")
    parser.add_argument("--config", default="config.json", help="Run configuration JSON (default: config.json)")
    parser.add_argument("--input", help="Override the current stage input path")
    parser.add_argument("--output", help="Override the current stage output path")
    parser.add_argument(
        "--retry-errors", metavar="RESULT_JSON",
        help="In retrieve mode, retry retrieval errors from this previous result and merge all records",
    )
    parser.add_argument("--internal-time", type=float, help="Wait this many seconds between retrieval-error retries until none remain (retrieve/all)")
    parser.add_argument("--concurrency", type=int, help="Override the current stage concurrency")
    parser.add_argument("--query-input", help="Override query_generation.input_path in all mode")
    parser.add_argument("--query-output", help="Override query_generation.output_path in all mode")
    parser.add_argument(
        "--query-concurrency",
        type=int,
        help="Override query_generation.concurrency in all mode",
    )
    parser.add_argument("--retrieval-input", help="Compatibility option. The all stage uses the newly generated query artifact.")
    parser.add_argument("--retrieval-output", help="Override retrieval.output_path in all mode")
    parser.add_argument(
        "--retrieval-concurrency",
        type=int,
        help="Override retrieval.concurrency in all mode",
    )
    parser.add_argument("--base-url", help="Override llm.base_url for the generate stage")
    parser.add_argument("--model", help="Override llm.model_name for the generate stage")
    parser.add_argument("--api-key", help="Override llm.api_key for the generate stage")
    parser.add_argument("--temperature", type=float, help="Override llm.temperature (0 to 2) for the generate stage")
    parser.add_argument(
        "--method",
        type=normalize_query_method,
        choices=SUPPORTED_QUERY_METHODS,
        help=(
            "Override query_generation.method for the generate stage "
            "(custom or custom-multi)"
        ),
    )
    parser.add_argument(
        "--prompt-file",
        help="Override the custom prompt template path",
    )
    parser.add_argument("--retrieval-url", help="Override retrieval.url for the retrieve stage")
    parser.add_argument("--timeout", type=float, help="Override retrieval.timeout for the retrieve stage")
    parser.add_argument(
        "--fusion-method",
        choices=sorted(FUSION_METHODS),
        help="Override retrieval.fusion_method for the retrieve stage (round_robin or score)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Override retrieval.top_k for the retrieve stage",
    )
    args = parser.parse_args(argv)
    if forced_stage is not None:
        args.stage = forced_stage
    if args.retry_errors and args.stage != "retrieve":
        parser.error("--retry-errors is only supported in retrieve mode")
    if args.internal_time is not None:
        if args.stage not in ("retrieve", "all"):
            parser.error("--internal-time is only supported in retrieve/all mode")
        if not math.isfinite(args.internal_time) or args.internal_time <= 0:
            parser.error("--internal-time must be a finite number greater than zero")
    return args


def _generate_artifact(config: QueryGenerationConfig) -> dict[str, Any]:
    config.llm.validate()
    generator = create_query_generator(config.llm, config.method, prompt_file=config.prompt_file)
    records = QueryGenerationRunner(generator).generate(
        load_dialogue_samples(config.input_path),
        concurrency=config.concurrency,
        progress=True,
    )
    artifact = build_query_artifact(
        records,
        input_path=config.input_path,
        model_name=config.llm.model_name,
        concurrency=config.concurrency,
        method=config.method,
        prompt_file=config.prompt_file,
    )
    write_json_atomically(artifact, config.output_path)
    return artifact


def _run_generate(args: argparse.Namespace) -> int:
    config = resolve_query_generation_config(args)
    summary = _generate_artifact(config)["summary"]
    print(
        "Query generation complete: "
        f"method={config.method} "
        f"total={summary['total_samples']} success={summary['successful_samples']} "
        f"failed={summary['failed_samples']} output={config.output_path}"
    )
    return 0


def _has_retrieval_error(record: Mapping[str, Any]) -> bool:
    status = record.get("retrieval_status")
    return status in ("failed", "partial_success") or bool(record.get("retrieval_error") and status != "skipped")


def _load_retry_records(path, queries):
    previous = _load_json(path, "previous retrieval result")
    if not isinstance(previous, Mapping) or previous.get("artifact_type") != RETRIEVAL_ARTIFACT_TYPE:
        raise ValueError("--retry-errors requires a retrieval evaluation artifact")
    records = previous.get("records")
    if not isinstance(records, list) or any(not isinstance(r, Mapping) for r in records):
        raise ValueError("previous retrieval records must be an array of objects")
    query_by_index = {q.sample_index: q for q in queries}
    indices = [r.get("sample_index") for r in records]
    if (any(type(index) is not int for index in indices) or len(set(indices)) != len(indices)
            or len(query_by_index) != len(queries) or set(indices) != set(query_by_index)):
        raise ValueError("previous results and query input must have matching unique sample indices")
    for record in records:
        query = query_by_index[record["sample_index"]]
        if any(record.get(key) != getattr(query, key) for key in ("query", "queries", "expected_case_id", "call_sno")):
            raise ValueError(f"previous result differs from query input for sample {query.sample_index}")
    pending = [query_by_index[r["sample_index"]] for r in records if _has_retrieval_error(r)]
    print(f"Retrying retrieval errors: {len(pending)}/{len(records)} samples")
    return pending, records


def _retrieve_artifact(config: RetrievalConfig, dataset=None, retry_errors=None) -> dict[str, Any]:
    queries = load_generated_query_records(config.input_path)
    previous_records = None
    if retry_errors:
        queries, previous_records = _load_retry_records(retry_errors, queries)
    records = RetrievalEvaluator(
        SearchRetriever(config.url, config.timeout),
        fusion_method=config.fusion_method,
        top_k=config.top_k,
    ).evaluate(
        queries,
        concurrency=config.concurrency,
        progress=True,
    )
    if previous_records is not None:
        replacements = {r["sample_index"]: r for r in records}
        records = [replacements.get(r["sample_index"], r) for r in previous_records]
    artifact = build_retrieval_artifact(
        records,
        input_path=config.input_path,
        retrieval_url=config.url,
        timeout=config.timeout,
        concurrency=config.concurrency,
        fusion_method=config.fusion_method,
        top_k=config.top_k,
    )
    if dataset:
        _attach_annotated_metrics(artifact, dataset)
    write_json_atomically(artifact, config.output_path)
    return artifact


def _run_retrieve(args: argparse.Namespace) -> int:
    config = resolve_retrieval_config(args)
    _print_retrieval_result(config, _retrieve_artifact(config, args.dataset, getattr(args, "retry_errors", None)))
    return 0


def _format_recalls(metrics):
    return " ".join(f"R@{k}={metrics[f'recall_at_{k}']:.4f}" for k in METRIC_CUTOFFS)


def _print_retrieval_result(config, artifact):
    if "annotated_metrics" in artifact:
        _print_annotated_metrics(artifact["annotated_metrics"])
    _print_union_metrics(artifact)
    metrics = artifact["metrics"]
    print(
        "Retrieval evaluation complete: "
        f"total={metrics['total_samples']} success={metrics['successful_samples']} "
        f"{_format_recalls(metrics)} output={config.output_path}"
    )


def _all_generation_config(args, config):
    generation_args = argparse.Namespace(**{
        **vars(args),
        "input": _first_defined(args.query_input, args.input),
        "output": args.query_output,
        "concurrency": _first_defined(args.query_concurrency, args.concurrency),
    })
    return resolve_query_generation_config(generation_args, config)


def _all_retrieval_config(args, config, query_output):
    retrieval_args = argparse.Namespace(**{
        **vars(args),
        "input": query_output,
        "output": _first_defined(args.retrieval_output, args.output),
        "concurrency": _first_defined(args.retrieval_concurrency, args.concurrency),
    })
    return resolve_retrieval_config(retrieval_args, config)


def _run_all(args: argparse.Namespace) -> int:
    """Run both stages, retrieving from the freshly written query artifact."""
    config = load_config_file(args.config)
    generation_config = _all_generation_config(args, config)
    query_artifact = _generate_artifact(generation_config)
    retrieval_config = _all_retrieval_config(args, config, generation_config.output_path)
    retrieval_artifact = _retrieve_artifact(retrieval_config, args.dataset)
    _print_union_metrics(retrieval_artifact)
    if args.dataset:
        _print_annotated_metrics(retrieval_artifact["annotated_metrics"])

    generation_summary = query_artifact["summary"]
    retrieval_metrics = retrieval_artifact["metrics"]
    print(
        "All stages complete: "
        f"method={generation_config.method} "
        f"generated={generation_summary['successful_samples']}/{generation_summary['total_samples']} "
        f"retrieved={retrieval_metrics['successful_samples']}/{retrieval_metrics['total_samples']} "
        f"{_format_recalls(retrieval_metrics)} "
        f"query_output={generation_config.output_path} "
        f"result_output={retrieval_config.output_path}"
    )
    return 0


def _retry_until_success(args: argparse.Namespace) -> int:
    """Retry only retrieval errors, persisting merged results after every round."""
    config_file = load_config_file(args.config)
    if args.stage == "all":
        generation = _all_generation_config(args, config_file)
        config = _all_retrieval_config(args, config_file, generation.output_path)
    else:
        config = resolve_retrieval_config(args, config_file)
    while True:
        artifact = _load_json(config.output_path, "retrieval result")
        pending = sum(_has_retrieval_error(record) for record in artifact["records"])
        if not pending:
            print("No retrieval errors remain.", flush=True)
            return 0
        print(f"{pending} samples have retrieval errors; retrying in {args.internal_time:g} seconds.", flush=True)
        time.sleep(args.internal_time)
        artifact = _retrieve_artifact(config, args.dataset, retry_errors=config.output_path)
        _print_retrieval_result(config, artifact)


def main(argv: Sequence[str] | None = None, *, forced_stage: str | None = None) -> int:
    args = parse_args(argv, forced_stage=forced_stage)
    try:
        if args.stage == "metrics":
            return _run_metrics(args)
        if args.stage == "generate":
            return _run_generate(args)
        result = _run_retrieve(args) if args.stage == "retrieve" else _run_all(args)
        if result or args.internal_time is None:
            return result
        return _retry_until_success(args)
    except (ValueError, RuntimeError) as exc:
        print(f"{args.stage.capitalize()} stage failed to start or save results: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
