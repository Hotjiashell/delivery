"""Collect badcases (top-K misses) from a retrieval-evaluation artifact.

Cross-references a case summary file (``case_id -> {"case_name": ..., "text":
...}``) so every miss is annotated with the ground-truth case's title, since
the evaluation artifact's own ``gt_case_title`` is only populated when the
ground-truth case happens to appear in the retrieval trace:

    python collect_badcases.py \
        results/method_v1.json \
        data/case_example.json \
        --output results/badcases.json

Only the compact fields needed for case review are copied into the report;
arbitrary fields such as case content are never propagated.
``gt_case_frequency`` ranks ground-truth cases among the collected badcases
by descending occurrence count and includes their associated conversations.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

# Support both direct CLI execution and package imports.
if __name__ == "__main__" and __spec__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow import read_json
from query_rewrite.evaluate import (
    QUERY_ARTIFACT_TYPE,
    RETRIEVAL_ARTIFACT_TYPE,
    align_annotated_records,
    is_rank_hit,
    normalise_queries,
    write_json_atomically,
)


DEFAULT_CUTOFF = 10


def _load_result_artifact(path: str | Path) -> Mapping[str, Any]:
    source = Path(path)
    payload = read_json(source, "result file")

    if not isinstance(payload, Mapping):
        raise ValueError(f"result file root must be a JSON object: {source}")
    if payload.get("artifact_type") != RETRIEVAL_ARTIFACT_TYPE:
        raise ValueError(f"input is not a '{RETRIEVAL_ARTIFACT_TYPE}' artifact: {source}")
    if not isinstance(payload.get("records"), list):
        raise ValueError(f"result artifact 'records' must be an array: {source}")
    return payload


def _load_query_records(
    result_payload: Mapping[str, Any], results_path: str | Path
) -> dict[int, Mapping[str, Any]]:
    """Load generated-query records referenced by a retrieval artifact.

    Older retrieval artifacts did not copy ``queries`` into each result record,
    but retain the generated-query artifact path in their configuration.
    Missing or unusable references are treated as no fallback data so existing
    result files remain collectible.
    """

    configuration = result_payload.get("configuration")
    source_query_path = configuration.get("source_query_path") if isinstance(configuration, Mapping) else None
    if not isinstance(source_query_path, str) or not source_query_path.strip():
        return {}

    source = Path(source_query_path)
    if source.is_absolute():
        candidates = [source]
    else:
        # Legacy paths were relative to the evaluator's working directory.
        # Try the report's ancestors as well when collecting from another directory.
        candidates = [source, *(parent / source for parent in Path(results_path).resolve().parents)]
    raw_records = _read_referenced_queries(candidates)

    records: dict[int, Mapping[str, Any]] = {}
    for position, item in enumerate(raw_records):
        if not isinstance(item, Mapping):
            continue
        sample_index = item.get("sample_index")
        if not isinstance(sample_index, int) or isinstance(sample_index, bool):
            sample_index = position
        records.setdefault(sample_index, item)
    return records


def _read_referenced_queries(paths: Sequence[Path]) -> list[Any]:
    for path in paths:
        try:
            payload = read_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(payload, Mapping) and payload.get("artifact_type") == QUERY_ARTIFACT_TYPE:
            records = payload.get("records")
            if isinstance(records, list):
                return records
    return []


def load_case_summary(path: str | Path) -> Mapping[str, Any]:
    """Load a ``case_id -> {"case_name": ..., "text": ...}`` lookup table."""

    source = Path(path)
    payload = read_json(source, "case summary file")

    if not isinstance(payload, Mapping):
        raise ValueError(f"case summary file root must be a JSON object: {source}")
    return payload


def _is_miss(record: Mapping[str, Any], cutoff: int) -> bool:
    """A badcase is a successfully-evaluated sample that missed within ``cutoff``.

    Samples whose query generation or retrieval outright failed are excluded:
    those are infrastructure problems, not misses attributable to query quality.
    """

    if record.get("status") != "success":
        return False
    return not is_rank_hit(record.get("matched_rank"), cutoff)


def _normalise_trace(raw_trace: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_trace, list):
        return []
    trace: list[dict[str, Any]] = []
    for item in raw_trace:
        if not isinstance(item, Mapping):
            continue
        case_id = item.get("case_id")
        rank = item.get("rank")
        if case_id is None or isinstance(rank, bool) or not isinstance(rank, int):
            continue
        raw_score = item.get("score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else None
        trace.append(
            {
                "rank": rank,
                "case_id": str(case_id),
                "case_title": str(item.get("case_title") or ""),
                "score": score,
            }
        )
    return sorted(trace, key=lambda entry: entry["rank"])


def _lookup_case_name(case_summary: Mapping[str, Any], case_id: str | None) -> tuple[str | None, bool]:
    """Return ``(gt_case_title, gt_case_found)`` for one ground-truth case ID."""

    if case_id is None:
        return None, False
    entry = case_summary.get(str(case_id))
    if not isinstance(entry, Mapping):
        return None, False
    case_name = entry.get("case_name")
    return (str(case_name) if case_name is not None else None), True


def collect_badcases(
    results_path: str | Path,
    case_summary_path: str | Path,
    *,
    cutoff: int = DEFAULT_CUTOFF,
    retrievable_only: bool = False,
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a report of every top-``cutoff`` miss, with ground-truth titles filled in."""

    if cutoff < 1:
        raise ValueError("cutoff must be greater than zero")
    result_payload = _load_result_artifact(results_path)
    case_summary = load_case_summary(case_summary_path)

    records = result_payload["records"]
    eligible = records
    if retrievable_only:
        if dataset_path is None:
            raise ValueError("--retrievable-only requires --dataset")
        samples = read_json(dataset_path, "annotated dataset")
        eligible = [record for record, sample, _, _ in align_annotated_records(records, samples)
                    if sample["can_retrieve"]]
    misses = list(_missed_records(eligible, results_path, cutoff))
    query_records = {}
    if any(not isinstance(record.get("query"), str) or normalise_queries(record.get("queries")) is None
           for record in misses):
        query_records = _load_query_records(result_payload, results_path)
    badcases = [_build_badcase(record, case_summary, query_records) for record in misses]

    return {
        "schema_version": 1,
        "artifact_type": "badcase_report",
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "results_path": str(results_path),
            "retrievable_only": retrievable_only,
            "dataset_path": str(dataset_path) if dataset_path is not None else None,
            "case_summary_path": str(case_summary_path),
            "cutoff": cutoff,
        },
        "summary": {
            "cutoff": cutoff,
            "total_records": len(records),
            "excluded_can_retrieve_false": len(records) - len(eligible),
            "selected_records": len(eligible),
            "badcase_count": len(badcases),
            "unresolved_gt_case_count": sum(not item["gt_case_found"] for item in badcases),
        },
        "records": badcases,
        "gt_case_frequency": _case_frequency(badcases),
    }


def _missed_records(records, results_path, cutoff):
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {position} in {results_path} must be a JSON object")
        if _is_miss(record, cutoff):
            yield record


def _build_badcase(record, case_summary, query_records):
    sample_index = record.get("sample_index")
    expected_case_id = record.get("expected_case_id")
    query = record.get("query")
    query = query if isinstance(query, str) else None
    queries = normalise_queries(record.get("queries"))
    source = query_records.get(sample_index, {}) if type(sample_index) is int else {}
    # Position alone can match a different dataset when resolving a legacy path.
    if all(record.get(key) is None or source.get(key) in (None, record[key])
           for key in ("expected_case_id", "call_sno", "query")):
        if query is None and isinstance(source.get("query"), str):
            query = source["query"]
        if queries is None:
            queries = normalise_queries(source.get("queries"))
    title, found = _lookup_case_name(case_summary, expected_case_id)
    per_query = record.get("per_query_traces")
    return {
        "sample_index": sample_index,
        "call_sno": record.get("call_sno"),
        "chat_content": record.get("chat_content"),
        "expected_case_id": expected_case_id,
        "query": query,
        "queries": queries,
        "matched_rank": record.get("matched_rank"),
        "retrieval_trace": _normalise_trace(record.get("retrieval_trace")),
        "per_query_traces": [_normalise_trace(trace) for trace in per_query] if isinstance(per_query, list) else [],
        "gt_case_title": title,
        "gt_case_found": found,
    }


def _case_frequency(badcases):
    gt_cases = {}
    for badcase in badcases:
        raw_case_id = badcase["expected_case_id"]
        case_id = str(raw_case_id) if raw_case_id is not None else None
        group = gt_cases.setdefault(case_id, {
            "gt_case_id": case_id, "gt_case_title": badcase["gt_case_title"],
            "frequency": 0, "conversations": [],
        })
        group["frequency"] += 1
        group["conversations"].append({key: badcase[key] for key in ("sample_index", "call_sno", "chat_content")})
    return sorted(gt_cases.values(), key=lambda item: -item["frequency"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect samples that missed within top-K, with ground-truth case titles filled in."
    )
    parser.add_argument("results", help="retrieval_evaluation JSON produced by evaluate.py")
    parser.add_argument("case_summary", help="Case summary JSON mapping case_id -> {case_name, text}")
    parser.add_argument(
        "--cutoff",
        type=int,
        default=DEFAULT_CUTOFF,
        help="Miss cutoff, e.g. 10 for top-10 (default: 10)",
    )
    parser.add_argument("--retrievable-only", action="store_true", help="Only collect samples annotated can_retrieve=true; requires --dataset")
    parser.add_argument("--dataset", help="Annotated dataset used by evaluate.py")
    parser.add_argument("--output", required=True, help="Output JSON report path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = collect_badcases(args.results, args.case_summary, cutoff=args.cutoff,
                                  retrievable_only=args.retrievable_only, dataset_path=args.dataset)
        write_json_atomically(report, args.output)
        summary = report["summary"]
        print(
            "Badcase collection complete: "
            f"total={summary['total_records']} badcases={summary['badcase_count']} "
            f"unresolved_gt_case={summary['unresolved_gt_case_count']} output={args.output}"
        )
        return 0
    except ValueError as exc:
        print(f"Badcase collection failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
