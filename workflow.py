"""Shared execution, artifact I/O and prompt binding for the two workflows."""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Sequence, TypeVar

Item = TypeVar("Item")
Result = TypeVar("Result")


def read_json(path: str | Path, description: str | None = None) -> Any:
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if description is None:
            raise
        if isinstance(exc, FileNotFoundError):
            message = f"{description} does not exist: {source}"
        elif isinstance(exc, OSError):
            message = f"could not read {description}: {source}: {exc}"
        else:
            message = f"{description} is not valid JSON: {source}: {exc}"
        raise ValueError(message) from exc


def save_json(path: str | Path, value: Any) -> None:
    """Write next to the destination, then atomically replace it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                prefix=f".{target.name}.", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def render_prompt(template: str, **bindings: str) -> str:
    """Substitute only named placeholders, without reinterpreting inserted text."""
    pattern = "|".join(re.escape("{" + name + "}") for name in bindings)
    return re.sub(pattern, lambda match: bindings[match[0][1:-1]], template) if pattern else template


def run_batch(
    items: Sequence[Item],
    work: Callable[[Item], Result],
    concurrency: int,
    *,
    stage: str | None = None,
    succeeded: Callable[[Result], bool] = lambda result: True,
    cached: Callable[[Result], bool] = lambda result: False,
) -> list[Result]:
    """Run work concurrently, report completions, and return in input order."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    total = len(items)
    successes = cache_hits = 0

    def report(completed):
        percent = 100 if total == 0 else completed / total * 100
        print(f"\r[{stage}] {completed}/{total} ({percent:5.1f}%) "
              f"success={successes} failed={completed - successes} cached={cache_hits}",
              end="\n" if completed == total else "", file=sys.stderr, flush=True)

    def record(completed, result):
        nonlocal successes, cache_hits
        if stage:
            successes += succeeded(result)
            cache_hits += cached(result)
            report(completed)

    if stage:
        report(0)
    if not total:
        return []
    if concurrency == 1:
        results = []
        for completed, item in enumerate(items, 1):
            result = work(item)
            results.append(result)
            record(completed, result)
        return results

    ordered = {}
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(work, item): index for index, item in enumerate(items)}
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            ordered[futures[future]] = result
            record(completed, result)
    return [ordered[index] for index in range(total)]
