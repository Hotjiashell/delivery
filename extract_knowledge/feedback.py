"""Retrieval and quality gates for extracted knowledge; IDs stay in local traces."""
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from extract_knowledge.clustering import diverse
from workflow import run_batch


def load_template(path):
    template = Path(path).read_text(encoding="utf-8")
    if "{knowledge}" not in template:
        raise ValueError("反馈提示词模板必须包含 {knowledge}")
    if "{dialogue}" not in template:
        template += "\n当前对话：\n{dialogue}"
    return template


def _test_dialogues(records, knowledge, model, evaluator, settings, stage):
    from query_rewrite.evaluate import DialogueSample, QueryGenerationRunner
    from query_rewrite.gen_query import MultiQueryGenerator

    class Generator(MultiQueryGenerator):
        def generate_queries(self, dialogue):
            response = model.task("feedback_query", {"knowledge": knowledge, "chat_content": dialogue})
            if response["status"] != "success":
                raise ValueError("query_generation_failed")
            return response["result"]["queries"]

    runner = QueryGenerationRunner(Generator())

    def test(row):
        generated = runner.generate_sample(DialogueSample(0, None, row["chat_content"], row["expected_case_id"]))
        evaluation = evaluator.evaluate_query(generated)
        rank = evaluation["matched_rank"]
        result = {
            "record_id": row["id"], "expected_case_id": row["expected_case_id"],
            "queries": generated.queries or [], "hit": rank is not None and rank <= settings["top_k"],
            "retrieved": evaluation["retrieval_trace"], "evaluation": evaluation,
        }
        if evaluation["retrieval_status"] != "success":
            result["error"] = "query_or_retrieval_failed"
        return result

    return run_batch(records, test, settings["concurrency"], stage=stage,
                     succeeded=lambda result: "error" not in result)


def _revision_input(cluster, current, existing, tests, review):
    # Share the ten-dialogue budget across examples and retrieval misses.
    by_id = {test["record_id"]: test for test in tests}
    records = cluster["records"]
    missed = [row for row in records if row["id"] in by_id and not by_id[row["id"]]["hit"]]
    failures = diverse(missed, 10)
    failure_ids = {row["id"] for row in failures}
    examples = diverse([row for row in records if row["id"] not in failure_ids], 10 - len(failures))

    def example(row):
        return {
            "chat_content": row["chat_content"], "gt_case_title": row["gt_case_title"],
            "queries": by_id.get(row["id"], row).get("queries", []),
        }

    data = {
        **{name: cluster[name] for name in ("relations", "relation_members") if name in cluster},
        "keyword": cluster["keyword"], "desc": cluster["desc"], "knowledge": current["knowledge"],
        "existing_knowledge": existing, "examples": [example(row) for row in examples],
        "retrieval_failures": [
            {**example(row), "retrieved_titles": [item["case_title"] for item in by_id[row["id"]]["retrieved"]]}
            for row in failures
        ],
    }
    if not review["approved"]:
        data["review"] = review["reason"]
    return data


def _review_round(current, cluster, review_examples, model, reviewer, evaluator, settings, existing, stage):
    review = reviewer.task("feedback_review", {"knowledge": current["knowledge"], "examples": review_examples})
    approved = review["status"] == "success" and review["result"]["approved"]
    tests = []
    if approved:
        knowledge = "\n".join(part for part in (existing, current["knowledge"]) if part.strip())
        tests = _test_dialogues(cluster["records"], knowledge, model, evaluator, settings, stage)
    recall = sum(test["hit"] for test in tests) / len(tests) if tests else None
    failed = review["status"] != "success" or any("error" in test for test in tests)
    passed = not failed and recall is not None and recall >= settings["min_recall"]
    outcomes = {
        "knowledge": current["knowledge"], "review": review, "tests": tests, "recall": recall,
        "retrieval_status": "completed" if approved else "skipped", "passed": passed,
    }
    return outcomes, failed


def _refine_entry(entry, cluster, model, reviewer, evaluator, settings, existing, checkpoint, stage):
    current = dict(entry)
    history = {"cluster_id": entry["cluster_id"], "rounds": []}
    review_examples = [{name: row[name] for name in ("chat_content", "gt_case_title")}
                       for row in cluster["records"]]
    max_rounds = settings["max_rounds"]
    for iteration in range(1, max_rounds + 1):
        prefix = f"{stage} 第 {iteration}/{max_rounds} 轮"
        print(f"[{prefix}] 评审中", file=sys.stderr, flush=True)
        outcome, failed = _review_round(current, cluster, review_examples, model, reviewer,
                                        evaluator, settings, existing, f"{prefix} retrieve")
        history["rounds"].append(outcome)
        checkpoint(history)
        recall = outcome["recall"]
        if outcome["passed"]:
            validation = {"passed": True, "recall": recall, "rounds": iteration}
            break
        if failed or iteration == max_rounds:
            validation = {"passed": False, "recall": recall}
            break
        data = _revision_input(cluster, current, existing, outcome["tests"], outcome["review"]["result"])
        print(f"[{prefix}] 修改知识中", file=sys.stderr, flush=True)
        revised = model.task("feedback_revise", data)
        outcome["revision"] = revised
        checkpoint(history)
        if revised["status"] != "success":
            validation = {"passed": False, "error": "revision_failed"}
            break
        current.pop("reason", None)
        current.update({name: revised["result"][name] for name in ("knowledge", "reason")
                        if name in revised["result"]})
    return {**current, "validation": validation}, history


def _failed_model_tasks(history):
    return sum(
        (round_["review"]["status"] != "success")
        + (round_.get("revision", {}).get("status", "success") != "success")
        + sum(test["evaluation"]["query_status"] != "success" for test in round_["tests"])
        for round_ in history["rounds"]
    )


def refine(entries, clusters, model, reviewer, settings, existing, save, out, retrieve=None):
    """Return retained entries, the rejection count and the failed model task count."""
    from query_rewrite.evaluate import RetrievalEvaluator, SearchRetriever

    limit = settings.get("max_entries", 0)
    selected = entries[:limit] if limit else entries
    skipped = [{**entry, "validation": {"passed": None, "skipped": True, "reason": "outside_feedback_limit"}}
               for entry in entries[len(selected):]]
    save(out / "feedback_skipped_knowledge.json", skipped)
    template = settings.get("query_template") or load_template(settings["prompt_file"])
    model.feedback_query_template = template
    if "existing_knowledge" in settings:
        existing = settings["existing_knowledge"]
    elif "knowledge_file" in settings:
        existing = Path(settings["knowledge_file"]).read_text(encoding="utf-8")
    fusion = settings.get("fusion_method", "round_robin")
    save(out / "feedback_evaluation_settings.json", {
        "prompt_template": template, "existing_knowledge": existing,
        "fusion_method": fusion, "top_k": settings["top_k"], "max_entries": limit,
        "selected_count": len(selected), "skipped_count": len(skipped),
    })

    class CallableRetriever:
        def retrieve(self, query):
            return retrieve(query)

    retriever = CallableRetriever() if retrieve is not None else SearchRetriever(settings["retrieval_url"], settings["timeout"])
    evaluator = RetrievalEvaluator(retriever, fusion_method=fusion, top_k=settings["top_k"], parallel_queries=False)
    lookup = {cluster["id"]: cluster for cluster in clusters}
    accepted, rejected = [], []
    failed_tasks = 0
    progress_dir = Path(mkdtemp(prefix="feedback-progress-", dir=out))
    completed_path = progress_dir / "completed.json"
    current_path = progress_dir / "current.json"
    checkpoint = partial(save, current_path)
    completed_path.touch(mode=0o600)
    with completed_path.open("w", encoding="utf-8") as stream:
        # Leave a readable JSON array between entries. Each append replaces its closing bracket.
        stream.write("[]\n")
        stream.seek(1)
        for index, entry in enumerate(selected, 1):
            cluster = lookup[entry["cluster_id"]]
            stage = f'feedback {index}/{len(selected)} {cluster["keyword"]!r}'
            result, history = _refine_entry(entry, cluster, model, reviewer, evaluator,
                                            settings, existing, checkpoint, stage)
            stream.write("\n" if index == 1 else ",\n")
            json.dump(history, stream, ensure_ascii=False, indent=2)
            next_entry = stream.tell()
            stream.write("\n]\n")
            stream.seek(next_entry)
            current_path.unlink(missing_ok=True)
            failed_tasks += _failed_model_tasks(history)
            (accepted if result["validation"]["passed"] else rejected).append(result)
            print(f"[{stage}] passed={result['validation']['passed']}", file=sys.stderr, flush=True)
    completed_path.replace(out / "08_feedback_results.json")
    progress_dir.rmdir()
    save(out / "feedback_rejected_knowledge.json", rejected)
    return accepted + skipped, len(rejected), failed_tasks
