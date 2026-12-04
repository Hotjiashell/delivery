"""Parallel, checkpointed badcase -> query augmentation knowledge pipeline."""
from __future__ import annotations

import argparse
from concurrent.futures import Future
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from threading import Lock
from traceback import extract_tb
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

# Support both direct CLI execution and package imports.
if __name__ == "__main__" and __spec__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract_knowledge.build_eval_prompt import DEFAULT_TEMPLATE, build_prompt
from extract_knowledge.clustering import diverse, fuse, validate_partition
from extract_knowledge.config import HERE, load_config
from extract_knowledge.embedding import embed_texts, precluster
from extract_knowledge.feedback import refine
from extract_knowledge.research import enrich, expand, normalized as canonical
from query_rewrite.gen_query import QueryGenerationError, extract_queries
from workflow import read_json, render_prompt, run_batch, save_json as save


CLUSTER_FIELDS = ("keyword", "desc", "aliases", "concepts", "relations", "relation_members")


def load_prompts(path):
    """Read editable Markdown sections without formatting literal JSON braces."""
    content = Path(path).read_text(encoding="utf-8")
    sections = re.split(r"^## (keywords|describe|merge|filter|extract|feedback_review|feedback_revise|research)\s*$", content, flags=re.M)
    templates = {}
    for stage, body in zip(sections[1::2], sections[2::2]):
        if stage in templates:
            raise ValueError(f"提示词阶段重复：{stage}")
        if body.count("{input}") != 1:
            raise ValueError(f"提示词 {stage} 必须包含且仅包含一个 {{input}} 占位符")
        templates[stage] = body.strip()
    missing = {"keywords", "describe", "merge", "filter", "extract"} - templates.keys()
    if missing:
        raise ValueError(f"提示词文件缺少阶段：{', '.join(sorted(missing))}")
    return templates


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def text(value):
    return value.strip() if isinstance(value, str) else ""


def _parse_badcase(raw, cases, dialogues):
    if not isinstance(raw, dict):
        raise ValueError("记录必须是对象")
    case_id = str(raw.get("expected_case_id") or "").strip()
    call_sno = raw.get("call_sno")
    dialogue = text(raw.get("chat_content")) or dialogues.get(str(call_sno), "")
    case = cases.get(case_id)
    case = case if isinstance(case, dict) else {}
    title = text(raw.get("gt_case_title")) or text(case.get("case_name"))
    content = text(case.get("text")) or text(raw.get("gt_case_content"))
    if not content:
        raise ValueError("缺少 GT 案例正文，请配置 cases 文件（case_id -> {case_name, text}）")
    if not case_id or not dialogue or not title:
        raise ValueError("缺少 GT ID、对话或 GT 标题；可用 --cases / --dialogues 补齐")
    queries = [text(raw.get("query"))]
    raw_queries = raw.get("queries")
    if isinstance(raw_queries, list):
        queries.extend(map(text, raw_queries))
    return {
        "id": digest([case_id, dialogue]), "call_sno": call_sno, "expected_case_id": case_id,
        "gt_case_title": title, "gt_case_content": content, "chat_content": dialogue,
        "queries": list(dict.fromkeys(query for query in queries if query)),
    }


def load_records(paths, cases=None, dialogues=None):
    cases = cases if isinstance(cases, dict) else {}
    dialogues = dialogues if isinstance(dialogues, dict) else {}
    issues, seen = [], {}
    for path in paths:
        try:
            payload = read_json(path)
            if (not isinstance(payload, dict) or payload.get("artifact_type") != "badcase_report"
                    or not isinstance(payload.get("records"), list)):
                raise ValueError("需要 collect_badcases.py 生成的 badcase_report / records")
        except (OSError, ValueError) as exc:
            issues.append({"source": str(path), "error": str(exc)})
            continue
        for index, raw in enumerate(payload["records"]):
            source = {"file": str(path), "record_index": index}
            try:
                row = _parse_badcase(raw, cases, dialogues)
            except (ValueError, TypeError) as exc:
                issues.append({**source, "error": str(exc)})
                continue
            # Keep a single row per dialogue and GT case, with all source runs and queries.
            previous = seen.get(row["id"])
            if previous is None:
                seen[row["id"]] = {**row, "sources": [source]}
            else:
                previous["sources"].append(source)
                previous["queries"] = list(dict.fromkeys(previous["queries"] + row["queries"]))
    return list(seen.values()), issues


def _validate_research(obj):
    if obj.get("action") == "search":
        if not text(obj.get("query")):
            raise ValueError("research search 需要 query")
    elif obj.get("action") == "summarize":
        if not text(obj.get("desc")) or not isinstance(obj.get("relations"), list):
            raise ValueError("research summarize 需要 desc 和 relations")
        for r in obj['relations']:
            if not isinstance(r, dict) or any(not text(r.get(k)) for k in ('source', 'target', 'description')):
                raise ValueError("关联需要 source/target/description")
    else:
        raise ValueError("research action 必须为 search/summarize")


def _validate_keywords(obj):
    items = obj.get("keywords")
    if isinstance(items, str):
        if not text(obj.get("reason")):
            raise ValueError("关键词需要非空 reason")
        return {"keywords": [{"keyword": items.strip(), "reason": obj["reason"]}] if items.strip() else []}
    if not isinstance(items, list):
        raise ValueError("keywords 必须为数组")
    if len(items) > 1:
        raise ValueError("每个 GT 案例最多抽取一个关键词")
    for item in items:
        if not isinstance(item, dict) or not text(item.get("keyword")) or not text(item.get("reason")):
            raise ValueError("每个关键词必须包含非空 keyword / reason")
    return obj


def validate(stage, obj):
    if not isinstance(obj, dict):
        raise ValueError("模型必须输出 JSON 对象")
    if stage == "research":
        _validate_research(obj)
    elif stage == "feedback_query":
        queries = obj.get("queries")
        if not isinstance(queries, list) or not 1 <= len(queries) <= 3 or any(not text(q) for q in queries):
            raise ValueError("queries 需要1～3条非空字符串")
    elif stage == "feedback_review":
        if type(obj.get("approved")) is not bool or not text(obj.get("reason")):
            raise ValueError("评审需要 approved 布尔值和非空 reason")
    elif stage == "keywords":
        return _validate_keywords(obj)
    elif stage == "describe":
        if not text(obj.get("desc")):
            raise ValueError("描述解释需要非空 desc")
    elif stage == "merge":
        if not isinstance(obj.get("groups"), list):
            raise ValueError("融合结果需要 groups 数组")
    elif stage == "filter":
        if type(obj.get("covered")) is not bool or not text(obj.get("reason")):
            raise ValueError("过滤结果需要 covered 布尔值及 reason")
        if obj["covered"] and not text(obj.get("matched_knowledge")):
            raise ValueError("已覆盖必须引用 matched_knowledge")
    elif stage in ("extract", "feedback_revise"):
        if not text(obj.get("knowledge")):
            raise ValueError("抽取缺少非空字符串 knowledge")
        if "reason" in obj and not text(obj["reason"]):
            raise ValueError("抽取 reason 如提供必须为非空字符串")
    else:
        raise ValueError(f"未知模型阶段：{stage}")
    return obj


def parse_result(stage, raw, data):
    """Stages permitting analysis use the last fenced JSON as the final answer."""
    if stage == "feedback_query":
        return validate(stage, {"queries": extract_queries(raw)})
    if stage in ("keywords", "merge", "extract", "feedback_review", "feedback_revise", "research"):
        blocks = re.findall(r"```(?:json)?[ \t]*\r?\n(.*?)```", raw, flags=re.I | re.S)
        content = blocks[-1].strip() if blocks else raw.strip()
    else:
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    return check_result(stage, validate(stage, json.loads(content)), data)


def check_result(stage, result, data):
    if stage == "research":
        if result['action'] == 'search' and not data['can_search']:
            raise ValueError('调研预算耗尽，必须 summarize')
        known = {canonical(w) for w in data['known_keywords']}
        for r in result.get('relations', []):
            if canonical(r['source']) != canonical(data['keyword']) or canonical(r['target']) not in known or canonical(r['source']) == canonical(r['target']):
                raise ValueError('关联 source 须为当前词，target 须为其他已抽取关键词')
    if stage == "merge":
        validate_partition(result, data["keywords"])
    return result


MODEL_FIELDS = {
    "research": ("keyword", "known_keywords", "cases", "previous_queries", "can_search"),
    "feedback_query": ("knowledge", "chat_content"),
    "feedback_review": ("knowledge", "examples"),
    "feedback_revise": ("keyword", "desc", "relations", "relation_members", "knowledge",
                        "existing_knowledge", "examples", "review", "retrieval_failures"),
    "keywords": ("gt_case_title", "records"),
    "describe": ("gt_case_title", "gt_case_content", "keyword"),
    "merge": ("keywords",),
    "filter": ("keyword", "desc", "existing_knowledge", *CLUSTER_FIELDS[2:]),
    "extract": (*CLUSTER_FIELDS, "examples"),
}
REQUIRED_MODEL_FIELDS = {
    stage: MODEL_FIELDS[stage] for stage in ("research", "describe", "merge")
}
REQUIRED_MODEL_FIELDS["extract"] = ("examples",)
EXAMPLE_FIELDS = ("chat_content", "gt_case_title")
MODEL_RECORD_FIELDS = {
    "research": {"cases": ("title", "content")},
    "keywords": {"records": ("chat_content", "queries")},
    "extract": {"examples": (*EXAMPLE_FIELDS, "queries")},
    "feedback_review": {"examples": EXAMPLE_FIELDS},
    "feedback_revise": {"examples": (*EXAMPLE_FIELDS, "queries"),
                        "retrieval_failures": (*EXAMPLE_FIELDS, "queries", "retrieved_titles")},
}


def model_input(stage, data):
    """Whitelist semantic fields at the model boundary; retain metadata locally."""
    if stage not in MODEL_FIELDS:
        raise ValueError(f"未知模型阶段：{stage}")
    if stage == "keywords":
        data = {"gt_case_title": "", "records": [], **data}
    required = REQUIRED_MODEL_FIELDS.get(stage, ())
    payload = {name: data[name] for name in MODEL_FIELDS[stage] if name in data or name in required}
    for name, fields in MODEL_RECORD_FIELDS.get(stage, {}).items():
        if name not in payload:
            continue
        if stage in ("research", "keywords", "extract"):
            payload[name] = [{field: row[field] for field in fields} for row in payload[name]]
        else:
            payload[name] = [{field: row[field] for field in fields if field in row} for row in payload[name]]
    if stage == "filter" and data.get("desc"):
        payload["keyword"] = data["keyword"] + "：" + data["desc"]
    return payload


_inflight_calls = {}
_inflight_lock = Lock()


class Model:
    def __init__(self, args, llm, *, required_prompts=()):
        from openai import APIError, OpenAI
        self.args = args
        self.templates = load_prompts(args.prompts_file)
        missing = set(required_prompts) - self.templates.keys()
        if missing:
            raise ValueError(f"提示词文件缺少阶段：{', '.join(sorted(missing))}")
        self._api_error = APIError
        self._api_key = llm["api_key"]
        self.model = llm["model_name"]
        self.client = OpenAI(base_url=llm["base_url"], api_key=llm["api_key"],
                             timeout=args.timeout, max_retries=0)
        self.identity = {k: llm[k] for k in ("base_url", "model_name", "temperature")}

    def task(self, stage, data):
        data = model_input(stage, data)
        if stage == "feedback_query":
            prompt = render_prompt(self.feedback_query_template, knowledge=data["knowledge"],
                                   dialogue=data["chat_content"])
        else:
            prompt = render_prompt(self.templates[stage], input=json.dumps(data, ensure_ascii=False))
        key = digest([stage, prompt, self.identity, self.args.max_tokens])
        path = Path(self.args.output_dir) / "calls" / stage / f"{key}.json"
        checkpoint = path.resolve()
        with _inflight_lock:
            future = _inflight_calls.get(checkpoint)
            leader = future is None
            if leader:
                future = _inflight_calls[checkpoint] = Future()
        if not leader:
            return deepcopy(future.result())

        try:
            trace = self._run_task(path, key, stage, prompt, data)
        except BaseException as exc:
            future.set_exception(exc)
            raise
        else:
            future.set_result(trace)
            return trace
        finally:
            with _inflight_lock:
                del _inflight_calls[checkpoint]

    def _run_task(self, path, key, stage, prompt, data):
        cached = self._read_checkpoint(path, stage, data)
        if self.args.resume and cached is not None:
            return cached
        trace = {"stage": stage, "key": key, "prompt": prompt, "input": data,
                 "configuration": self.identity, "attempts": [], "status": "failed"}
        for attempt in range(self.args.retries + 1):
            result, detail = self._attempt(stage, prompt, data)
            trace["attempts"].append(detail)
            if result is not None:
                trace.update(status="success", result=result)
            # Keep the last valid checkpoint if an explicit refresh fails.
            if result is not None or cached is None:
                save(path, trace)
            if result is not None or detail.get("error_category") == "internal":
                break
            if attempt < self.args.retries:
                time.sleep(min(20, 2 ** attempt) + random.random())
        return trace

    def _read_checkpoint(self, path, stage, data):
        try:
            cached = read_json(path)
            if cached["status"] == "success":
                result = check_result(stage, validate(stage, cached["result"]), data)
                return {**cached, "result": result, "cached": True}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _attempt(self, stage, prompt, data):
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}],
                temperature=self.identity["temperature"], max_tokens=self.args.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        except self._api_error as exc:
            return None, {"response": None, "error_type": type(exc).__name__,
                          "error": "模型 API 调用失败", "error_category": "api"}
        except Exception as exc:
            return None, {"response": None, **_internal_error(exc, self._api_key)}

        raw = None
        try:
            if not response.choices:
                raise ValueError("模型未返回候选答案")
            choice = response.choices[0]
            raw = choice.message.content
            if choice.finish_reason == "length":
                raise ValueError("模型输出被截断，调大 --max-tokens")
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("模型返回空内容")
            return parse_result(stage, raw, data), {"response": raw}
        except (ValueError, QueryGenerationError) as exc:
            return None, {"response": raw, "error_type": type(exc).__name__, "error": str(exc),
                          "error_category": "invalid_response"}
        except Exception as exc:
            return None, {"response": raw, **_internal_error(exc, self._api_key)}


def _internal_error(exc, api_key=None):
    frame = extract_tb(exc.__traceback__)[-1]
    message = str(exc)
    if isinstance(api_key, str) and api_key:
        message = message.replace(api_key, "[redacted]")
    return {"error_type": type(exc).__name__, "error": message, "error_category": "internal",
            "location": f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})"}


def parallel(stage, tasks, model, concurrency, output):
    def call(task):
        try:
            return model.task(stage, task)
        except OSError:
            # An artifact write failure must reach the CLI.
            raise
        except Exception as exc:
            return {"status": "failed", **_internal_error(exc), "input": task}

    results = run_batch(tasks, call, concurrency, stage=stage,
                        succeeded=lambda result: result["status"] == "success",
                        cached=lambda result: bool(result.get("cached")))
    save(output, results)
    return results


def _load_inputs(args, out):
    knowledge = Path(args.knowledge).read_text(encoding="utf-8")
    cases = read_json(args.cases) if args.cases else None
    dialogues = None
    if args.dialogues:
        dialogues = {str(r.get("call_sno")): text(r.get("chat_content")) for r in read_json(args.dialogues) if isinstance(r, dict)}
    paths = sorted({str(Path(p).resolve()) for p in args.badcases})
    records, issues = load_records(paths, cases, dialogues)
    save(out / "01_records.json", records)
    save(out / "input_issues.json", issues)
    if not records:
        raise ValueError("没有有效 badcase，详见 input_issues.json")
    save(out / "existing_knowledge.json", {"source": args.knowledge, "content": knowledge})
    return records, issues, paths, knowledge


def _cluster_by_gt(records, out):
    groups = {}
    for row in records:
        groups.setdefault(row["expected_case_id"], []).append(row)
    gt_groups = [{"case_id": k, "count": len(v), "records": v} for k, v in sorted(groups.items())]
    save(out / "02_gt_clusters.json", gt_groups)
    return groups, gt_groups


def _keyword_tasks(gt_groups, batch_size, out):
    tasks = []
    for group in gt_groups:
        selected = group["records"]
        if len(selected) > batch_size:
            selected = random.Random(digest([group["case_id"], selected])).sample(selected, batch_size)
        tasks.append({"case_id": group["case_id"], "gt_case_title": group["records"][0]["gt_case_title"],
                      "records": selected})
    save(out / "02_keyword_tasks.json", tasks)
    return tasks


def _description_tasks(tasks, keyword_results, groups, out):
    describe_tasks, rejected = [], []
    for task, response in zip(tasks, keyword_results):
        if response["status"] != "success":
            rejected.append({"case_id": task["case_id"], "stage": "keywords", "reason": "keyword_task_failed"})
            continue
        if not response["result"]["keywords"]:
            rejected.append({"case_id": task["case_id"], "stage": "keywords", "reason": "no_keyword"})
            continue
        for item in response["result"]["keywords"]:
            row = groups[task["case_id"]][0]
            describe_tasks.append({"case_id": task["case_id"], "keyword": item["keyword"],
                                   "reason": item["reason"], "gt_case_title": row["gt_case_title"],
                                   "gt_case_content": row["gt_case_content"]})
    save(out / "03_description_tasks.json", describe_tasks)
    return describe_tasks, rejected


def _research_keywords(tasks, groups, model, args, out):
    if not args.research.get("enabled"):
        return {}
    embedding_lock = Lock()

    def research_embed(texts):
        with embedding_lock:
            vectors, failures = embed_texts(texts, args, save, read_json, digest,
                                            namespace="research_embedding")
        if failures or any(word not in vectors for word in texts):
            raise ValueError("research candidate embedding failed")
        return vectors

    return enrich(tasks, groups, model, args.research, canonical, save, out, embed=research_embed)


def _describe_keywords(describe_tasks, research_results, execute, out):
    # Research succeeds once per normalized keyword; others use the ordinary GT definition.
    ordinary = [task for task in describe_tasks
                if research_results.get(canonical(task['keyword']), {}).get('status') != 'success']
    ordinary_results = execute('describe', ordinary, output=out / '03_ordinary_description_results.json')
    fallback = iter(ordinary_results)
    description_results = []
    for task in describe_tasks:
        researched = research_results.get(canonical(task['keyword']))
        if researched and researched['status'] == 'success':
            description_results.append({'status': 'success', 'result': {'desc': researched['result']['desc']},
                                        'description_method': 'research'})
        else:
            description_results.append(next(fallback))
    save(out / '03_description_results.json', description_results)
    relations = [r for response in research_results.values() if response['status'] == 'success'
                 for r in response['result']['relations']]
    save(out / '03_keyword_relations.json', relations)
    return description_results, relations


def _cluster_keywords(describe_tasks, description_results, groups, rejected, out):
    clusters = {}
    for task, response in zip(describe_tasks, description_results):
        if response["status"] != "success":
            rejected.append({"case_id": task["case_id"], "keyword": task["keyword"],
                             "stage": "describe", "reason": "description_task_failed"})
            continue
        keyword = text(task["keyword"])
        description = response["result"]["desc"]
        # Model wording may differ from the title; associate the whole GT group.
        matching = groups[task["case_id"]]
        key = canonical(keyword)
        cluster = clusters.setdefault(key, {"keyword": keyword, "records": {}, "descriptions": [], "keyword_evidence": []})
        if description not in cluster["descriptions"]:
            cluster["descriptions"].append(description)
        cluster["keyword_evidence"].append({"case_id": task["case_id"], "desc": description,
                                            "dialogue_count": len(matching), "reason": task["reason"]})
        for row in matching:
            cluster["records"][row["id"]] = row
    ordered = []
    for key, cluster in clusters.items():
        evidence = cluster["keyword_evidence"]
        max_count = max(item["dialogue_count"] for item in evidence)
        candidates = [item for item in evidence if item["dialogue_count"] == max_count]
        # Stable random tie-breaking avoids changing downstream caches on resume.
        selected = random.Random(digest([key, candidates])).choice(candidates)
        cluster["desc"] = selected["desc"]
        cluster["description_source"] = {"case_id": selected["case_id"], "dialogue_count": max_count}
        cluster["concept"] = cluster["keyword"] + "：" + cluster["desc"]
        cluster["records"] = list(cluster["records"].values())
        cluster["count"] = len(cluster["records"])
        cluster["gt_case_count"] = len({r["expected_case_id"] for r in cluster["records"]})
        cluster["id"] = digest(key)[:16]
        ordered.append(cluster)
    ordered.sort(key=lambda c: (-c["count"], canonical(c["keyword"])))
    save(out / "04_keyword_clusters.json", ordered)
    save(out / "rejected_keywords.json", rejected)
    return ordered


def _merge_clusters(ordered, relations, args, execute, out):
    precluster_config = {"method": "embedding", "similarity_threshold": args.precluster_similarity_threshold}
    candidate_groups, edges, embedding_failures = precluster(ordered, args, save, read_json, digest)
    save(out / "04_merge_candidates.json", {"configuration": precluster_config, "groups": candidate_groups, "edges": edges})
    merge_tasks = [{"keywords": words} for words in candidate_groups]
    merged_results = execute("merge", merge_tasks, output=out / "04_merge_results.json")
    merged = fuse(ordered, merge_tasks, merged_results, digest)
    save(out / "04_merged_keyword_clusters.json", merged)
    if args.research.get("enabled"):
        merged = expand(merged, relations, canonical, digest)
        save(out / "04_relation_clusters.json", merged)
    return merged, merged_results, precluster_config, embedding_failures


def _eligible_clusters(merged, args, out):
    eligible = [c for c in merged if c["count"] > args.min_cluster_size]
    low_frequency = [{**c, "discard_reason": f"count <= min_cluster_size ({args.min_cluster_size}) after merge"}
                     for c in merged if c["count"] <= args.min_cluster_size]
    save(out / "low_frequency_clusters.json", low_frequency)
    save(out / "04_eligible_keyword_clusters.json", eligible)
    print(f"[cluster-size after merge] total={len(merged)} retained={len(eligible)} "
          f"discarded={len(low_frequency)} threshold={args.min_cluster_size}", file=sys.stderr)
    return eligible, len(low_frequency)


def _cluster_prompt_fields(cluster):
    return {name: cluster[name] for name in CLUSTER_FIELDS if name in cluster}


def _filter_clusters(eligible, knowledge, execute, out):
    tasks = [{**_cluster_prompt_fields(cluster), "existing_knowledge": knowledge} for cluster in eligible]
    filters = execute("filter", tasks, output=out / "05_filter_results.json")
    kept, excluded, unresolved = [], [], []
    for cluster, response in zip(eligible, filters):
        if response["status"] != "success":
            unresolved.append(cluster)
        elif response["result"]["covered"]:
            excluded.append({**cluster, "filter": response["result"]})
        else:
            kept.append(cluster)
    save(out / "06_retained_clusters.json", kept)
    save(out / "covered_clusters.json", excluded)
    save(out / "filter_failed_clusters.json", unresolved)
    return kept, filters, len(excluded)


def _extract_entries(kept, max_examples, execute, out):
    extract_tasks = [
        {**_cluster_prompt_fields(cluster), "cluster_id": cluster["id"],
         "examples": diverse(cluster["records"], max_examples)}
        for cluster in kept
    ]
    extracted = execute("extract", extract_tasks, output=out / "07_extraction_results.json")
    entries = [
        {**response["result"], **_cluster_prompt_fields(cluster), "cluster_id": cluster["id"],
         "cluster_count": cluster["count"], "gt_case_count": cluster["gt_case_count"],
         "example_ids": [row["id"] for row in task["examples"]]}
        for cluster, task, response in zip(kept, extract_tasks, extracted)
        if response["status"] == "success"
    ]
    return entries, extracted


def _verify_entries(entries, kept, model, args, knowledge, out):
    settings = args.feedback
    enabled = settings.get("enabled", False)
    selected = skipped = rejected = model_failures = 0
    if enabled:
        reviewer = Model(args, args.review_llm)
        save(out / "feedback_prompt_templates.json",
             {name: model.templates[name] for name in ("feedback_review", "feedback_revise")})
        save(out / "knowledge_initial.json", entries)
        limit = settings.get("max_entries", 0)
        selected = min(limit, len(entries)) if limit else len(entries)
        skipped = len(entries) - selected
        entries, rejected, model_failures = refine(entries, kept, model, reviewer, settings, knowledge, save, out)
    return entries, {
        "feedback_enabled": enabled, "feedback_selected_count": selected,
        "feedback_skipped_count": skipped, "feedback_rejected_count": rejected,
        "failed_feedback_model_tasks": model_failures,
    }


def _write_final(entries, summary, out):
    final_dir = out / "final"
    save(final_dir / "knowledge.json", entries)
    (final_dir / "knowledge.txt").write_text("\n".join(f"{i}. {r['knowledge'].strip()}" for i, r in enumerate(entries, 1)) + "\n", encoding="utf-8")
    save(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    prompt = build_prompt(out, DEFAULT_TEMPLATE, k=10)
    print(f"知识条目：{final_dir / 'knowledge.txt'}")
    print(f"评估提示词：{prompt}")
    return 1 if summary["partial"] else 0


def run(args, llm):
    args = argparse.Namespace(**{"feedback": {}, "research": {}, **vars(args)})
    out = Path(args.output_dir)
    args.output_dir = out
    out.mkdir(parents=True, exist_ok=True)
    records, issues, paths, knowledge = _load_inputs(args, out)
    groups, gt_groups = _cluster_by_gt(records, out)
    feedback_enabled = args.feedback.get("enabled", False)
    required = ["feedback_review", "feedback_revise"] if feedback_enabled else []
    if args.research.get("enabled"):
        required.append("research")
    model = Model(args, llm, required_prompts=required)
    save(out / "prompt_templates.json", model.templates)
    execute = partial(parallel, model=model, concurrency=args.concurrency)

    tasks = _keyword_tasks(gt_groups, args.keyword_batch_size, out)
    keywords = execute("keywords", tasks, output=out / "03_keyword_results.json")
    description_tasks, rejected = _description_tasks(tasks, keywords, groups, out)
    research = _research_keywords(description_tasks, groups, model, args, out)
    descriptions, relations = _describe_keywords(description_tasks, research, execute, out)
    clusters = _cluster_keywords(description_tasks, descriptions, groups, rejected, out)
    merged, merges, precluster_config, embedding_failures = _merge_clusters(clusters, relations, args, execute, out)
    eligible, low_frequency_count = _eligible_clusters(merged, args, out)
    kept, filters, covered_count = _filter_clusters(eligible, knowledge, execute, out)
    entries, extractions = _extract_entries(kept, args.max_examples, execute, out)
    entries, feedback_summary = _verify_entries(entries, kept, model, args, knowledge, out)

    model_failures = sum(result["status"] != "success"
                         for batch in (keywords, descriptions, merges, filters, extractions)
                         for result in batch)
    model_failures += sum(round_["status"] != "success" for result in research.values()
                          for round_ in result["rounds"])
    research_failures = sum(result["status"] != "success" for result in research.values())
    candidate_failures = sum(result["candidate_embedding_failed"] for result in research.values())
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(), "input_files": paths,
        "record_count": len(records), "input_issue_count": len(issues), "gt_cluster_count": len(groups),
        "description_task_count": len(description_tasks), "keyword_cluster_count": len(clusters),
        "merge_candidate_group_count": len(merges), "merged_keyword_cluster_count": len(merged),
        "min_cluster_size": args.min_cluster_size, "low_frequency_cluster_count": low_frequency_count,
        "eligible_keyword_cluster_count": len(eligible), "covered_cluster_count": covered_count,
        "retained_cluster_count": len(kept), "knowledge_count": len(entries),
        "failed_model_tasks": model_failures + feedback_summary["failed_feedback_model_tasks"],
        "failed_research_tasks": research_failures, "research_candidate_embedding_failure_count": candidate_failures,
        "failed_embedding_batches": embedding_failures, **feedback_summary,
        "partial": bool(model_failures or issues or research_failures or candidate_failures
                        or embedding_failures or feedback_summary["feedback_rejected_count"]),
        "concurrency": args.concurrency, "max_examples": args.max_examples,
        "precluster": precluster_config, "llm": model.identity,
    }
    return _write_final(entries, summary, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("badcases", nargs="*", help="一个或多个 collect_badcases.py 输出文件（支持 shell 通配符）")
    parser.add_argument("--feedback-prompt-file", help="反馈验证的 query 提示词模板，含 {knowledge}，可含 {dialogue}")
    parser.add_argument("--feedback-knowledge-file", help="反馈验证时使用的已有知识文本")
    parser.add_argument("--feedback-max-entries", type=int, help="仅对排名前 N 条知识执行反馈验证，0 表示全部")
    parser.add_argument("--knowledge", help="只包含已有知识条目的独立文本文件，可为空")
    parser.add_argument("--prompts-file", help="阶段提示词 Markdown 文件，含关键词、描述、融合、过滤、抽取及启用的反馈评审、修改和调研阶段")
    parser.add_argument("--cases", help="案例映射 JSON，按 GT ID 读取 case_name 和 text 正文")
    parser.add_argument("--dialogues", help="可选的原始对话 JSON，按 call_sno 补齐对话")
    parser.add_argument("--output-dir")
    parser.add_argument("--config", default=str(HERE / "config.json"), help="配置文件，默认 extract_knowledge/config.json")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--api-key")
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--retries", type=int, default=None, help="首次失败后的重试次数")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--keyword-batch-size", type=int, default=None)
    parser.add_argument("--precluster-similarity-threshold", type=float)
    parser.add_argument("--min-cluster-size", type=int, help="丢弃去重 badcase 数小于等于此值的关键词簇，默认 1；0 表示不丢弃")
    parser.add_argument("--max-examples", type=int, choices=range(1, 11), default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None, help="复用相同输入/提示词/模型配置的成功调用，重试失败调用")
    args = parser.parse_args(argv)
    try:
        return run(args, load_config(args))
    except KeyboardInterrupt:
        print("\n运行中断。已落盘的调用可通过 --resume 复用。", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, AttributeError, ImportError) as exc:
        print(f"启动或保存失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
