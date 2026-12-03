"""Resolve CLI, JSON and environment settings before running the pipeline."""
from __future__ import annotations

import glob
import math
import os
from pathlib import Path

from extract_knowledge.feedback import load_template
from workflow import read_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN_DEFAULTS = {
    "prompts_file": str(HERE / "prompts.md"), "knowledge": str(HERE / "existing_knowledge.txt"),
    "cases": None, "dialogues": None, "output_dir": None, "concurrency": 16,
    "timeout": 120, "retries": 2, "max_tokens": 4096, "keyword_batch_size": 10,
    "max_examples": 10, "min_cluster_size": 1, "resume": False,
    "precluster_similarity_threshold": 0.85,
}
PATH_SETTINGS = {"prompts_file", "knowledge", "cases", "dialogues", "output_dir"}


def _section(config, name):
    value = config.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须为对象")
    return value


def _path_setting(name, value, *, from_config):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空路径字符串")
    return str(ROOT / value) if from_config else value


def _validate_text(settings, section, *names):
    for name in names:
        value = settings.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{section}.{name} 必须是非空字符串")


def _validate_integers(settings, section, minimums):
    for name, minimum in minimums.items():
        value = settings[name]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{section}.{name} 必须是大于等于 {minimum} 的整数")


def _validate_number(name, value, *, lower, upper=math.inf, include_lower=True):
    if (type(value) not in (int, float) or not lower <= value <= upper
            or value == math.inf or (not include_lower and value == lower)):
        raise ValueError(f"{name} 数值无效")


def _enabled_section(config, name, defaults):
    settings = {"enabled": False, **defaults, **_section(config, name)}
    if type(settings["enabled"]) is not bool:
        raise ValueError(f"{name}.enabled 必须为布尔值")
    return settings


def _expand_badcases(patterns):
    if not isinstance(patterns, list):
        raise ValueError("badcases 必须是非空路径字符串的数组")
    files = []
    for pattern in patterns:
        absolute = _path_setting("badcases", pattern, from_config=True)
        matches = sorted(glob.glob(absolute))
        if not matches:
            raise ValueError(f"badcases 路径或通配符未匹配到文件：{pattern}")
        files.extend(matches)
    return files


def _resolve_run_settings(args, settings):
    unknown = settings.keys() - (RUN_DEFAULTS.keys() | {"badcases"})
    if unknown:
        raise ValueError(f"未知 extract_knowledge 配置项：{', '.join(sorted(unknown))}")
    for name, default in RUN_DEFAULTS.items():
        override = getattr(args, name)
        value = settings.get(name, default) if override is None else override
        if name in PATH_SETTINGS and value is not None:
            value = _path_setting(name, value, from_config=override is None)
        setattr(args, name, value)
    if not args.badcases:
        args.badcases = _expand_badcases(settings.get("badcases", []))
    if not args.badcases or not args.output_dir:
        raise ValueError("请在配置文件 extract_knowledge 中填写 badcases 和 output_dir")
    for name in ("knowledge", "prompts_file"):
        if getattr(args, name) is None:
            raise ValueError(f"{name} 必须是非空路径字符串")
    _validate_integers(vars(args), "extract_knowledge", {
        "concurrency": 1, "retries": 0, "max_tokens": 1, "keyword_batch_size": 1,
        "max_examples": 1, "min_cluster_size": 0,
    })
    if args.max_examples > 10:
        raise ValueError("max_examples 必须在 1～10 之间")
    if type(args.resume) is not bool:
        raise ValueError("resume 必须为布尔值")
    _validate_number("timeout", args.timeout, lower=0, include_lower=False)
    _validate_number("precluster_similarity_threshold", args.precluster_similarity_threshold, lower=-1, upper=1)


def _api_key(settings, section, default_env, fallback=None):
    if settings.get("api_key"):
        return settings["api_key"]
    name = settings.get("api_key_env") or default_env
    if not isinstance(name, str):
        raise ValueError(f"{section}.api_key_env 必须是环境变量名")
    return os.getenv(name) or fallback


def _validate_llm(settings, section):
    _validate_text(settings, section, "base_url", "model_name", "api_key")
    _validate_number(f"{section}.temperature", settings["temperature"], lower=0, upper=2)
    return settings


def _resolve_llm(args, section):
    return _validate_llm({
        "base_url": args.base_url or section.get("base_url") or os.getenv("OPENAI_BASE_URL"),
        "model_name": args.model or section.get("model_name") or os.getenv("OPENAI_MODEL"),
        "api_key": args.api_key or _api_key(section, "llm", "OPENAI_API_KEY"),
        "temperature": section.get("temperature", 0.0),
    }, "llm")


def _resolve_embedding(args, section, llm):
    settings = {
        "base_url": section.get("base_url") or os.getenv("EMBEDDING_BASE_URL"),
        "model_name": section.get("model_name") or os.getenv("EMBEDDING_MODEL"),
        "api_key": _api_key(section, "embedding", "EMBEDDING_API_KEY", llm["api_key"]),
        "batch_size": section.get("batch_size", 32), "concurrency": section.get("concurrency", 4),
        "timeout": section.get("timeout", args.timeout), "retries": section.get("retries", args.retries),
    }
    _validate_text(settings, "embedding", "base_url", "model_name", "api_key")
    _validate_integers(settings, "embedding", {"batch_size": 1, "concurrency": 1, "retries": 0})
    _validate_number("embedding.timeout", settings["timeout"], lower=0, include_lower=False)
    return settings


def _validate_retrieval(settings, section):
    from query_rewrite.search import DEFAULT_RETRIEVAL_URL
    settings.setdefault("retrieval_url", DEFAULT_RETRIEVAL_URL)
    _validate_text(settings, section, "retrieval_url")
    _validate_number(f"{section}.timeout", settings["timeout"], lower=0, include_lower=False)


def _resolve_research(config):
    settings = _enabled_section(config, "research", {
        "top_k": 5, "max_searches": 3, "min_dialogues": 10, "concurrency": 4, "timeout": 30,
    })
    if settings["enabled"]:
        _validate_retrieval(settings, "research")
        _validate_integers(settings, "research", {"top_k": 1, "max_searches": 1, "min_dialogues": 0, "concurrency": 1})
    return settings


def _resolve_feedback(args, config):
    settings = _enabled_section(config, "feedback", {
        "max_entries": 0, "max_rounds": 3, "top_k": 10, "min_recall": 1.0,
        "timeout": 30, "concurrency": args.concurrency, "fusion_method": "round_robin",
    })
    if args.feedback_max_entries is not None:
        settings["max_entries"] = args.feedback_max_entries
    _validate_integers(settings, "feedback", {"max_entries": 0})
    if not settings["enabled"]:
        return settings

    from query_rewrite.evaluate import FUSION_METHODS
    if not isinstance(settings["fusion_method"], str) or settings["fusion_method"] not in FUSION_METHODS:
        raise ValueError("feedback.fusion_method 无效")
    _validate_retrieval(settings, "feedback")
    _validate_integers(settings, "feedback", {"max_rounds": 1, "top_k": 1, "concurrency": 1})
    _validate_number("feedback.min_recall", settings["min_recall"], lower=0, upper=1, include_lower=False)
    for name, override, default in (
        ("prompt_file", args.feedback_prompt_file, str(HERE / "eval_prompt_template.txt")),
        ("knowledge_file", args.feedback_knowledge_file, args.knowledge),
    ):
        configured = settings.get(name)
        settings[name] = _path_setting(f"feedback.{name}", override or configured or default,
                                       from_config=not override and bool(configured))
    settings["query_template"] = load_template(settings["prompt_file"])
    settings["existing_knowledge"] = Path(settings["knowledge_file"]).read_text(encoding="utf-8")
    return settings


def _resolve_reviewer(section, llm):
    return _validate_llm({
        **llm, **{name: section[name] for name in ("base_url", "model_name") if section.get(name)},
        "api_key": _api_key(section, "review_llm", "OPENAI_API_KEY", llm["api_key"]),
        "temperature": section.get("temperature", llm["temperature"]),
    }, "review_llm")


def load_config(args):
    config = read_json(args.config)
    if not isinstance(config, dict):
        raise ValueError("配置文件必须是 JSON 对象")
    _resolve_run_settings(args, _section(config, "extract_knowledge"))
    llm = _resolve_llm(args, _section(config, "llm"))
    args.embedding = _resolve_embedding(args, _section(config, "embedding"), llm)
    args.research = _resolve_research(config)
    args.feedback = _resolve_feedback(args, config)
    reviewer = _section(config, "review_llm")
    if args.feedback["enabled"]:
        args.review_llm = _resolve_reviewer(reviewer, llm)
    return llm
