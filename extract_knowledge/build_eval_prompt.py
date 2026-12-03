"""Build final_prompt.txt from a run's knowledge snapshot and top-k new entries."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import tempfile


if __name__ == "__main__" and __spec__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow import read_json, render_prompt


DEFAULT_TEMPLATE = Path(__file__).with_name("eval_prompt_template.txt")


def build_prompt(run_dir, template_file, k=None):
    if k is not None and (type(k) is not int or k < 0):
        raise ValueError("k 必须为非负整数")
    directory = Path(run_dir)
    template = Path(template_file).read_text(encoding="utf-8")
    if "{knowledge}" not in template:
        raise ValueError("模板中缺少 {knowledge} 占位符")
    snapshot = read_json(directory / "existing_knowledge.json")
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("content"), str):
        raise ValueError("existing_knowledge.json 必须包含字符串 content")
    final_dir = directory / "final"
    knowledge_file = final_dir / "knowledge.json"
    if not knowledge_file.exists():
        knowledge_file = directory / "knowledge.json"
    entries = read_json(knowledge_file)
    if not isinstance(entries, list):
        raise ValueError("knowledge.json 必须为数组")
    items = []
    for line in snapshot["content"].splitlines():
        value = re.sub(r'^\s*(?:\d+[.、．)]\s*|[-*]\s+)', '', line).strip()
        if value:
            items.append(value)
    for index, entry in enumerate(entries[:k], 1):
        if not isinstance(entry, dict) or not isinstance(entry.get("knowledge"), str) or not entry["knowledge"].strip():
            raise ValueError(f"knowledge.json 第 {index} 条缺少非空 knowledge 字符串")
        # Keep each entry on one line without losing its text.
        items.append(" ".join(entry["knowledge"].split()))
    knowledge = "\n".join(f"{index}. {value}" for index, value in enumerate(items, 1))
    rendered = render_prompt(template, knowledge=knowledge)
    final_dir.mkdir(parents=True, exist_ok=True)
    output = final_dir / "final_prompt.txt"
    # Validate and render completely before replacing an existing prompt.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=final_dir,
                                     prefix=".final_prompt-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(rendered)
    temporary.replace(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="完整的知识抽取输出目录")
    parser.add_argument("template_file", help="含 {knowledge} 的提示词模板")
    parser.add_argument("k", type=int, help="追加的新知识数量；0 表示仅使用已有知识")
    args = parser.parse_args(argv)
    try:
        output = build_prompt(args.run_dir, args.template_file, args.k)
    except (OSError, ValueError) as exc:
        print(f"生成提示词失败：{exc}", file=sys.stderr)
        return 2
    print(f"提示词已生成：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
