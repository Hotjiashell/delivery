"""Lossless cluster merging and diverse example selection (no model I/O)."""


def validate_partition(result, words):
    groups = result.get('groups')
    if not isinstance(groups, list) or not groups:
        raise ValueError('groups 必须为非空分组数组')
    flat = []
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError('每个分组必须是对象')
        members = group.get('keywords')
        if not isinstance(members, list) or not members or any(not isinstance(w, str) for w in members):
            raise ValueError('每组 keywords 必须为非空字符串数组')
        if group.get('keyword') not in members or not isinstance(group.get('reason'), str) or not group['reason'].strip():
            raise ValueError('每组 keyword 须来自组内，reason 不能为空')
        flat.extend(members)
    if len(flat) != len(set(flat)) or set(flat) != set(words):
        raise ValueError('分组必须不重不漏地覆盖输入关键词，不允许新增词')
    return result


def fuse(clusters, tasks, responses, digest):
    lookup = {c.get('concept', c['keyword']): c for c in clusters}
    partitions = []
    consumed = set()
    for task, response in zip(tasks, responses):
        if response['status'] == 'success':
            groups = validate_partition(response['result'], task['keywords'])['groups']
            partitions.extend(groups)
            consumed.update(task['keywords'])
    partitions.extend({'keyword': c.get('concept', c['keyword']), 'keywords': [c.get('concept', c['keyword'])], 'reason': '保留原簇'}
                      for c in clusters if c.get('concept', c['keyword']) not in consumed)
    result = []
    for group in partitions:
        records, evidence = {}, []
        for word in group['keywords']:
            cluster = lookup[word]
            records.update({r['id']: r for r in cluster['records']})
            evidence.extend(cluster['keyword_evidence'])
        representative = lookup[group['keyword']]
        result.append({'keyword': representative['keyword'], 'desc': representative.get('desc', ''),
                       'concepts': group['keywords'], 'concept': group['keyword'],
                       'aliases': list(dict.fromkeys(lookup[word]['keyword'] for word in group['keywords'])),
                       'id': digest(sorted(group['keywords']))[:16], 'records': list(records.values()),
                       'count': len(records), 'gt_case_count': len({r['expected_case_id'] for r in records.values()}),
                       'keyword_evidence': evidence, 'merge_reason': group['reason']})
    return sorted(result, key=lambda c: (-c['count'], c['keyword'].casefold()))


def diverse(records, limit):
    """Round robin over GT cases; deterministic and never more than limit."""
    if limit <= 0:
        return []
    buckets = {}
    for row in records:
        buckets.setdefault(row["expected_case_id"], []).append(row)
    result = []
    for i in range(max((len(v) for v in buckets.values()), default=0)):
        for bucket in buckets.values():
            if i < len(bucket):
                result.append(bucket[i])
                if len(result) == limit:
                    return result
    return result
