"""Budgeted keyword research and non-transitive one-hop relation expansion."""
import re
import sys
import unicodedata

from extract_knowledge.embedding import unit_vector, vectors_valid
from workflow import run_batch


def normalized(value):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', value)).strip().casefold()


def case_chunks(case):
    """Bound embedding input length without dropping the end of long cases."""
    title, content = case['title'], case['content']
    return [title + '\n' + content[i:i + 1000] for i in range(0, max(1, len(content)), 1000)]


class CandidateIndex:
    """Shared GT context index; selection state stays local to each investigation."""
    def __init__(self, tasks, embed=None):
        self.embed = embed
        self.documents = {}
        self.words = {}
        for task in tasks:
            key = normalized(task['keyword'])
            if not key:
                continue
            self.words.setdefault(key, task['keyword'])
            docs = self.documents.setdefault(key, [])
            for chunk in case_chunks({'title': task['gt_case_title'], 'content': task['gt_case_content']}):
                value = task['keyword'] + '\n' + chunk
                if value not in docs:
                    docs.append(value)
        self.vectors, self.error = {}, None
        if embed and len(self.words) > 1:
            try:
                texts = list(dict.fromkeys(t for docs in self.documents.values() for t in docs))
                self.vectors = self.unit_vectors(embed(texts))
            except Exception as exc:
                self.error = type(exc).__name__

    @staticmethod
    def unit_vectors(values):
        vectors_valid(list(values.values()), len(values))
        return {text: unit_vector(vector) for text, vector in values.items()}


    def _direct_matches(self, keys, cases):
        texts = [normalized(case[field]) for case in cases for field in ("title", "content")]
        matches = []
        for key in keys:
            pattern = re.escape(key)
            if re.fullmatch(r"[a-z0-9_]", key[0]):
                pattern = r"(?<![a-z0-9_])" + pattern
            if re.fullmatch(r"[a-z0-9_]", key[-1]):
                pattern += r"(?![a-z0-9_])"
            if any(re.search(pattern, text) for text in texts):
                matches.append(key)
        return matches

    def _embedding_scores(self, keys, cases, cache):
        chunks = list(dict.fromkeys(chunk for case in cases for chunk in case_chunks(case)))
        missing = [chunk for chunk in chunks if chunk not in cache]
        if missing:
            cache.update(self.unit_vectors(self.embed(missing)))
        evidence = [cache[chunk] for chunk in chunks]
        dimension = len(evidence[0])
        if any(len(vector) != dimension for vector in evidence):
            raise ValueError("candidate embedding dimensions differ")

        scores = {}
        for key in keys:
            documents = [self.vectors[doc] for doc in self.documents[key]]
            if any(len(vector) != dimension for vector in documents):
                raise ValueError("candidate embedding dimensions differ")
            scores[key] = max(sum(a * b for a, b in zip(left, right))
                              for left in evidence for right in documents)
        return scores

    def select(self, keyword, cases, selected, cache):
        # Each round appends at most 20; old candidates never get replaced.
        capacity = min(20, 40 - len(selected))
        excluded = {normalized(keyword), *(normalized(word) for word in selected)}
        remaining = [key for key in self.words if key not in excluded]
        if capacity <= 0:
            return [], self._selection_trace([], {}, None)
        if not remaining or not cases:
            return [], self._selection_trace([], {}, self.error)

        direct = self._direct_matches(remaining, cases)
        matched = set(direct)
        unmatched = [key for key in remaining if key not in matched]
        scores, error = {}, self.error
        if unmatched and len(direct) < capacity and self.embed and self.vectors:
            try:
                scores = self._embedding_scores(unmatched, cases, cache)
            except Exception as exc:
                error = type(exc).__name__
        ranked = direct + sorted(scores, key=lambda key: (-scores[key], key))
        added = [self.words[key] for key in ranked[:capacity]]
        return added, self._selection_trace(ranked[:capacity], scores, error)

    def _selection_trace(self, keys, scores, error):
        added = []
        for key in keys:
            entry = {"keyword": self.words[key], "method": "direct"}
            if key in scores:
                entry.update(method="embedding", score=scores[key])
            added.append(entry)
        return {"added": added, "embedding_error": error}


def _add_research_evidence(evidence, response, top_k):
    """Append usable case evidence in retrieval rank order."""
    payload = response.get('retrieval_result')
    if not isinstance(payload, dict):
        raise ValueError('invalid retrieval result')
    ranked = sorted(((int(str(k)[3:]), v) for k, v in payload.items()
                     if re.fullmatch(r'top\d+', str(k), re.I) and isinstance(v, dict)),
                    key=lambda item: item[0])
    for _, case in ranked[:top_k]:
        item = {'title': str(case.get('case_title') or ''), 'content': str(case.get('content') or '')}
        if not item['title'] or not item['content']:
            raise ValueError('research case requires title and content')
        if item not in evidence:
            evidence.append(item)


def investigate(keyword, seeds, known_keywords, model, settings, retrieve, candidates=None):
    prefix = f'[research {keyword!r}]'
    evidence = list(seeds)
    queries, rounds = [], []
    query = keyword
    selected, selections, vector_cache = [], [], {}
    if candidates is None:
        candidates = CandidateIndex([{'keyword': w, 'gt_case_title': '', 'gt_case_content': ''}
                                     for w in known_keywords])
    def output(**values):
        return {**values, 'candidate_selections': selections,
                'candidate_embedding_failed': any(s['embedding_error'] is not None for s in selections)}
    try:
        for _ in range(settings['max_searches'] + 1):
            if query is not None:
                if len(queries) >= settings['max_searches']:
                    raise ValueError('research retrieval budget exhausted')
                print(f'{prefix} 检索 {len(queries) + 1}/{settings["max_searches"]} query={query!r}',
                      file=sys.stderr, flush=True)
                _add_research_evidence(evidence, retrieve(query), settings['top_k'])
                queries.append(query)
            added, selection = candidates.select(keyword, evidence, selected, vector_cache)
            selected.extend(added)
            selections.append({**selection, 'selected_candidate_keywords': list(selected)})
            if selection['embedding_error']:
                print(f'{prefix} 候选 embedding 失败，仅使用直接匹配并保留已有候选', file=sys.stderr, flush=True)
            data = {'keyword': keyword, 'known_keywords': list(selected), 'cases': list(evidence),
                    'previous_queries': list(queries), 'can_search': len(queries) < settings['max_searches']}
            print(f'{prefix} 模型分析中 证据={len(evidence)} 候选新增={len(added)} '
                  f'累计候选={len(selected)}/40 可继续检索={data["can_search"]}',
                  file=sys.stderr, flush=True)
            response = model.task('research', data)
            rounds.append(response)
            if response['status'] != 'success':
                print(f'{prefix} 模型调用失败，回退普通定义生成', file=sys.stderr, flush=True)
                return output(status='failed', rounds=rounds, queries=queries)
            result = response['result']
            if result['action'] == 'summarize':
                print(f'{prefix} 总结完成 关系={len(result["relations"])}', file=sys.stderr, flush=True)
                return output(status='success', result=result, rounds=rounds, queries=queries)
            print(f'{prefix} 模型选择继续检索', file=sys.stderr, flush=True)
            query = result['query']
        raise ValueError('research did not summarize within budget')
    except Exception as exc:
        print(f'{prefix} 调研失败（{type(exc).__name__}），回退普通定义生成', file=sys.stderr, flush=True)
        return output(status='failed', error_type=type(exc).__name__, rounds=rounds, queries=queries)


def enrich(tasks, groups, model, settings, canonical, save, out, retrieve=None, embed=None):
    if retrieve is None:
        from query_rewrite.search import test_retrieval
        retrieve = lambda q: test_retrieval(q, url=settings['retrieval_url'], timeout=settings['timeout'])
    buckets = {}
    for task in tasks:
        buckets.setdefault(canonical(task['keyword']), []).append(task)
    known = [items[0]['keyword'] for items in buckets.values()]
    eligible = []
    for key, items in buckets.items():
        records = {r['id']: r for task in items for r in groups[task['case_id']]}
        if len(records) > settings['min_dialogues']:
            eligible.append((key, items))
    candidates = CandidateIndex(tasks if eligible else [], embed)
    def research(item):
        _, items = item
        seeds = []
        for task in items:
            case = {'title': task['gt_case_title'], 'content': task['gt_case_content']}
            if case not in seeds:
                seeds.append(case)
        return investigate(items[0]['keyword'], seeds, known, model, settings, retrieve, candidates)
    outcomes = run_batch(eligible, research, settings["concurrency"], stage="research",
                         succeeded=lambda result: result["status"] == "success")
    results = {key: result for (key, _), result in zip(eligible, outcomes)}
    save(out / '03_research_results.json', results)
    return results


def expand(clusters, relations, canonical, digest):
    """Outgoing direct neighborhoods; never compute a transitive closure."""
    owners = {canonical(alias): i for i, c in enumerate(clusters) for alias in c['aliases']}
    neighbors = {i: {i} for i in range(len(clusters))}
    for relation in relations:
        a, b = owners.get(canonical(relation['source'])), owners.get(canonical(relation['target']))
        if a is not None and b is not None and a != b:
            neighbors[a].add(b)
    # Keep maximal direct neighborhoods, removing redundant singleton/subset groups.
    sets = {frozenset(v) for v in neighbors.values()}
    sets = [s for s in sets if not any(s < other for other in sets)]
    result = []
    for members in sorted(sets, key=lambda s: sorted(s)):
        selected = [clusters[i] for i in sorted(members)]
        row = dict(selected[0])
        records = {r['id']: r for c in selected for r in c['records']}
        aliases = list(dict.fromkeys(a for c in selected for a in c['aliases']))
        alias_keys = {canonical(alias) for alias in aliases}
        row.update(id=digest(sorted(c['id'] for c in selected))[:16], records=list(records.values()),
                   count=len(records), gt_case_count=len({r['expected_case_id'] for r in records.values()}),
                   aliases=aliases, concepts=list(dict.fromkeys(x for c in selected for x in c['concepts'])),
                   relations=[r for r in relations if canonical(r['source']) in alias_keys
                              and canonical(r['target']) in alias_keys],
                   relation_members=[{'keyword': c['keyword'], 'desc': c['desc']} for c in selected])
        result.append(row)
    return sorted(result, key=lambda c: (-c['count'], canonical(c['keyword'])))
