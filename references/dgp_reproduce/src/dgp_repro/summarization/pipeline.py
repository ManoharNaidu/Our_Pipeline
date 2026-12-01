"""Bi-level textual summarization with resumable caching.

    node level      s_v    = Summarize(x_v^text ; B_node)                  (Eq. 5)
    metapath level  S_P(v) = Summarize(concat of s_u, u in N~_P(v) ; B_meta)  (Eq. 10)

Summaries are generated only for nodes that are actually used: every trimmed neighbour of
every target. Target nodes keep their raw text (fine granularity) and are never summarized.

Leakage guard: the summarizer only ever sees review text. Labels are never read here, and
the task-agnostic template contains no fraud/spam/helpfulness wording.
"""

from __future__ import annotations

import hashlib
import os
from typing import Callable

from dgp_repro.summarization.base import Summarizer, fill_summary_template
from dgp_repro.utils.cache import TextStore

NEIGHBOR_SEPARATOR = "\n"


def generation_shard() -> tuple[int, int] | None:
    """(index, count) from DGP_GEN_SHARD="i/n", or None. A shard generates only the keys whose hash falls in its
    slice; several shard processes fill the same store in parallel. Shards never build prompts."""
    spec = os.environ.get("DGP_GEN_SHARD")
    if not spec:
        return None
    index, count = (int(x) for x in spec.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"bad DGP_GEN_SHARD {spec!r}")
    return index, count


def in_shard(key: str, shard: tuple[int, int] | None) -> bool:
    return shard is None or int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % shard[1] == shard[0]


def _batched_fill(store: TextStore, items: list[tuple[str, str]], summarizer: Summarizer, template: str,
                  budget: int, batch_size: int, progress: Callable[[int, int], None] | None) -> None:
    """Summarize (key, text) items missing from the store, appending results as they finish."""
    shard = generation_shard()
    todo = [(k, t) for k, t in dict(items).items() if k not in store and in_shard(k, shard)]
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        prompts = [fill_summary_template(template, text, budget) for _, text in batch]
        summaries = summarizer.summarize(prompts, budget)
        lengths = getattr(summarizer, "last_generated_lengths", None) or [None] * len(batch)
        store.add_many([(k, s, {"generated_tokens": n}) for (k, _), s, n in zip(batch, summaries, lengths)])
        if progress:
            progress(min(start + batch_size, len(todo)), len(todo))


def cap_source_tokens(texts: list[str], node_ids: list[int], tokenizer, limit: int) -> tuple[list[str], int]:
    """Copy of `texts` with each listed node cut to its first `limit` tokens, and how many nodes were cut.

    Added for FLAG's Amazon graph, where a user's text joins all their reviews (up to 321,281 tokens). Only the source
    text is cut, so the summary instruction and chat template stay whole."""
    capped, cut = list(texts), 0
    for node in sorted(set(node_ids)):
        ids = tokenizer(texts[node], add_special_tokens=False).input_ids
        if len(ids) > limit:
            capped[node] = tokenizer.decode(ids[:limit], skip_special_tokens=True)
            cut += 1
    return capped, cut


def node_summaries(texts: list[str], node_ids: list[int], summarizer: Summarizer, template: str, budget: int,
                   store: TextStore, batch_size: int = 64,
                   progress: Callable[[int, int], None] | None = None) -> dict[int, str]:
    items = [(str(u), texts[u]) for u in sorted(set(node_ids))]
    _batched_fill(store, items, summarizer, template, budget, batch_size, progress)
    if generation_shard():                       # a shard sees only its own slice plus what was already cached
        return {u: store[str(u)] for u in set(node_ids) if str(u) in store}
    return {u: store[str(u)] for u in set(node_ids)}


def metapath_key(target: int, metapath: str, neighbors: list[int]) -> str:
    digest = hashlib.sha1(",".join(map(str, neighbors)).encode()).hexdigest()[:12]
    return f"{target}|{metapath}|{digest}"


def join_neighbor_texts(neighbors: list[int], per_node_text: dict[int, str]) -> str:
    return NEIGHBOR_SEPARATOR.join(per_node_text[u] for u in neighbors)


def metapath_summaries(requests: list[tuple[int, str, list[int]]], per_node_text: dict[int, str],
                       summarizer: Summarizer, template: str, budget: int, store: TextStore,
                       batch_size: int = 32,
                       progress: Callable[[int, int], None] | None = None) -> dict[tuple[int, str], str]:
    """requests: (target, metapath name, trimmed neighbours). Empty neighbourhoods are skipped."""
    items = [(metapath_key(v, name, nbrs), join_neighbor_texts(nbrs, per_node_text))
             for v, name, nbrs in requests if nbrs]
    _batched_fill(store, items, summarizer, template, budget, batch_size, progress)
    if generation_shard():
        return {(v, name): store[metapath_key(v, name, nbrs)] for v, name, nbrs in requests
                if nbrs and metapath_key(v, name, nbrs) in store}
    return {(v, name): store[metapath_key(v, name, nbrs)] for v, name, nbrs in requests if nbrs}
