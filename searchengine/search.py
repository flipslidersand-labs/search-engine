"""検索モード(keyword / vector / hybrid)の分岐を 1 箇所にまとめる。

server・mcp_server・rag はここを呼ぶだけにする。query.parse → mode 分岐 →
(hit, score) 化を担当し、スコアの丸めや応答の整形は呼び出し側の責務。
"""

from __future__ import annotations

from typing import NamedTuple

from . import hybrid, query
from .index import Hit, Index


class ScoredHit(NamedTuple):
    """検索ヒットと、モードに応じて選んだスコア(keyword/vector は h.score、hybrid は rrf)。"""

    hit: Hit
    score: float


def run_search(idx: Index, q: str, mode: str, limit: int) -> list[ScoredHit]:
    """q を mode で検索して上位 limit 件を返す。keyword / vector 以外は hybrid として扱う。"""
    parsed = query.parse(q)
    if mode == "keyword":
        return [
            ScoredHit(h, h.score)
            for h in idx.search(parsed.fts, limit=limit, filters=parsed.filters)
        ]
    if mode == "vector":
        return [
            ScoredHit(h, h.score)
            for h in idx.vector_search(parsed.raw, limit=limit, filters=parsed.filters)
        ]
    return [ScoredHit(f.hit, f.rrf) for f in hybrid.search(idx, parsed, limit=limit)]
