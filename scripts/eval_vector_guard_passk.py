#!/usr/bin/env python3
"""ベクトル索引のトークン予算ガード(#96)が Pass@k を悪化させないか測る (#110)。

同一のコーパス・同一のクエリ集合で、次の2条件のベクトル検索 Pass@k を比べる。
  - ガードなし: chunker.chunk_text の出力をそのまま埋め込む
  - ガードあり: さらに chunker.split_to_token_budget(EMBED_TOKEN_BUDGET) を適用
    (Index がベクトル索引時にしている分割と同じ。contextual prefix は使わない)

埋め込みは embedding-svc(RemoteEmbedder)だけを使う。ローカル/ハッシュへの
フォールバックは行わない(別モデルの結果が混ざると比較が無効になるため)。

## 合格条件(実行前に固定。変更するときは結果を見る前にコミットで変える)
  K                = 5      Pass@k の k(--k で変えた場合は結果記録に明記)
  MIN_QUERIES      = 100    これ未満なら判定しない(exit 2)。2pt の差が 2 件に当たる最小規模
  MAX_PASS_DROP    = 0.02   ガードありの Pass@k がガードなしより下がってよい上限(絶対値)
  合格 = (ガードあり Pass@k) >= (ガードなし Pass@k) - MAX_PASS_DROP
  不合格なら EMBED_TOKEN_BUDGET(440) かチャンクサイズを調整して再測定する。
クエリ数は埋め込みを呼ぶ前に数えて表示する(--dry-run はそこで終了。通信しない)。

## 入力
  --corpus DIR     評価対象の .md を再帰的に読む
  --queries FILE   JSONL。1行 {"query": "...", "path": "corpus からの相対パス"}
                   path の文書が top-k のチャンクに含まれれば pass(文書単位。
                   分割数がガードで変わるためチャンク ID では比べない)

## 人が実行する手順(API キーは環境変数から読む。エージェントは実行しない)
  export EMBEDDING_URL=<embedding-svc の URL>
  export EMBEDDING_API_KEY=<キー>          # 必要な場合のみ
  python3 scripts/eval_vector_guard_passk.py --corpus docs/ --queries q.jsonl --dry-run
  python3 scripts/eval_vector_guard_passk.py --corpus docs/ --queries q.jsonl
結果(k・クエリ数・両条件の Pass@k)を Issue に記録する。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from searchengine import chunker

K = 5
MIN_QUERIES = 100
MAX_PASS_DROP = 0.02
BATCH = 32


def load_queries(path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            out.append((str(obj["query"]), str(obj["path"])))
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}:{ln}: 不正な行 ({e})") from e
    return out


def load_corpus(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): p.read_text(encoding="utf-8", errors="ignore")
        for p in sorted(root.rglob("*.md"))
    }


def build_chunks(docs: dict[str, str], guard: bool, budget: int) -> list[tuple[str, str]]:
    """(doc path, chunk text) の一覧。"""
    out: list[tuple[str, str]] = []
    for path, text in docs.items():
        chunks = chunker.chunk_text(text)
        if guard:
            chunks = chunker.split_to_token_budget(chunks, budget)
        out.extend((path, c.text) for c in chunks)
    return out


def _encode(embedder, texts: list[str], mode: str) -> np.ndarray:
    parts = [embedder.encode(texts[i : i + BATCH], mode=mode) for i in range(0, len(texts), BATCH)]
    mat = np.vstack(parts).astype(np.float32) if parts else np.zeros((0, 0), dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms == 0, 1.0, norms)


def pass_flags(
    embedder,
    chunks: list[tuple[str, str]],
    queries: list[tuple[str, str]],
    k: int,
) -> list[bool]:
    cvecs = _encode(embedder, [t for _, t in chunks], "index")
    qvecs = _encode(embedder, [q for q, _ in queries], "search")
    sims = qvecs @ cvecs.T
    flags: list[bool] = []
    for row, (_, gold) in zip(sims, queries):
        top = np.argsort(-row, kind="stable")[:k]
        flags.append(any(chunks[i][0] == gold for i in top))
    return flags


def evaluate(
    embedder,
    docs: dict[str, str],
    queries: list[tuple[str, str]],
    k: int = K,
    budget: int = chunker.EMBED_TOKEN_BUDGET,
    max_drop: float = MAX_PASS_DROP,
) -> dict:
    n = len(queries)
    base_chunks = build_chunks(docs, guard=False, budget=budget)
    guard_chunks = build_chunks(docs, guard=True, budget=budget)
    base = pass_flags(embedder, base_chunks, queries, k)
    guard = pass_flags(embedder, guard_chunks, queries, k)
    p_base, p_guard = sum(base) / n, sum(guard) / n
    return {
        "k": k,
        "queries": n,
        "chunks_base": len(base_chunks),
        "chunks_guard": len(guard_chunks),
        "pass_base": p_base,
        "pass_guard": p_guard,
        "only_base": sum(b and not g for b, g in zip(base, guard)),
        "only_guard": sum(g and not b for b, g in zip(base, guard)),
        "max_drop": max_drop,
        "passed": p_guard >= p_base - max_drop - 1e-12,
    }


def main(argv: list[str] | None = None, embedder=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--queries", required=True, type=Path)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--budget", type=int, default=chunker.EMBED_TOKEN_BUDGET)
    ap.add_argument("--dry-run", action="store_true", help="件数だけ数えて終了(通信しない)")
    args = ap.parse_args(argv)

    queries = load_queries(args.queries)
    docs = load_corpus(args.corpus)
    missing = sorted({p for _, p in queries if p not in docs})
    print(f"クエリ数: {len(queries)} (必要 {MIN_QUERIES} 以上) / 文書数: {len(docs)} / k={args.k}")
    if missing:
        print(f"corpus に無い path: {missing[:5]} ...({len(missing)} 種)", file=sys.stderr)
        return 1
    if len(queries) < MIN_QUERIES:
        print("クエリ数が不足のため判定しない", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0

    if embedder is None:
        url = os.environ.get("EMBEDDING_URL", "").strip()
        if not url:
            print("EMBEDDING_URL が未設定", file=sys.stderr)
            return 1
        from searchengine.embedder import RemoteEmbedder

        embedder = RemoteEmbedder(url, api_key=os.environ.get("EMBEDDING_API_KEY"))

    r = evaluate(embedder, docs, queries, k=args.k, budget=args.budget)
    n = r["queries"]
    print(f"チャンク数: ガードなし {r['chunks_base']} / ガードあり {r['chunks_guard']}")
    print(f"[ガードなし] Pass@{r['k']}: {r['pass_base']:.3f} ({round(r['pass_base'] * n)}/{n})")
    print(f"[ガードあり] Pass@{r['k']}: {r['pass_guard']:.3f} ({round(r['pass_guard'] * n)}/{n})")
    print(f"片方だけ pass: ガードなしのみ {r['only_base']} / ガードありのみ {r['only_guard']}")
    print(f"判定(許容低下 {r['max_drop']:.2f}): {'合格' if r['passed'] else '不合格'}")
    return 0 if r["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
