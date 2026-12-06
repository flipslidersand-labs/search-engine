"""SQLite FTS5 によるインデックス（設計書 §2.4, §2.5, §2.8）。

- chunks_fts: FTS5 仮想テーブル（BM25スコアリング内蔵）
- documents : 文書メタデータ（パス・種別・タイムスタンプ・内容ハッシュ）
- インクリメンタル更新: 内容ハッシュで変更検知し、変更分のみ DELETE→INSERT。
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
from dataclasses import dataclass

from . import chunker, tokenizer
from .contextual import add_context
from .errors import VectorIndexUnavailableError
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

# 1: content が語順保持（重複排除なし）。0 の DB は初回起動時に作り直す (#169)
_SCHEMA_VERSION = 1


@dataclass
class Hit:
    doc_id: str
    path: str
    chunk_index: int
    snippet: str
    score: float  # 小さいほど良い（FTS5 bm25 はマイナス側が高関連）


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id     TEXT PRIMARY KEY,
    path       TEXT NOT NULL,
    doc_type   TEXT,
    mtime      REAL,
    hash       TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,                 -- 形態素分割済みテキスト（検索対象）
    original,                -- スニペット表示用の原文
    doc_id UNINDEXED,
    chunk_index UNINDEXED,
    tokenize = 'unicode61'
);
"""


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _doc_id(path: str) -> str:
    return _hash(os.path.abspath(path))[:16]


class Index:
    def __init__(self, db_path: str, embedder=None, use_contextual_prefix: bool = False) -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        # embedder を渡すとベクトル索引も同 DB に構築（設計書 §2.6）
        self.embedder = embedder
        self.vectors = VectorStore(self.conn) if embedder is not None else None
        # embedder 無しでも既存の vectors テーブルがあれば、再索引・削除時に古い行を
        # 掃除する (#168)。テーブルが無ければ作らない。
        self._vector_cleaner = self.vectors
        if (
            self._vector_cleaner is None
            and self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors'"
            ).fetchone()
        ):
            self._vector_cleaner = VectorStore(self.conn)
        # Contextual Retrieval (#78): 有効時は検索用テキスト（FTS content・
        # 埋め込みベクトル）にのみ位置づけ説明を前置する。スニペット表示用の
        # "original" は常に元のチャンクテキストのまま保持する。
        self.use_contextual_prefix = use_contextual_prefix
        self._migrate_content_order()

    def _migrate_content_order(self) -> None:
        """user_version 0 -> 1: content を語順保持（重複排除なし）で作り直す (#169)。

        呼び出し元の設定には依存せず、DB の中身で判定する。全チャンクで保存済み
        content が従来形式 tokenized_text(original) と一致したときだけ作り直す。
        1 件でも違えば contextual prefix 等の加工済みとみなし、作り直さず版も上げず
        警告だけ出す。ベクトルには触らない。
        """
        if self._user_version() >= _SCHEMA_VERSION:
            return
        try:
            self.conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            logger.warning(
                "索引の移行ロックを取得できませんでした。次回起動時に再試行します (#169)"
            )
            return
        try:
            if self._user_version() >= _SCHEMA_VERSION:  # 他プロセスが移行済み
                self.conn.rollback()
                return
            rows = self.conn.execute("SELECT rowid, content, original FROM chunks_fts").fetchall()
            if any(c != tokenizer.tokenized_text(o) for _, c, o in rows):
                self.conn.rollback()
                logger.warning(
                    "chunks_fts の content が従来形式と一致しません(contextual prefix 等)。"
                    "自動で作り直さず版も上げません。フレーズ検索を直すには再索引してください (#169)"
                )
                return
            for rowid, _, original in rows:
                self.conn.execute(
                    "UPDATE chunks_fts SET content = ? WHERE rowid = ?",
                    (tokenizer.tokenized_text(original, ordered=True), rowid),
                )
            self.conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise

    def _user_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Index":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # --- インクリメンタル更新 (§2.5) ---
    def add_document(
        self, path: str, text: str, doc_type: str = "text", mtime: float | None = None
    ) -> str:
        doc_id = _doc_id(path)
        h = _hash(text)
        row = self.conn.execute("SELECT hash FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if row and row[0] == h and not self._vectors_missing(doc_id):
            return doc_id  # 変更なし → スキップ
        try:
            self._replace_document(doc_id, path, text, doc_type, mtime, h)
        except BaseException:
            # encode 失敗等で未コミットの DELETE/INSERT が残ると、次の add_document の
            # commit に巻き込まれて半端な状態が確定する (#90)。
            self.conn.rollback()
            raise
        return doc_id

    def _vectors_missing(self, doc_id: str) -> bool:
        """embedder 付きなのに、チャンクがあるのに当該 doc のベクトルが0件なら True。"""
        if self.vectors is None:
            return False
        has_chunks = self.conn.execute(
            "SELECT 1 FROM chunks_fts WHERE doc_id = ? LIMIT 1", (doc_id,)
        ).fetchone()
        if not has_chunks:
            return False
        return not self.conn.execute(
            "SELECT 1 FROM vectors WHERE doc_id = ? LIMIT 1", (doc_id,)
        ).fetchone()

    def _replace_document(
        self, doc_id: str, path: str, text: str, doc_type: str, mtime: float | None, h: str
    ) -> None:
        chunks = chunker.chunk_text(text)
        if self.embedder is not None:
            # ベクトル索引時のみ: prefix 込みで e5 の512 tokens上限に収める (#95)。
            # FTS のみの索引ではチャンク分割を変えない（検索結果への影響を避ける）。
            reserve = chunker.MAX_CONTEXT_TOKENS if self.use_contextual_prefix else 0
            chunks = chunker.split_to_token_budget(chunks, chunker.EMBED_TOKEN_BUDGET - reserve)
        search_chunks = (
            add_context(text, chunks) if (self.use_contextual_prefix and chunks) else chunks
        )
        # 時間のかかる処理 (add_context / encode) は書き込みロックを取る前に済ませる (#168)。
        vecs = None
        if self.vectors is not None and chunks:
            vecs = self.embedder.encode([c.text for c in search_chunks])
        # ここから commit までが書き込みロック区間。旧チャンクを削除して再投入（更新 = DELETE→INSERT）
        self.conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        if self._vector_cleaner is not None:
            self._vector_cleaner.delete_doc(doc_id)
        for ch, search_ch in zip(chunks, search_chunks):
            self.conn.execute(
                "INSERT INTO chunks_fts (content, original, doc_id, chunk_index)"
                " VALUES (?, ?, ?, ?)",
                (tokenizer.tokenized_text(search_ch.text, ordered=True), ch.text, doc_id, ch.index),
            )
        if vecs is not None:
            for ch, vec in zip(chunks, vecs):
                self.vectors.upsert(doc_id, ch.index, vec)
        self.conn.execute(
            "INSERT INTO documents (doc_id, path, doc_type, mtime, hash)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT(doc_id) DO UPDATE SET"
            " path=excluded.path, doc_type=excluded.doc_type,"
            " mtime=excluded.mtime, hash=excluded.hash",
            (doc_id, path, doc_type, mtime, h),
        )
        self.conn.commit()

    def remove_document(self, path: str) -> None:
        doc_id = _doc_id(path)
        self.conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        if self._vector_cleaner is not None:
            self._vector_cleaner.delete_doc(doc_id)
        self.conn.commit()

    # --- フィールド検索フィルタ (§2.9) ---
    def _filter_sql(self, filters: dict | None) -> tuple[str, list]:
        if not filters:
            return "", []
        clauses, params = [], []
        if "type" in filters:
            clauses.append("d.doc_type = ?")
            params.append(filters["type"])
        if "path" in filters:
            clauses.append("d.path LIKE ?")
            params.append(f"%{filters['path']}%")
        return (" AND " + " AND ".join(clauses)) if clauses else "", params

    def allowed_doc_ids(self, filters: dict | None) -> set[str] | None:
        """フィルタに合致する doc_id 集合（None = フィルタ無し）。"""
        if not filters:
            return None
        where, params = self._filter_sql(filters)
        sql = "SELECT doc_id FROM documents d WHERE 1=1" + where
        return {r[0] for r in self.conn.execute(sql, params).fetchall()}

    # --- 検索 (§2.7 BM25) ---
    def search(self, fts_query: str, limit: int = 10, filters: dict | None = None) -> list[Hit]:
        where, fparams = self._filter_sql(filters)
        sql = (
            "SELECT f.doc_id, d.path, f.chunk_index,"
            " snippet(chunks_fts, 1, '[', ']', ' … ', 12) AS snip,"
            " bm25(chunks_fts) AS score"
            " FROM chunks_fts f JOIN documents d ON d.doc_id = f.doc_id"
            " WHERE chunks_fts MATCH ?" + where + " ORDER BY score LIMIT ?"
        )
        try:
            rows = self.conn.execute(sql, [fts_query, *fparams, limit]).fetchall()
        except sqlite3.OperationalError as e:
            # FTS5 のクエリ構文エラー(演算子のみ等)だけ空結果にする (#127)。
            # テーブル欠落・ロック・I/O 障害などは隠さず送出する。
            msg = str(e).lower()
            if "fts5" in msg or "malformed match" in msg or "unterminated string" in msg:
                return []
            raise
        return [
            Hit(doc_id=r[0], path=r[1], chunk_index=r[2], snippet=r[3], score=r[4]) for r in rows
        ]

    # --- ベクトル検索 (§2.6) ---
    def vector_search(self, text: str, limit: int = 10, filters: dict | None = None) -> list[Hit]:
        if self.vectors is None:
            raise VectorIndexUnavailableError("Index was created without an embedder")
        qvec = self.embedder.encode([text], mode="search")[0]
        allowed = self.allowed_doc_ids(filters)
        vhits = self.vectors.search(qvec, limit=limit, allowed_docs=allowed)
        return [self._to_hit(v.doc_id, v.chunk_index, v.score) for v in vhits]

    def _to_hit(self, doc_id: str, chunk_index: int, score: float) -> Hit:
        row = self.conn.execute(
            "SELECT d.path, f.original FROM chunks_fts f"
            " JOIN documents d ON d.doc_id = f.doc_id"
            " WHERE f.doc_id = ? AND f.chunk_index = ?",
            (doc_id, chunk_index),
        ).fetchone()
        path = row[0] if row else "?"
        snippet = (row[1][:120] + " …") if row and len(row[1]) > 120 else (row[1] if row else "")
        return Hit(doc_id=doc_id, path=path, chunk_index=chunk_index, snippet=snippet, score=score)

    def get_chunk_text(self, doc_id: str, chunk_index: int) -> str | None:
        """チャンク原文(切り詰め・マーカーなし)を返す。存在しなければ None。"""
        row = self.conn.execute(
            "SELECT original FROM chunks_fts WHERE doc_id = ? AND chunk_index = ?",
            (doc_id, chunk_index),
        ).fetchone()
        return row[0] if row else None

    def stats(self) -> dict:
        docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = self.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        return {"documents": docs, "chunks": chunks}
