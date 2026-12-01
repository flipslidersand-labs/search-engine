"""Phase 1 のスモークテスト。stdlib のみで動作する。"""

import os
import sqlite3
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from searchengine import chunker, hybrid, query, tokenizer
from searchengine.embedder import Embedder
from searchengine.index import Index


def _mock_ollama_response(content: str) -> MagicMock:
    m = MagicMock()
    m.raise_for_status = MagicMock()
    m.json.return_value = {"message": {"content": content}}
    return m


def test_tokenize_nonempty():
    toks = tokenizer.tokenize("機械学習のモデル")
    assert toks, "トークンが空"
    assert all(isinstance(t, str) for t in toks)


def test_chunk_overlap_guard():
    chunks = chunker.chunk_text("a b c d e f", size=3, overlap=1)
    assert chunks
    assert all(c.text for c in chunks)


def test_query_builds_fts():
    q = query.to_fts_query('"機械学習" AND モデル')
    assert q and q != '""'


def test_index_and_search(tmp_path=None):
    db = ":memory:"
    idx = Index(db)
    idx.add_document("/x/ml.md", "機械学習はデータからモデルを学習する分野である。")
    idx.add_document("/x/cook.md", "今日の夕食はカレーライスを作りました。")
    hits = idx.search(query.to_fts_query("機械学習 モデル"))
    assert hits, "検索結果が空"
    assert hits[0].path.endswith("ml.md")
    idx.close()


def test_incremental_skip():
    idx = Index(":memory:")
    idx.add_document("/x/a.md", "同じ内容")
    before = idx.stats()["chunks"]
    idx.add_document("/x/a.md", "同じ内容")  # 変更なし → スキップ
    after = idx.stats()["chunks"]
    assert before == after
    idx.close()


class _FailOnce:
    """encode が1回だけ失敗する Embedder（バックエンド一時障害の再現）。"""

    def __init__(self) -> None:
        self._inner = Embedder()
        self.dim = self._inner.dim
        self.fail = False

    @property
    def backend(self) -> str:
        return self._inner.backend

    def encode(self, texts, mode="index"):
        if self.fail:
            raise RuntimeError("embedding backend down")
        return self._inner.encode(texts, mode)


def test_add_document_encode_failure_rolls_back_and_keeps_old_index():
    # encode 失敗で例外が出ても、旧チャンクの削除・新 FTS 行の挿入は残らない。
    # 残ると、次のファイルの commit() に巻き込まれて半端な状態が確定する (#90)。
    emb = _FailOnce()
    idx = Index(":memory:", embedder=emb)
    idx.add_document("/x/a.md", "旧バージョンの本文は機械学習について述べる。")
    old = idx.conn.execute("SELECT original FROM chunks_fts WHERE doc_id=?", (_doc("/x/a.md"),))
    old_texts = [r[0] for r in old.fetchall()]
    assert old_texts

    emb.fail = True
    with pytest.raises(RuntimeError):
        idx.add_document("/x/a.md", "新バージョンの本文は全く別の話題である。")
    emb.fail = False
    idx.add_document(
        "/x/b.md", "別のファイルは問題なく取り込まれる。"
    )  # この commit に巻き込まれない

    now = idx.conn.execute("SELECT original FROM chunks_fts WHERE doc_id=?", (_doc("/x/a.md"),))
    assert [r[0] for r in now.fetchall()] == old_texts
    assert idx.vector_search("機械学習", limit=5), "旧ベクトルが消えている"
    idx.close()


def test_write_lock_not_held_during_encode_and_add_context(tmp_path):
    # 埋め込み・add_context (Ollama) 呼び出し中は書き込みロックを持たない (#168)。
    # 別接続から BEGIN IMMEDIATE が通れば、ロックは保持されていない。
    db = str(tmp_path / "i.db")
    probes: list[str] = []

    def probe() -> None:
        other = sqlite3.connect(db, timeout=0)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.rollback()
            probes.append("ok")
        except sqlite3.OperationalError as e:
            probes.append(str(e))
        finally:
            other.close()

    class _Probing:
        def __init__(self) -> None:
            self._inner = Embedder()

        def encode(self, texts, mode="passage"):
            probe()
            return self._inner.encode(texts, mode)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def fake_add_context(text, chunks):
        probe()
        return chunks

    with patch("searchengine.index.add_context", fake_add_context):
        idx = Index(db, embedder=_Probing(), use_contextual_prefix=True)
        idx.add_document("/x/a.md", "旧バージョンの本文は機械学習について述べる。")
        probes.clear()
        idx.add_document("/x/a.md", "新バージョンの本文は全く別の話題である。")
        idx.close()
    assert probes == ["ok", "ok"], probes


def _doc(path: str) -> str:
    from searchengine.index import _doc_id

    return _doc_id(path)


def test_contextual_prefix_disabled_by_default():
    idx = Index(":memory:")
    assert idx.use_contextual_prefix is False
    idx.close()


def test_contextual_prefix_affects_search_content_not_original_snippet():
    """有効時、FTS の検索対象(content)にはprefixが前置されるが、
    スニペット表示用の original は元のチャンクテキストのまま。"""
    with patch("httpx.post", return_value=_mock_ollama_response("これは概要説明です")):
        idx = Index(":memory:", use_contextual_prefix=True)
        idx.add_document("/x/ctx.md", "元のチャンクテキスト")

    row = idx.conn.execute("SELECT content, original FROM chunks_fts").fetchone()
    # content はトークナイズ済み（bigram等）のため部分文字列ではなくトークン単位で確認する
    assert "概要" in row[0]
    assert "元の" in row[0]
    assert row[1] == "元のチャンクテキスト"
    idx.close()


def test_contextual_prefix_falls_back_gracefully_on_llm_failure():
    """Ollama不達でも取り込み全体は失敗せず、prefix無しでインデックスされる。"""
    import httpx

    with patch("httpx.post", side_effect=httpx.ConnectError("接続失敗")):
        idx = Index(":memory:", use_contextual_prefix=True)
        idx.add_document("/x/ctx2.md", "フォールバック対象のテキスト")

    row = idx.conn.execute("SELECT original FROM chunks_fts").fetchone()
    assert row[0] == "フォールバック対象のテキスト"
    idx.close()


# --- Phase 2 ---


def test_embed_stable_across_instances():
    # 別インスタンス（=別プロセス相当）でも同一ベクトルになること
    a = Embedder().encode(["機械学習のモデル"])[0]
    b = Embedder().encode(["機械学習のモデル"])[0]
    assert (a == b).all()


def test_vector_search():
    idx = Index(":memory:", embedder=Embedder())
    idx.add_document("/x/ml.md", "機械学習はデータからモデルを学習する。")
    idx.add_document("/x/cook.md", "カレーライスの作り方を説明する。")
    hits = idx.vector_search("機械学習 モデル")
    assert hits and hits[0].path.endswith("ml.md")
    idx.close()


def test_field_filter():
    p = query.parse("機械学習 type:code")
    assert p.filters.get("type") == "code"
    assert "機械学習" in p.raw and "type" not in p.raw


def test_hybrid_rrf():
    idx = Index(":memory:", embedder=Embedder())
    idx.add_document("/x/ml.md", "機械学習はデータからモデルを学習する分野である。")
    idx.add_document("/x/cook.md", "今日はカレーを作った。")
    fused = hybrid.search(idx, query.parse("機械学習 モデル"))
    assert fused and fused[0].hit.path.endswith("ml.md")
    assert fused[0].rrf > 0
    idx.close()


# --- Phase 3 / #69: 疑問文語尾 FTS 除去 ---


def test_question_suffix_stripped_from_fts():
    # "とは何ですか" を除去してキーワードのみ FTS に渡す
    p = query.parse("BM25とは何ですか")
    assert '"bm25"' in p.fts.lower() or "bm25" in p.fts.lower()
    # 疑問文語尾が FTS クエリに混入しないこと
    assert "とは" not in p.fts
    assert "何ですか" not in p.fts


def test_question_raw_preserved():
    # raw はベクトル検索用なので語尾を保持する
    p = query.parse("BM25とは何ですか")
    assert "bm25" in p.raw.lower()
    assert "とは" in p.raw or "何" in p.raw


def test_non_question_query_unchanged():
    # 疑問文でないクエリはそのまま処理される
    p1 = query.parse("機械学習 モデル")
    p2 = query.parse("FastAPI")
    assert "機械学習" in p1.fts or "機" in p1.fts  # トークン化されてもヒット
    assert "fastapi" in p2.fts.lower()


def test_various_question_suffixes():
    # 疑問文語尾は FTS から除去され、ノイズトークンが含まれないこと
    cases = [
        ("FastAPIについて教えてください", "fastapi"),
        ("機械学習とは何か", "機械"),  # bigram tokenizer: "機械学習" → "機械"/"械学"/"学習"
        ("Rustでしょうか", "rust"),
    ]
    for q_str, expected_keyword in cases:
        p = query.parse(q_str)
        assert expected_keyword.lower() in p.fts.lower(), f"failed for: {q_str!r}, fts={p.fts!r}"
        assert "ください" not in p.fts
        assert "でしょうか" not in p.fts


if __name__ == "__main__":
    test_tokenize_nonempty()
    test_chunk_overlap_guard()
    test_query_builds_fts()
    test_index_and_search()
    test_incremental_skip()
    test_embed_stable_across_instances()
    test_vector_search()
    test_field_filter()
    test_hybrid_rrf()
    test_question_suffix_stripped_from_fts()
    test_question_raw_preserved()
    test_non_question_query_unchanged()
    test_various_question_suffixes()
    print("all tests passed")


@pytest.mark.parametrize(
    "q",
    [
        "機械学習 AND",
        "NOT 機械学習",
        "機械学習 AND OR モデル",
        "機械学習 AND NOT モデル",
        "AND",
        "OR NOT",
        "AND 機械学習 OR",
        "機械学習 OR OR モデル",
    ],
)
def test_operator_edge_queries_do_not_raise(q):
    idx = Index(":memory:")
    idx.add_document("/x/ml.md", "機械学習はデータからモデルを学習する分野である。")
    idx.search(query.to_fts_query(q))
    idx.search(query.parse(q).fts)
    idx.close()


def test_operator_normalization_keeps_terms():
    idx = Index(":memory:")
    idx.add_document("/x/ml.md", "機械学習はデータからモデルを学習する分野である。")
    assert idx.search(query.to_fts_query("機械学習 AND"))
    assert idx.search(query.to_fts_query("NOT 機械学習")) == []  # 否定のみは空 (#169)
    assert idx.search(query.to_fts_query("AND")) == []
    idx.close()


def test_search_malformed_fts_returns_empty():
    idx = Index(":memory:")
    idx.add_document("/x/ml.md", "機械学習")
    assert idx.search('"foo" AND') == []
    idx.close()


def test_search_non_syntax_db_error_is_not_swallowed():
    """構文エラー以外の OperationalError(テーブル欠落等)は空結果に化けない。"""
    idx = Index(":memory:")
    idx.conn.execute("DROP TABLE chunks_fts")
    with pytest.raises(sqlite3.OperationalError):
        idx.search('"foo"')
    idx.close()


def _vec_count(idx: Index, path: str) -> int:
    return idx.conn.execute(
        "SELECT COUNT(*) FROM vectors WHERE doc_id=?", (_doc(path),)
    ).fetchone()[0]


def test_same_hash_reindex_with_embedder_builds_missing_vectors(tmp_path):
    # FTS のみで索引 → 同じ本文を embedder 付きで再索引してもベクトルが作られない (#168)
    db = str(tmp_path / "i.db")
    text = "機械学習はデータからモデルを学習する。"
    with Index(db) as idx:
        idx.add_document("/x/a.md", text)
    with Index(db, embedder=Embedder()) as idx:
        assert _vec_count(idx, "/x/a.md") == 0
        idx.add_document("/x/a.md", text)
        assert _vec_count(idx, "/x/a.md") > 0
        assert idx.vector_search("機械学習", limit=3)


def test_reindex_without_embedder_drops_stale_vectors(tmp_path):
    db = str(tmp_path / "i.db")
    with Index(db, embedder=Embedder()) as idx:
        idx.add_document("/x/a.md", "旧本文は機械学習について述べる。")
    with Index(db) as idx:
        idx.add_document("/x/a.md", "新本文はカレーの作り方である。")
        n = idx.conn.execute("SELECT COUNT(*) FROM vectors WHERE doc_id=?", (_doc("/x/a.md"),))
        assert n.fetchone()[0] == 0


def test_remove_without_embedder_drops_vectors(tmp_path):
    db = str(tmp_path / "i.db")
    with Index(db, embedder=Embedder()) as idx:
        idx.add_document("/x/a.md", "機械学習はデータからモデルを学習する。")
    with Index(db) as idx:
        idx.remove_document("/x/a.md")
    with Index(db, embedder=Embedder()) as idx:
        assert _vec_count(idx, "/x/a.md") == 0
        assert idx.vector_search("機械学習", limit=3) == []


def test_fts_only_index_does_not_create_vectors_table(tmp_path):
    with Index(str(tmp_path / "i.db")) as idx:
        idx.add_document("/x/a.md", "本文")
        idx.remove_document("/x/a.md")
        t = idx.conn.execute("SELECT name FROM sqlite_master WHERE name='vectors'").fetchall()
        assert t == []


# ── #169: 記号トークン除去 / 先頭 NOT / --db ──────────────────────────────


def test_symbol_only_tokens_dropped_from_query():
    q = query.to_fts_query("C++入門")
    assert '"++"' not in q
    assert '""' not in q
    idx = Index(":memory:")
    idx.add_document("/x/c.md", "C++入門の本です")
    assert idx.search(q)
    idx.close()


def test_symbol_only_query_returns_empty_without_error():
    idx = Index(":memory:")
    idx.add_document("/x/c.md", "C++入門の本です")
    assert idx.search(query.to_fts_query("+++")) == []
    idx.close()


def test_leading_not_keeps_negation_semantics():
    idx = Index(":memory:")
    idx.add_document("/x/a.md", "machine learning basics")
    idx.add_document("/x/b.md", "deep learning basics")
    paths = {r.path for r in idx.search(query.to_fts_query("NOT machine learning"))}
    assert paths == {"/x/b.md"}
    idx.close()


def test_only_negative_query_returns_empty():
    idx = Index(":memory:")
    idx.add_document("/x/a.md", "machine learning basics")
    idx.add_document("/x/b.md", "deep learning basics")
    assert idx.search(query.to_fts_query("NOT machine")) == []
    idx.close()


def test_cli_db_sets_env_before_uvicorn(monkeypatch):
    import uvicorn

    from searchengine import server

    monkeypatch.delenv("SEARCH_DB", raising=False)
    seen = {}

    def fake_run(*a, **kw):
        seen["env"] = os.environ.get("SEARCH_DB")

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["server", "--db", "/tmp/x169.db"])
    monkeypatch.setattr(server, "_DB_PATH", server._DB_PATH)
    server._cli()
    assert seen["env"] == "/tmp/x169.db"
    monkeypatch.delenv("SEARCH_DB", raising=False)


def _leading_not_paths(q, docs):
    idx = Index(":memory:")
    for path, text in docs.items():
        idx.add_document(path, text)
    paths = {r.path for r in idx.search(query.to_fts_query(q))}
    idx.close()
    return paths


def test_leading_not_multiple_negations():
    docs = {
        "/x/a.md": "machine basics",
        "/x/b.md": "deep basics",
        "/x/c.md": "plain basics",
    }
    assert _leading_not_paths("NOT machine NOT deep basics", docs) == {"/x/c.md"}


def test_leading_not_japanese_negated_word_is_whole_group():
    docs = {
        "/x/a.md": "機械学習 入門",
        "/x/b.md": "深層学習 入門",
    }
    assert _leading_not_paths("NOT 機械学習 入門", docs) == {"/x/b.md"}


def test_leading_not_only_negatives_empty_english():
    assert _leading_not_paths("NOT a", {"/x/a.md": "a b"}) == set()
    assert _leading_not_paths("NOT a NOT b", {"/x/a.md": "c"}) == set()


def test_leading_not_or_is_dropped_not_syntax_error():
    # `NOT a OR b` は OR を保持せず `b NOT a` として扱う（仕様固定）
    docs = {"/x/a.md": "a b", "/x/b.md": "b c"}
    assert _leading_not_paths("NOT a OR b", docs) == {"/x/b.md"}
