"""#169 項目2: 重複排除で語順が崩れ、日本語フレーズ検索が外れる回帰テスト。"""

import sqlite3

import pytest

from searchengine import query, tokenizer
from searchengine.index import Index

pytestmark = pytest.mark.skipif(
    tokenizer._HAS_FUGASHI, reason="fallback 経路のみ対象 (fugashi 経路は別件)"
)

DOC_A = "学習の基礎。機械学習のモデル"
DOC_B = "学習の学習法について"


def _paths(idx, q):
    return {h.path for h in idx.search(query.to_fts_query(q))}


def test_phrase_matches_after_repeated_token(tmp_path):
    with Index(str(tmp_path / "a.db")) as idx:
        idx.add_document("/x/a.md", DOC_A)
        assert _paths(idx, '"機械学習"') == {"/x/a.md"}


def test_phrase_with_repeated_token_still_matches(tmp_path):
    with Index(str(tmp_path / "a.db")) as idx:
        idx.add_document("/x/b.md", DOC_B)
        assert _paths(idx, '"学習の学習法"') == {"/x/b.md"}


def test_tokenize_ordered_keeps_duplicates_and_tokenize_unchanged():
    assert tokenizer.tokenize_ordered("学習学習") == ["学習", "習学", "学習"]
    assert tokenizer.tokenize("学習学習") == ["学習", "習学"]


def _make_legacy_db(path, with_prefix_marker=False):
    """旧形式（重複排除済み content, user_version=0）の DB を作る。"""
    with Index(str(path)) as idx:
        idx.add_document("/x/a.md", DOC_A)
    conn = sqlite3.connect(str(path))
    conn.execute(
        "UPDATE chunks_fts SET content = ?",
        (tokenizer.tokenized_text(DOC_A),),
    )
    conn.execute("PRAGMA user_version = 0")
    conn.commit()
    conn.close()


def _version(path):
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def test_legacy_db_is_rebuilt_on_open(tmp_path):
    db = tmp_path / "old.db"
    _make_legacy_db(db)
    with Index(str(db)) as idx:
        assert _paths(idx, '"機械学習"') == {"/x/a.md"}
    assert _version(db) == 1


def _make_prefixed_legacy_db(path):
    """prefix 付きで索引した旧 DB（content に位置づけ説明が前置されている）。"""
    _make_legacy_db(path)
    conn = sqlite3.connect(str(path))
    conn.execute("UPDATE chunks_fts SET content = ? || ' ' || content", ("文脈 説明",))
    conn.commit()
    conn.close()


@pytest.mark.parametrize("kwargs", [{}, {"use_contextual_prefix": True}])
def test_prefixed_legacy_db_not_rebuilt_regardless_of_caller(tmp_path, caplog, kwargs):
    db = tmp_path / "old.db"
    _make_prefixed_legacy_db(db)
    with Index(str(db), **kwargs) as idx:
        row = idx.conn.execute("SELECT content FROM chunks_fts").fetchone()
    assert row[0].startswith("文脈 説明")
    assert _version(db) == 0
    assert "再索引" in caplog.text


def test_stats_cli_does_not_rebuild_prefixed_legacy_db(tmp_path, caplog):
    from searchengine import cli

    db = tmp_path / "old.db"
    _make_prefixed_legacy_db(db)
    assert cli.main(["--db", str(db), "stats"]) == 0
    assert _version(db) == 0
    assert "再索引" in caplog.text


def test_fresh_db_gets_version_1(tmp_path):
    db = tmp_path / "new.db"
    Index(str(db)).close()
    assert _version(db) == 1
