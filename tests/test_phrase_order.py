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


def test_legacy_db_not_rebuilt_with_prefix(tmp_path, caplog):
    db = tmp_path / "old.db"
    _make_legacy_db(db)
    with Index(str(db), use_contextual_prefix=True) as idx:
        assert _paths(idx, '"機械学習"') == set()
    assert _version(db) == 0
    assert "再索引" in caplog.text


def test_fresh_db_gets_version_1(tmp_path):
    db = tmp_path / "new.db"
    Index(str(db)).close()
    assert _version(db) == 1
