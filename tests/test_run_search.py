"""検索モード分岐の集約 (#130): HTTP / MCP / ask と run_search が同じヒット列を返すことを固定する。

実環境の DB・埋め込みには触れない(tmp の Index のみ。vector_search は FTS 結果の逆順で代用)。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from mcp import types

from searchengine import mcp_server, server
from searchengine.index import Index
from searchengine.rag import ask
from searchengine.search import run_search

QUERY = "python"


@pytest.fixture()
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    db_path = str(tmp_path / "t.db")
    idx = Index(db_path)
    for name, body in [
        ("a.md", "Python is a language. Python is popular."),
        ("b.md", "A snake called python lives here."),
        ("c.md", "Rust is a language too, unlike python."),
    ]:
        idx.add_document(str(tmp_path / name), body, doc_type="markdown")
    idx.close()

    def fake_vector(self, text, limit=10, filters=None):
        hits = self.search(QUERY, limit=limit, filters=filters)
        hits.reverse()
        for i, h in enumerate(hits):
            h.score = 0.1 * (i + 1)
        return hits

    monkeypatch.setattr(Index, "vector_search", fake_vector)
    monkeypatch.setattr(server, "_open_index", lambda *, want_vector=False: Index(db_path))
    monkeypatch.setattr(mcp_server, "_open_index", lambda *, want_vector=False: Index(db_path))
    return db_path


def _direct(db_path: str, mode: str) -> list[tuple[str, int, str, float]]:
    idx = Index(db_path)
    try:
        return [
            (s.hit.path, s.hit.chunk_index, s.hit.snippet, s.score)
            for s in run_search(idx, QUERY, mode, 5)
        ]
    finally:
        idx.close()


def _via_http(mode: str) -> list[tuple[str, int, str, float]]:
    r = TestClient(server.app).get("/search", params={"q": QUERY, "mode": mode, "n": 5})
    assert r.status_code == 200
    return [(h["path"], h["chunk_index"], h["snippet"], h["score"]) for h in r.json()["results"]]


def _via_mcp(mode: str) -> list[tuple[str, int, str, float]]:
    handler = mcp_server.create_server().get_request_handler("tools/call")
    params = types.CallToolRequestParams(
        name="search", arguments={"query": QUERY, "mode": mode, "top_k": 5}
    )
    res = asyncio.run(handler.handler(None, params))
    assert not res.is_error
    out = json.loads(res.content[0].text)
    return [(h["path"], h["chunk_index"], h["snippet"], h["score"]) for h in out["results"]]


def _via_ask(db_path: str, mode: str) -> list[tuple[str, int, str, float]]:
    resp = MagicMock()
    resp.json.return_value = {"message": {"role": "assistant", "content": "x"}, "model": "m"}
    idx = Index(db_path)
    try:
        with patch("httpx.post", return_value=resp):
            result = ask(idx, QUERY, mode=mode, top_k=5)
    finally:
        idx.close()
    return [(s.path, s.chunk_index, s.snippet, s.score) for s in result.sources]


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_three_entrypoints_agree(db: str, mode: str):
    direct = _direct(db, mode)
    assert len(direct) >= 2

    for rows, digits in [(_via_http(mode), 6), (_via_mcp(mode), 4), (_via_ask(db, mode), None)]:
        assert [r[:3] for r in rows] == [d[:3] for d in direct]
        for r, d in zip(rows, direct, strict=True):
            expected = d[3] if digits is None else round(d[3], digits)
            assert r[3] == pytest.approx(expected)


def test_score_selection_per_mode(db: str):
    # keyword / vector は Hit.score、hybrid は rrf(1/60 前後の正値)
    assert all(s[3] < 0 for s in _direct(db, "keyword"))  # bm25 はマイナス側が高関連
    assert [s[3] for s in _direct(db, "vector")] == pytest.approx([0.1, 0.2, 0.3])
    assert all(0 < s[3] < 0.05 for s in _direct(db, "hybrid"))
