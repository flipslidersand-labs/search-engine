"""HTTP /search と MCP search のパラメータ共通化 (#131)。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from mcp import types

from searchengine import hybrid, mcp_server, search_params
from searchengine.index import Index
from searchengine.mcp_server import TOOLS, create_server
from searchengine.search_params import SearchParams, search_input_schema


def _call(name: str, args: dict) -> types.CallToolResult:
    handler = create_server().get_request_handler("tools/call")
    params = types.CallToolRequestParams(name=name, arguments=args)
    return asyncio.run(handler.handler(None, params))


def _search_tool() -> types.Tool:
    return next(t for t in TOOLS if t.name == "search")


def test_mcp_schema_generated_from_model():
    schema = _search_tool().input_schema
    assert schema == search_input_schema()
    assert set(schema["properties"]) == set(SearchParams.model_fields)
    assert schema["required"] == ["query"]


def test_mcp_schema_includes_nugget_mode():
    enum = _search_tool().input_schema["properties"]["mode"]["enum"]
    assert "nugget" in enum
    assert tuple(enum) == search_params.SEARCH_MODES


def test_score_decimals_is_six():
    assert search_params.SCORE_DECIMALS == 6


def test_mcp_search_score_rounded_to_six_digits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = str(tmp_path / "t.db")
    monkeypatch.setattr(mcp_server, "_DB_PATH", db)
    doc = tmp_path / "a.md"
    doc.write_text("# Hello\n\nPython document about python.", encoding="utf-8")
    idx = Index(db)
    idx.add_document(str(doc), doc.read_text(), doc_type="markdown")
    idx.close()

    monkeypatch.setattr(mcp_server, "search_hits", lambda _i, _p: [(_Hit(), 0.123456789)])
    res = _call("search", {"query": "python", "mode": "keyword"})
    assert not res.is_error
    assert json.loads(res.content[0].text)["results"][0]["score"] == 0.123457


class _Hit:
    path = "p"
    chunk_index = 0
    snippet = "s"


def test_mcp_search_invalid_mode_is_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mcp_server, "_DB_PATH", str(tmp_path / "t.db"))
    res = _call("search", {"query": "x", "mode": "bogus"})
    assert res.is_error
    assert "error" in json.loads(res.content[0].text)


def test_mcp_search_nugget_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = str(tmp_path / "t.db")
    monkeypatch.setattr(mcp_server, "_DB_PATH", db)
    filler = " ".join(f"Filler sentence number {i} about nothing." for i in range(30))
    doc = tmp_path / "long.txt"
    doc.write_text(
        f"Alpha overview starts here. {filler} The zanzibar protocol requires quorum.",
        encoding="utf-8",
    )
    idx = Index(db)
    idx.add_document(str(doc), doc.read_text(), doc_type="text")
    idx.close()

    def fts_only(i, parsed, limit=10):
        return [hybrid.Fused(hit=h, rrf=h.score) for h in i.search(parsed.fts, limit=limit)]

    monkeypatch.setattr(hybrid, "search", fts_only)
    monkeypatch.setattr(mcp_server, "_open_index", lambda want_vector=False: Index(db))
    res = _call("search", {"query": "zanzibar", "mode": "nugget", "nuggets_per_chunk": 1})
    assert not res.is_error, res.content[0].text
    payload = json.loads(res.content[0].text)
    assert payload["mode"] == "nugget"
    assert "zanzibar protocol requires quorum" in payload["results"][0]["snippet"]
