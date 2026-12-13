"""検索パラメータの共通定義（HTTP /search と MCP search で共有する, #131）。

上限・スコア丸め桁・モード一覧はここだけに置く。MCP の inputSchema は
``SearchParams.model_json_schema()`` から作る（手書きの二重管理をしない）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

from pydantic import BaseModel, Field

from .search import run_search

if TYPE_CHECKING:
    from .index import Index

SearchMode = Literal["keyword", "vector", "hybrid", "nugget"]
SEARCH_MODES: tuple[str, ...] = get_args(SearchMode)
# /ask は nugget 非対応（検索 + 生成のため）
AskMode = Literal["keyword", "vector", "hybrid"]
ASK_MODES: tuple[str, ...] = get_args(AskMode)

# スコアの丸め桁（HTTP / MCP 共通）
SCORE_DECIMALS = 6
# top_k の上限（HTTP は 422 で拒否、MCP は従来どおり 1..MCP_MAX_TOP_K にクランプ）
HTTP_MAX_TOP_K = 100
MCP_MAX_TOP_K = 20
MAX_NUGGETS_PER_CHUNK = 10


class SearchParams(BaseModel):
    """検索リクエストの共通モデル。既定値は MCP 側の既定（HTTP は明示的に渡す）。"""

    query: str = Field(description="検索クエリ")
    mode: SearchMode = Field("hybrid", description="検索モード")
    top_k: int = Field(5, description=f"取得件数（1..{MCP_MAX_TOP_K} にクランプ）")
    nuggets_per_chunk: int = Field(
        3, ge=1, le=MAX_NUGGETS_PER_CHUNK, description="nugget モードで抽出する文数"
    )

    @property
    def want_vector(self) -> bool:
        return self.mode in ("vector", "hybrid", "nugget")


def search_input_schema() -> dict:
    """MCP search ツールの inputSchema（SearchParams から生成）。"""
    schema = SearchParams.model_json_schema()
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return schema


def search_hits(idx: Index, params: SearchParams) -> list:
    """検索を実行する。nugget は hybrid の結果に抜粋を重ねる。"""
    hits = run_search(
        idx,
        params.query,
        "hybrid" if params.mode == "nugget" else params.mode,
        params.top_k,
    )
    if params.mode == "nugget":
        from .nugget import extract_nuggets

        for h, _ in hits:
            full = idx.get_chunk_text(h.doc_id, h.chunk_index)
            if full is None:
                full = h.snippet
            h.snippet = extract_nuggets(params.query, full, top_k=params.nuggets_per_chunk)
    return hits
