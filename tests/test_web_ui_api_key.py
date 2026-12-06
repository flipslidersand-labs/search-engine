"""web/index.html が X-API-Key ヘッダを送ることの静的検査"""

import re
from pathlib import Path

HTML = Path(__file__).resolve().parent.parent / "searchengine" / "web" / "index.html"


def _text():
    return HTML.read_text(encoding="utf-8")


def test_no_bare_fetch_calls():
    # fetch は apiFetch 内の 1 か所のみ（他は apiFetch 経由でヘッダが付く）
    assert len(re.findall(r"(?<![A-Za-z_.])fetch\(", _text())) == 1


def test_apifetch_sets_header_from_session_storage():
    text = _text()
    assert "'X-API-Key'" in text
    assert "sessionStorage.getItem('apiKey')" in text


def test_three_endpoints_use_apifetch():
    text = _text()
    assert len(re.findall(r"apiFetch\(", text)) == 4  # 定義 1 + 呼び出し 3
