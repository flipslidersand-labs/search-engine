# 分析: search-engine

- 更新日: 2026-12-27
- 対象: `d969da5`
- 結論: 検索の入口は共通化が進み、main で 509 件のテストが通っている。一番の弱点は、`/ask` が見つけた文書の短い抜粋しか生成に渡さないこと。

このファイルは、改修の前に読む指針と問題点の一覧です。数字の推移は [metrics.csv](metrics.csv)、リポの概要と現状は [README](../README.md) にあります。コードは動かしていません。書いてあるのは、ソースとテストを読んで分かることと、GitHub の記録から言えることだけです。README・CHANGELOG・metrics.csv・workflow・Docker と配備の設定は、今回は中身を確認していません(未確認)。

## 指針

- 検索のモードや上限を変えるときは、`searchengine/search.py` の `run_search` と `searchengine/search_params.py` を直す。`server.py` と `mcp_server.py` に分岐を書き足さない。`cli.py` の `cmd_search` には自前の分岐が残っているので、モードを足すときは一緒に見る。
- 索引は `searchengine/config.py` の `open_index` で開く。環境変数は `load_settings` のように呼び出し時に読む。import 時に環境変数を読む定数を増やさない(`server.py`・`mcp_server.py`・`llm.py`・`schema_gen/api.py` に残っている)。
- HTTP と MCP で受け取ったパスは、必ず `searchengine/security.py` の `validate_index_path` に通し、`ingest.iter_files` には `allowed_index_dirs()` を渡す。入口ごとに別の検証を書かない。
- `searchengine/index.py` の書き込みを変えるときは、埋め込みや LLM の呼び出しを最初の DELETE より前に済ませる。全文索引とベクトルは同じ commit に入れ、失敗したら rollback する。
- `chunks_fts` の `content` は検索用に加工した文、`original` は原文。表示や生成に使うのは `original`。`content` の作り方を変えたら `_SCHEMA_VERSION` を上げ、古い DB の移行とテストを同じ PR に入れる。
- `searchengine/tokenizer.py` には fugashi を使う経路と使わない経路がある。main の CI で確かめられているのは使わない方なので、変えるときは両方の出力を手元で確かめる(R6)。
- チャンクの大きさやトークンの上限を変えるときは、`scripts/eval_vector_guard_passk.py` の合格条件を、結果を見る前に決める。テストでは実際の埋め込みサービスや Ollama を呼ばず、スタブを使う。

## 観点別の評価

| 観点 | 評価 | 根拠 |
|---|---|---|
| 目的と構成 | 注意 | 文書検索・質問応答・表データの構造解析(`schema_gen`)が 1 つのパッケージにある。HTTP と MCP の検索は `run_search` と `SearchParams` に寄った。一方、`create_vector_store` と `DiscordNotifier` は本体から呼ばれていない(R8、#170) |
| 正しさとテスト | 注意 | main の CI で 509 件成功・4 件 skip、カバレッジ 94.89%(2026-12-21 の実行ログ。下限は 80%)。本体の Python 4,484 行に対しテストは 5,498 行。弱いのは、生成に渡す文(R1)、埋め込みが変わったときの索引(R2)、任意の依存を使う経路(R6) |
| 運用と監視 | 注意 | 検索・索引・質問応答の件数と失敗を Prometheus 形式で出す(`searchengine/metrics.py`)。埋め込みサービスが落ちてもローカルに切り替えて続ける。弱いのは、切り替え中に作った索引が後で使われなくなること(R2)と、CLI と MCP の索引が 1 ファイルの失敗で止まること(R9) |
| 進み方 | 注意 | 2026-11-27 以降のマージは 11 本。open の PR は 1 本。open の Issue 9 件のうち 4 件に `needs-human` が付く。#136 と #140 は対応する PR(#196、#201)がマージ済みだが open のまま。#147 と #148 は指摘をためる受け箱で、直し終えた指摘にもチェックが入っていない |
| 文書 | 注意 | 設計の決定は `docs/adr/` に 3 本ある。ただし 3 本とも Draft のままで、見直し期限の 2026-11-17 を過ぎている。`docs/mcp-setup.md` は今のツールと合っていない(R4) |

補足: 2026-12-06〜26 の実行のうち新しい 40 件は、CI・gitleaks・pip-audit のすべてが成功している。

## 改善点

### R1 質問応答に、抜粋でなくチャンクの原文を渡す

- 優先: 高
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `searchengine/rag.py` の `ask` は、検索結果の `snippet` をつないで LLM に渡す。`snippet` は画面表示用で、キーワード検索では最大 12 トークンの抜き出し、ベクトル検索では先頭 120 字(`searchengine/index.py` の `search` と `_to_hit`)。答えがチャンクの後ろの方にあると、LLM には届かない。原文を返す `get_chunk_text` は既にあり、nugget モードは使っている。`tests/test_rag.py` は、LLM に送った文の中身を確かめていない
- 直し方: `ask` で `index.get_chunk_text` を呼び、原文を文脈に入れる。応答の `sources` の `snippet` は今のまま残す。全体の長さに上限を決め、超えたら順位の低いチャンクから落とす
- 完了条件: 120 字より後ろに答えがある文書で、LLM に送る文にその答えが入ることを、keyword と vector の両方で確かめるテストが通る
- Issue: なし

### R2 埋め込みの種類が変わったら、ベクトルを作り直す

- 優先: 高
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `searchengine/index.py` の `add_document` は、本文のハッシュが同じでベクトルが 1 件でもあれば何もしない。どのモデルで作ったかは記録していない。`searchengine/embedder.py` の `FallbackEmbedder` は、サービスが落ちるとローカルの埋め込みに切り替える。次元が違えば、復旧後の検索で `searchengine/vector_store.py` がその行を除外し、索引し直しても直らない。次元が同じ別モデルなら、除外されずに混ざる
- 直し方: `vectors` に、作った埋め込みの種類と次元を持たせる。`_vectors_missing` で今の埋め込みと比べ、違えば作り直す。記録の無い古い行は「不明」として作り直す。トークナイザと文脈の前置き(`use_contextual_prefix`)の設定も、変わると同じことが起きるので、一緒に記録するか決める
- 完了条件: 次元の違う埋め込みと、次元が同じで名前の違う埋め込みのそれぞれで、同じ本文を索引し直すとベクトルが入れ替わるテストが通る
- Issue: #148(受け箱の中の 1 行。次元が変わる場合だけ)

### R3 消えたファイルを索引から外す

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `Index.remove_document` を呼ぶのは `tests/test_search.py` だけ。CLI・HTTP・MCP の索引は、見つかったファイルを足すだけで、消したファイルや名前を変えたファイルを外さない。古い文書が検索と質問応答に出続ける
- 直し方: ディレクトリを索引するとき、その配下で DB にあってディスクに無い文書を `remove_document` で外す指定を、共通の関数として 1 つ作る。既定では外さず、外した件数を返す。指定したディレクトリの外の文書には触らない
- 完了条件: ファイルを 1 つ消して指定付きで索引し直すと、検索に出なくなり、別のディレクトリの文書は残るテストが通る
- Issue: なし

### R4 MCP の手順書を、今のツールに合わせる

- 優先: 中
- 観点: 文書
- 状態: 未着手
- 根拠: `docs/mcp-setup.md` は `search`・`ask`・`index` に `db` という引数があると書くが、`searchengine/mcp_server.py` の `TOOLS` には無い。`index` に必須の `ALLOWED_INDEX_DIRS` が設定例にも環境変数の表にも無いので、手順どおりに登録すると `index` は必ず失敗する。`nugget` モードも載っていない
- 直し方: `db` の行を消し、`ALLOWED_INDEX_DIRS` と `nugget` を足す。引数の表が `TOOLS` の `input_schema` とずれたら落ちるテストを `tests/` に置く
- 完了条件: 手順書の引数の表と `TOOLS` の引数名が一致することを確かめるテストが通り、設定例に `ALLOWED_INDEX_DIRS` がある
- Issue: なし

### R5 OLLAMA_MODEL を、どの入口でも効くようにする

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `searchengine/server.py` の `AskRequest.model` は既定値が `qwen2.5:7b` に固定されていて、そのまま `rag.ask` に渡る。HTTP の `/ask` では、環境変数 `OLLAMA_MODEL` を変えても使われない。`searchengine/contextual.py` が使う `OllamaClient` の既定のモデル名も、`searchengine/llm.py` の定数で固定。効くのは MCP の `ask` だけ
- 直し方: `AskRequest.model` の既定を `None` にして、`load_settings().ollama_model` を使う。`OllamaClient` の既定も、呼び出し時に `load_settings` から取る
- 完了条件: `OLLAMA_MODEL` を変えると、HTTP の `/ask` と文脈の前置きの両方で、Ollama に送るモデル名が変わるテストが通る
- Issue: #140(設定の共通化。ここに書いたずれは本文に無い)

### R6 任意の依存を入れたテストを CI で走らせる

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: main の CI では、Excel 出力のテスト 3 件が skip になる。`tests/test_phrase_order.py` と `tests/test_tokenize_pinning.py` は fugashi が無いときだけ動く作りで、CI ではこちらが動いている。fugashi を使う経路のフレーズ検索は、語順が原文どおりにならないと `searchengine/tokenizer.py` に書いてある。Qdrant のテストはモックだけで、`requirements-optional.lock.txt` の qdrant-client 1.20.0 で実際に動くかは未確認
- 直し方: `requirements-optional.lock.txt` を入れて pytest を走らせるジョブを 1 つ足す。fugashi の経路に、索引と検索が通る最小のテストを足す。Qdrant は R8 で残すと決めたときだけ、メモリ上の Qdrant で確かめる
- 完了条件: 新しいジョブのログで Excel の 3 件が成功し、fugashi を使う経路のテストが 1 件以上動く
- Issue: #148(受け箱の中の 1 行。fugashi の語順だけ)

### R7 トークン上限のガードが、検索の質を落としていないか測る

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: ベクトル索引のときだけ、チャンクを推定 440 トークン以下に分け直す(`searchengine/chunker.py`)。#110 の記録では、チャンクは 342 個から 1,971 個に増え、検索の当たりやすさ(Pass@k)への影響は未測定。比べるスクリプト `scripts/eval_vector_guard_passk.py` はマージ済みで、合格条件も書いてある
- 直し方: 100 件以上の質問と正解の組を用意し、`--dry-run` で件数を確かめてから、人が埋め込みサービスの鍵を使って実行する。不合格なら `EMBED_TOKEN_BUDGET` かチャンクの大きさを変えて測り直す
- 完了条件: k・質問の数・両条件の Pass@k・合否が #110 に書かれている
- Issue: #110

### R8 Qdrant をつなぐか外すかを決める

- 優先: 中
- 観点: 目的と構成
- 状態: 未着手
- 根拠: `searchengine/vector_store.py` の先頭は、`QDRANT_URL` があれば Qdrant を使うと書いている。実際は `searchengine/index.py` が SQLite 用の実装を直接使い、`create_vector_store` を呼ぶのはテストだけ。`QDRANT_URL` を設定しても、エラーも出ずに SQLite のまま動く
- 直し方: #168 のコメントの推奨(SQLite に一本化し、切り替えの関数と設定を消す)で進めてよいかを人が決める。決めたら ADR-002 の状態を Draft から変え、同じ PR でコードと説明を合わせる
- 完了条件: `create_vector_store` が本体から呼ばれているか、リポから消えているかのどちらかで、ADR-002 が Draft でない
- Issue: #168

### R9 CLI と MCP の索引も、1 ファイルの失敗で止めない

- 優先: 低
- 観点: 運用と監視
- 状態: 未着手
- 根拠: HTTP の `/index` は、失敗したファイルを数えて次へ進む(`searchengine/server.py` の `index_files`)。`searchengine/cli.py` の `cmd_index` と `searchengine/mcp_server.py` の `index` にはこの処理が無く、読めないファイルが 1 つあると残りを索引しないまま終わる。MCP は更新時刻(`mtime`)も渡していない
- 直し方: ファイルを列挙して `add_document` を呼ぶ繰り返しを共通の関数に出し、3 つの入口から使う。成功と失敗の件数を返し、CLI は失敗があれば 0 以外で終わる
- 完了条件: 途中の 1 ファイルで例外を起こしても残りが索引され、失敗の件数が返ることを、3 つの入口で確かめるテストが通る
- Issue: なし
