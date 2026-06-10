# reverie-api

OpenAI 互換チャット補完 API のクライアントとアップストリームの間に立つ
透過プロキシ。階層構造をもつ長期記憶（message / memory / user_profile）に
基づく動的システムプロンプトを注入し、クライアントの改変を一切要求しない。

## 特徴

- **透過プロキシ**: `/v1/chat/completions` を横取りし、記憶に基づくシステムプロンプトを注入して上流へ転送。その他の `/v1/*` パスはすべて素通し
- **階層記憶**: メッセージ → 要約圧縮（memory） → 人物像（user_profile）の3層構造
- **コサイン類似度検索**: 埋め込みベクトルによる関連記憶の検索（ベクトルDB不要）
- **忘却カスケード**: 減衰 → 劣化 → 削除による自然な記憶の消失
- **ストリーム対応**: SSE 中継 + `delta.content` 蓄積。クライアント切断時は部分内容を破棄
- **単一バイナリ**: 外部ミドルウェア不要。SQLite 単一ファイルで全状態を管理

## 必要条件

- Rust 2024 edition（1.85+）
- 上流 OpenAI 互換サーバ（llama.cpp server, Ollama 等）
- 埋め込みモデルを提供するサーバ（同一エンドポイントで可）

## ビルド

```sh
cargo build --release
```

## 設定

`config.toml.example` を `config.toml` にコピーして調整:

```sh
cp config.toml.example config.toml
```

環境変数 `REVERIE_<SECTION>_<KEY>` で TOML 値を上書き可能:

```sh
export REVERIE_UPSTREAM_CHAT_BASE_URL=http://my-llm:8080/v1
export REVERIE_EMBEDDING_BASE_URL=http://my-llm:8080/v1
export REVERIE_SERVER_LISTEN=0.0.0.0:8087
```

### 主要パラメータ

| パラメータ | 既定値 | 説明 |
|---|---|---|
| `server.listen` | `127.0.0.1:8087` | 待受アドレス |
| `server.db_path` | `./reverie.db` | SQLite データベースパス |
| `upstream.chat_base_url` | `http://localhost:8080/v1` | チャット上流URL |
| `upstream.api_key` | `""` | チャット上流APIキー（空なら認証なし） |
| `embedding.base_url` | `http://localhost:8080/v1` | 埋め込み上流URL |
| `embedding.model` | `qwen3-embedding` | 埋め込みモデル名 |
| `embedding.api_key` | `""` | 埋め込み上流APIキー |
| `meta.model` | `""` | メタ生成モデル（空ならリクエストのmodel流用） |
| `meta.temperature` | `0.3` | メタ生成温度 |
| `meta.max_tokens` | `512` | メタ生成最大トークン数 |
| `memory.top_k` | `3` | 類似検索取得件数 |
| `memory.maintenance_threshold` | `20` | メンテナンス発動閾値 |
| `memory.initial_importance` | `0.5` | 新規記憶の初期重要度 |
| `memory.amplification` | `0.05` | 検索時の重要度増幅量 |
| `memory.decay_rate` | `0.95` | メンテナンス時の減衰率 |
| `memory.decay_after_turns` | `50` | 減衰開始ターン数 |
| `memory.degrade_threshold` | `0.3` | 劣化閾値 |
| `memory.min_importance` | `0.1` | 削除最低重要度 |
| `memory.delete_grace_turns` | `200` | 削除猶予ターン数 |
| `memory.profile_max_chars` | `2000` | 人物像最大文字数 |

## 起動

```sh
cargo run --release
# または
./reverie-api -c /path/to/config.toml
```

初回起動時に自動的にデータベースマイグレーションが実行される。

## クライアント設定

既存の OpenAI 互換クライアントの `base_url` を reverie-api の待受アドレスに変更するだけで利用可能:

```python
# 例: Python OpenAI クライアント
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8087/v1",
    api_key="any"  # 上流のAPIキーは config.toml で設定
)
```

## アーキテクチャ

```
クライアント → reverie-api → チャット上流
                  ↓
            埋め込み上流 → メタ生成 → 注入
                  ↓
              SQLite (reverie.db)
            message / memory / user_profile
```

1. **受信**: クライアントからの `POST /v1/chat/completions` を受信
2. **注入**: 利用者発話の埋め込み → 記憶検索 → 増幅 → 人物像取得 → メタ生成 → システムプロンプト注入
3. **転送**: 修正後のリクエストを上流へ転送し、応答をクライアントへ透過
4. **記録**: 利用者・アシスタントの発話を message へ追記
5. **メンテナンス**: 未統合メッセージが閾値を超えると、要約圧縮 → 忘却 → 人物像更新をバックグラウンドで実行

## テスト

```sh
cargo test
```

## ライセンス

MIT