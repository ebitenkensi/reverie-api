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
- **単一バイナリ**: 外部ミドルウェア不要。設定は `.env` ファイル一本化

## 必要条件

- Rust 2024 edition（1.85+）
- PostgreSQL（pgvector 拡張）
- 上流 OpenAI 互換サーバ（llama.cpp server, Ollama 等）
- 埋め込みモデルを提供するサーバ（同一エンドポイントで可）

## ビルド

```sh
cargo build --release
```

## 設定

`.env.example` を `.env` にコピーして調整:

```sh
cp .env.example .env
```

`.env` では `REVERIE_<SECTION>_<KEY>` 形式の環境変数で設定します。
シェルやコンテナで既に設定されている環境変数は `.env` の値より優先されます。

```sh
# .env の例
REVERIE_UPSTREAM_CHAT_BASE_URL=http://my-llm:8080/v1
REVERIE_EMBEDDING_BASE_URL=http://my-llm:8080/v1
REVERIE_SERVER_LISTEN=0.0.0.0:8087
```

### 主要パラメータ

| 環境変数 | 既定値 | 説明 |
|---|---|---|
| `REVERIE_SERVER_LISTEN` | `127.0.0.1:8087` | 待受アドレス |
| `REVERIE_SERVER_DATABASE_URL` | `postgres://reverie:reverie@localhost:5432/reverie` | PostgreSQL 接続URL |
| `REVERIE_UPSTREAM_CHAT_BASE_URL` | `http://localhost:8080/v1` | チャット上流URL |
| `REVERIE_UPSTREAM_API_KEY` | `""` | チャット上流APIキー（空なら認証なし） |
| `REVERIE_EMBEDDING_BASE_URL` | `http://localhost:8080/v1` | 埋め込み上流URL |
| `REVERIE_EMBEDDING_MODEL` | `qwen3-embedding` | 埋め込みモデル名 |
| `REVERIE_EMBEDDING_API_KEY` | `""` | 埋め込み上流APIキー |
| `REVERIE_META_MODEL` | `""` | メタ生成モデル（空ならリクエストのmodel流用） |
| `REVERIE_META_TEMPERATURE` | `0.3` | メタ生成温度 |
| `REVERIE_META_MAX_TOKENS` | `512` | メタ生成最大トークン数 |
| `REVERIE_MEMORY_TOP_K` | `3` | 類似検索取得件数 |
| `REVERIE_MEMORY_MAINTENANCE_THRESHOLD` | `20` | メンテナンス発動閾値 |
| `REVERIE_MEMORY_INITIAL_IMPORTANCE` | `0.5` | 新規記憶の初期重要度 |
| `REVERIE_MEMORY_AMPLIFICATION` | `0.05` | 検索時の重要度増幅量 |
| `REVERIE_MEMORY_DECAY_RATE` | `0.95` | メンテナンス時の減衰率 |
| `REVERIE_MEMORY_DECAY_AFTER_TURNS` | `50` | 減衰開始ターン数 |
| `REVERIE_MEMORY_DEGRADE_THRESHOLD` | `0.3` | 劣化閾値 |
| `REVERIE_MEMORY_MIN_IMPORTANCE` | `0.1` | 削除最低重要度 |
| `REVERIE_MEMORY_DELETE_GRACE_TURNS` | `200` | 削除猶予ターン数 |
| `REVERIE_MEMORY_PROFILE_MAX_CHARS` | `2000` | 人物像最大文字数 |

## 起動

```sh
cargo run --release
```

初回起動時に自動的にデータベースマイグレーションが実行される。

## クライアント設定

既存の OpenAI 互換クライアントの `base_url` を reverie-api の待受アドレスに変更するだけで利用可能:

```python
# 例: Python OpenAI クライアント
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8087/v1",
    api_key="any"  # 上流のAPIキーは環境変数 REVERIE_UPSTREAM_API_KEY で設定
)
```

## アーキテクチャ

```
クライアント → reverie-api → チャット上流
                  ↓
            埋め込み上流 → メタ生成 → 注入
                  ↓
            PostgreSQL (pgvector)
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