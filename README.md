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

- 上流 OpenAI 互換サーバ（llama.cpp server, Ollama 等）。チャット補完と埋め込みを提供する（同一エンドポイントで可）

**コンテナで動かす場合**（推奨）

- Podman または Docker（+ Compose）

**ローカルで動かす場合**

- Rust 2024 edition（1.85+）
- PostgreSQL（pgvector 拡張）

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
| `REVERIE_META_DISABLE_THINKING` | `false` | 内部呼び出しで推論出力を抑制（llama.cpp 拡張） |
| `REVERIE_META_SYNTHESIS` | `llm` | メタ生成方式（`llm`=LLM合成 / `template`=テンプレート） |
| `REVERIE_MEMORY_TOP_K` | `3` | 類似検索取得件数 |
| `REVERIE_MEMORY_SIMILARITY_THRESHOLD` | `0.0` | 注入に必要な最小コサイン類似度 |
| `REVERIE_MEMORY_MAINTENANCE_THRESHOLD` | `20` | メンテナンス発動閾値 |
| `REVERIE_MEMORY_INITIAL_IMPORTANCE` | `0.5` | 新規記憶の初期重要度 |
| `REVERIE_MEMORY_AMPLIFICATION` | `0.05` | 検索時の重要度増幅量 |
| `REVERIE_MEMORY_DECAY_RATE` | `0.95` | メンテナンス時の減衰率 |
| `REVERIE_MEMORY_DECAY_AFTER_TURNS` | `50` | 減衰開始ターン数 |
| `REVERIE_MEMORY_DEGRADE_THRESHOLD` | `0.3` | 劣化閾値 |
| `REVERIE_MEMORY_MIN_IMPORTANCE` | `0.1` | 削除最低重要度 |
| `REVERIE_MEMORY_DELETE_GRACE_TURNS` | `200` | 削除猶予ターン数 |
| `REVERIE_MEMORY_PROFILE_MAX_CHARS` | `2000` | 人物像最大文字数 |
| `REVERIE_MEMORY_DEGRADE_BATCH_LIMIT` | `0` | 1メンテナンスで劣化させる最大件数（0=無制限） |
| `REVERIE_MEMORY_MERGE_THRESHOLD` | `0.85` | 重複記憶を統合（再活性化）する類似度閾値 |

## 起動

### コンテナ（推奨）

`compose.yaml` が pgvector 付き PostgreSQL（`db`）と本体（`api`）をまとめて起動する。イメージは `Containerfile` から自動ビルドされるため `cargo build` は不要。

```sh
cp .env.example .env       # 設定を調整（上記「設定」参照）
podman compose up -d       # または: docker compose up -d
```

コンテナから DB へ届くよう、`.env` の待受と接続先をコンテナ向けにする:

```sh
REVERIE_SERVER_LISTEN=0.0.0.0:8087
REVERIE_SERVER_DATABASE_URL=postgres://reverie:reverie@db:5432/reverie
```

上流 LLM はこの compose には含まれない。`REVERIE_UPSTREAM_CHAT_BASE_URL` / `REVERIE_EMBEDDING_BASE_URL` を自前のサーバへ向けること。ホスト上で動かしている LLM へはコンテナ内の `localhost` では届かないため、ホストの IP か `host.containers.internal`（Podman）/ `host.docker.internal`（Docker）を用いる。

### ローカル開発

PostgreSQL（pgvector）を別途用意し、`.env` の `REVERIE_SERVER_DATABASE_URL` を向けたうえで:

```sh
cargo run --release
```

DB だけコンテナで立てるなら `podman compose up -d db` が手軽。

いずれの方法でも、初回起動時にデータベースマイグレーションが自動実行される。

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

### 全体像

```mermaid
flowchart LR
    Client["クライアント<br/>(OpenAI 互換)"]

    subgraph reverie["reverie-api"]
        direction TB
        Chat["POST /v1/chat/completions<br/>注入パイプライン"]
        Pass["その他の /v1/*<br/>透過プロキシ"]
        Maint["メンテナンス（背景）<br/>忘却 → 要約圧縮 → 人物像更新"]
    end

    ChatUp["チャット上流"]
    EmbUp["埋め込み上流"]
    DB[("PostgreSQL + pgvector<br/>message / memory /<br/>user_profile / system_state")]

    Client -->|チャット補完| Chat
    Client -->|その他の /v1/*| Pass

    Chat -->|埋め込み生成| EmbUp
    Chat -->|検索・増幅・記録| DB
    Chat -->|メタ生成・転送| ChatUp
    Pass -->|転送| ChatUp

    DB -.->|未圧縮が閾値超過で起動| Maint
    Maint -->|要約・劣化・人物像生成| ChatUp
    Maint -->|要約の埋め込み生成| EmbUp
    Maint -->|読み書き| DB
```

ルートは2つだけ。`POST /v1/chat/completions` は記憶注入パイプライン（`proxy::chat`）へ、それ以外の `/v1/*` はすべて無改変の透過プロキシ（`proxy::passthrough`）へ振り分ける。`/health` はヘルスチェック。

### モジュール構成

| モジュール | 役割 |
|---|---|
| `main` | 設定読込・DB接続・マイグレーション・ルータ構築・graceful shutdown |
| `config` | `.env` / 環境変数からの設定読込。`SecretString` で API キーをマスク |
| `proxy::chat` | チャット補完ハンドラ。注入・転送・ターン記録 |
| `proxy::passthrough` | チャット以外の `/v1/*` を上流へ素通し |
| `proxy::stream` | SSE 中継と `delta.content` の蓄積（ターン記録用） |
| `inject` | システムプロンプト注入の純粋関数 |
| `memory::store` | 全テーブルの CRUD と pgvector 検索 |
| `memory::consolidate` | message 群 → memory の要約圧縮・重複統合 |
| `memory::forget` | 減衰・劣化・削除の判定（純粋関数） |
| `memory::profile` | 人物像の差分統合・検証 |
| `maintenance` | 忘却 → 圧縮 → 人物像更新のオーケストレーション |
| `llm::client` | 埋め込み生成・メタ生成の OpenAI 互換クライアント |
| `llm::prompts` | 各種プロンプト定数とビルダ |
| `upstream` | HTTP クライアント生成・URL 正規化 |
| `error` | ドメインエラー型（`AppError`） |

### データモデル

PostgreSQL に4テーブル。利用者は単一・グローバルで、セッション識別は行わない。

- **`message`** — 生の発話ログ。`role`(user/assistant) / `content` / `token_est`（≒文字数 ÷ 2）/ `consolidated`（圧縮済みフラグ）。未圧縮行に部分インデックス。
- **`memory`** — 要約記憶。`summary` / `importance`(0.0–1.0) / `resolution`(0=鮮明, 1=劣化済) / `embedding vector(4096)` / `created_turn`。
- **`user_profile`** — 人物像の版管理。`version`（単調増加）/ `body` / `update_cursor`（最後に取り込んだ memory の生成ターン）。注入には常に最新版のみを用いる。
- **`system_state`** — 単一行（`id=1`）。`turn_counter` のみを保持。

> 埋め込み次元は `vector(4096)`（qwen3-embedding 準拠）にハードコードされている。別次元の埋め込みモデルを使う場合はマイグレーションの変更が必要。

---

## ロジック詳解

### リクエスト処理（注入パイプライン）

受信時、`messages` 末尾の `role:"user"` 発話を「当ターン入力」として抽出する。これが無い場合はターンとみなさず、記憶操作なしで素通しする。

当ターン入力があれば注入パイプライン（`try_injection`）を実行する:

1. **埋め込み**: 当ターン入力を埋め込み上流でベクトル化。
2. **検索**: pgvector のコサイン距離（`<=>`）で `memory` を検索。`similarity_threshold` 以上のものを類似度降順で上位 `top_k` 件取得。
3. **ヒットなし**: 記憶が無ければ注入をスキップ（素通しだがターンとしては成立）。
4. **増幅**: ヒットした記憶の `importance` を `amplification` だけ加算（上限 1.0）。ただし劣化済み（`resolution=1`）の記憶は増幅しない（後述のゾンビ・ループ回避）。
5. **人物像取得**: 最新の `user_profile` を読み込む。
6. **メタ生成**: 人物像・関連記憶・当ターン入力から動的システムプロンプトを合成。
   - `synthesis=llm`（既定）: 上流 LLM へ独立した補完を発行して合成。関連が無いとモデルが判断した場合（「特になし」/ 空出力）は注入をスキップ。
   - `synthesis=template`: LLM 呼び出しなしで固定テンプレートに埋め込む（低遅延）。
7. **注入**: 得たプロンプトを会話列へ挿入し、上流へ転送。

注入のいずれかの段階が失敗しても、リクエストは無改変のまま上流へ転送される（記憶機能はベストエフォート）。

### 注入規則（`inject`）

副作用のない純粋変換:

- 文字列 `content` を持つ `system` メッセージがあれば、その末尾に `\n\n` + プロンプトを連結（クライアント本来の指示を残す）。
- `system` メッセージが無い、または `content` が文字列でない（マルチモーダル配列など）場合は、会話列の先頭に新規 `system` メッセージを挿入。

### ターン記録とストリーム

上流応答が成功（非 4xx/5xx）した後にのみ記録を行う:

1. `turn_counter` をアトミックに +1。
2. 当ターン入力を `message` に user として追記。
3. アシスタント応答を抽出し、空でなければ assistant として追記。
4. 未圧縮 message 数が `maintenance_threshold` 以上ならメンテナンスを起動。

ストリーム（SSE）の場合は、クライアントへ生チャンクを流しながら `delta.content` を蓄積し、`[DONE]` 受信時に上記を実行する。クライアント切断や `[DONE]` 欠落時は部分内容を破棄し、ターンを記録しない。

> 上流がエラー応答（4xx/5xx）を返した場合、ターンカウンタは進めず、メッセージも記録しない。

### メンテナンス（バックグラウンド）

`maintenance_running`（`AtomicBool`）を `compare_exchange` でロックし、多重起動を防ぐ。以下を**この順**で実行する。各段は独立してエラーを捕捉・記録し、後続を止めない。

```mermaid
flowchart LR
    F["忘却<br/>forget"] --> C["要約圧縮<br/>consolidate"] --> P["人物像更新<br/>profile"]
```

**① 忘却カスケード**（`memory::forget` + `store`、SQL 側フィルタ）
- **減衰**: `created_turn` が `current_turn - decay_after_turns` より古い記憶の `importance` に `decay_rate` を乗算（1メンテナンスにつき1回）。
- **劣化（Stage 1）**: `importance < degrade_threshold` かつ `resolution=0` の記憶を、LLM で細部（固有名詞・数値・日時）を落とした曖昧な文面へ書き換え、`resolution=1` に上げる。**埋め込みは元のまま保持**する。
- **削除（Stage 2）**: `importance < min_importance` かつ `created_turn < current_turn - delete_grace_turns` の記憶を、単一の SQL `DELETE` で除去。

> **劣化記憶の埋め込みを再生成しない理由**: 曖昧化したテキストから埋め込みを作り直すと、あらゆる検索にヒットする「万能マッチャ」と化す。元の意味（例:「猫」「京都」）で検索に当たり続けるよう、表示テキストだけを曖昧化し、ベクトルは原義を保つ。同じ理由で、劣化記憶は検索ヒットしても増幅しない（曖昧 → 広範マッチ → 増幅 → 延命、というゾンビ・ループを断つ）。

**② 要約圧縮**（`memory::consolidate`）
- 未圧縮 message 群を LLM へ渡し、独立した記憶単位ごとの JSON 文字列配列として要約を得る（コードフェンス / SSE フレーミングを除去し、パース失敗時は全体を1件として扱うフォールバックあり）。空要約は破棄。
- 各要約の埋め込みを生成し、`merge_threshold`（0.85）以上の既存記憶があれば**新規作成せず再活性化**（重複防止）。無ければ `initial_importance` で新規挿入。
- 取り込んだ message に圧縮済みフラグを立てる（トランザクション内、二重圧縮防止）。

**③ 人物像更新**（`memory::profile`）
- `update_cursor` 以降に生成された memory を差分として取り出し、現行の人物像へ LLM で統合。
- `profile_max_chars` で字数制限し、空出力・不正文字（U+FFFD / 制御文字）・極端な縮小などを検証して棄却（破損出力で蓄積を壊さない）。
- 検証を通れば新版として記録し、カーソルを差分の最大 `created_turn` まで前進させる。

### 透過の扱い

- チャット以外の `/v1/*` はメソッド・パス・クエリ・ボディ・ヘッダをそのまま上流へ転送。
- hop-by-hop ヘッダ（`connection` 等）と `content-length` は除去。
- `REVERIE_UPSTREAM_API_KEY` が設定されていれば `Authorization: Bearer …` を上書き注入。空ならクライアントのヘッダを素通し。
- SSE（`text/event-stream`）はストリーム中継、それ以外はバッファして同一ステータス・ヘッダで返す。上流への接続失敗は `502 Bad Gateway`。

### reasoning モデル対応

本回答の前に `reasoning_content` を出すモデル（Gemma 等）への対策:

- 応答抽出は `content` を優先し、空なら `reasoning_content` をフォールバック採用（非ストリーム・ストリーム双方）。
- `REVERIE_META_DISABLE_THINKING=true` で、内部のメタ生成・圧縮・劣化・人物像呼び出しに `chat_template_kwargs:{enable_thinking:false}` を付与し、推論出力で `max_tokens` を使い切って空応答になるのを防ぐ（llama.cpp 拡張、既定オフ）。

## テスト

```sh
cargo test
```

## ライセンス

MIT