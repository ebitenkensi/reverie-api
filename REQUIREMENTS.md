# reverie-api 要件定義書

SPEC.md v1 に基づく要件定義。論理仕様（SPEC.md）を実装可能な技術仕様まで具体化する。
SPEC.md と本書が矛盾する場合、論理仕様は SPEC.md を、技術的決定は本書を正とする。

---

## 1. 概要

### 1.1 目的

OpenAI 互換チャット補完 API のクライアントとアップストリーム（上流）の間に立つ
透過プロキシとして動作し、階層構造をもつ長期記憶（message / memory / user_profile）に
基づく動的システムプロンプトを注入する。クライアントの改変は一切要求しない。

### 1.2 スコープ

| 含む | 含まない |
|------|----------|
| `/v1/chat/completions` の横取り・注入・転送 | 認証・マルチユーザー・マルチテナント |
| ストリーム / 非ストリーム双方の透過 | セッション識別 |
| 記憶の蓄積・要約圧縮・忘却・人物像更新 | 上流 LLM 自体のホスティング |
| その他互換エンドポイントの素通し転送 | Web UI（将来拡張） |

### 1.3 前提・制約

- 利用者は一人。記憶ストアは単一・グローバル。
- 上流は OpenAI 互換（`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`）を提供する。
  ローカル LLM サーバ（llama.cpp server, Ollama 等）を主要ターゲットとする。
- 埋め込み生成も OpenAI 互換 `/v1/embeddings` 経由で行う（既定モデル: `qwen3-embedding`）。
  チャット上流と埋め込み上流は別エンドポイントを指定可能とする。

---

## 2. 機能要件

### FR-1 プロキシ（透過要件）

- **FR-1.1** `POST /v1/chat/completions` を受信し、注入処理を施した上で上流へ転送し、応答を返す。
- **FR-1.2** リクエスト/レスポンスの未知フィールドは改変せず透過する。
  リクエストボディは型付き構造体へ完全デシリアライズせず、`serde_json::Value` として保持し
  `messages` 配列のみ操作する。
- **FR-1.3** `stream: true` の場合、上流の SSE をそのままクライアントへ中継しつつ、
  `choices[0].delta.content` を連結してアシスタント応答全文を蓄積する。
  `[DONE]` 受信をもって応答完了とする。
- **FR-1.4** チャット補完以外のパス（`/v1/models` 等、`/v1/*` 全般）は、
  メソッド・ヘッダ・ボディを保ったまま上流へ素通し転送する。
- **FR-1.5** 上流がエラーを返した場合、ステータスコード・ボディをそのまま透過する。
  この場合ターンは不成立とし、message への取り込みとターンカウンタの確定を行わない。

### FR-2 ターン処理

- **FR-2.1** 受信したリクエストの `messages` 末尾から最も新しい `role: "user"` の発話を
  「当ターン入力」として特定する。
- **FR-2.2** 利用者発話が存在しないリクエストはターンとして扱わず、注入も記憶取り込みも行わず
  そのまま透過する（FR-1 のみ適用）。
- **FR-2.3** ターン成立時、`system_state.turn_counter` を +1 する。
- **FR-2.4** 当ターン入力の埋め込みを生成し、memory をコサイン類似度で検索して上位 K 件を得る。
  あわせて最新版の user_profile を取得する。memory が 0 件なら注入せず転送のみ行う。
- **FR-2.5** 検索ヒットした memory の重要度に増幅量（既定 0.05）を加算する。上限 1.0。
- **FR-2.6** 検索結果と user_profile を材料に、上流へメタ生成リクエストを発行して
  動的システムプロンプト文字列を得る。
- **FR-2.7** メタ生成または埋め込み生成が失敗した場合、注入をスキップして透過転送のみ行う
  （プロキシとしての可用性を記憶機能より優先する）。失敗はログに記録する。
- **FR-2.8** 応答完了後、当ターン入力とアシスタント応答全文を message に追記する。

### FR-3 注入規則（純粋ロジック）

- **FR-3.1** 注入は `messages: Vec<Value>` と注入文字列を受け取り、新しい配列を返す
  **副作用のない純粋関数**として実装する。単体テストで全分岐を検証する。
- **FR-3.2** `role: "system"` のメッセージが存在する場合、その最初の 1 件の `content` 文字列の
  末尾に `"\n\n"` を挟んで連結する。
- **FR-3.3** システムメッセージが存在しない場合、配列の先頭に
  `{"role": "system", "content": <注入文字列>}` を挿入する。
- **FR-3.4** `content` が文字列でない（配列形式等の）システムメッセージはマルチモーダル形式と
  みなし、v1 では FR-3.3 と同様に先頭へ新規システムメッセージを挿入する。

### FR-4 記憶生成と忘却（メンテナンス）

- **FR-4.1** ターン取り込み後、未統合 message 数が N 件（既定 20）以上であれば
  メンテナンスをバックグラウンドタスクとして起動する。
  実行中の多重起動は排他フラグで防止する（後着は何もせず終了）。
- **FR-4.2** メンテナンスは `忘却 → 要約圧縮 → 人物像更新` の順で逐次実行する。
  各段の失敗は当該段のみ中断し、ログを残す（前段までの結果はコミット済みでよい）。
- **FR-4.3 忘却カスケード**
  - 減衰: `turn_counter - created_turn > 減衰開始ターン数(50)` の memory の重要度に
    減衰率（0.95）を乗じる。1 メンテナンスにつき 1 回。
  - 劣化: `重要度 < 劣化閾値(0.3) かつ 解像度 = 0` の memory を LLM で曖昧化した文面に
    書き換え、解像度を 1 にし、埋め込みを再生成する。
  - 削除: `重要度 < 最小重要度(0.1) かつ turn_counter - created_turn > 削除猶予(200)`
    の memory を削除する。
- **FR-4.4 要約圧縮**: 未統合 message 群を時系列で LLM に渡し、1 件以上の memory
  （要約文の JSON 配列）を生成する。各 memory に初期重要度（0.5）、解像度 0、
  現在のターンカウンタ、埋め込みを与えて保存し、入力 message に統合済みフラグを立てる。
  保存とフラグ更新は同一トランザクションで行う。
- **FR-4.5 人物像更新**: `created_turn > user_profile.update_cursor` の memory を差分として
  取り出し、現行 user_profile 本文を土台に LLM で統合して新版を生成する。
  本文は上限文字数（2000）以内に凝縮させる。新版の挿入とカーソル前進を同一
  トランザクションで行う。差分 memory が 0 件なら何もしない。

### FR-5 設定

- **FR-5.1** SPEC.md §9 の全パラメータと、上流 URL・埋め込み URL・モデル名・待受アドレス・
  DB 接続URLを環境変数で外部から調整可能とする（§8 参照）。

---

## 3. 非機能要件

| ID | 要件 |
|----|------|
| NFR-1 | **透過性**: 注入対象以外のバイト列・フィールドを改変しない。SSE のチャンク境界・イベント形式を崩さない |
| NFR-2 | **可用性**: 記憶系（埋め込み・メタ生成・DB）の障害時もプロキシ機能は継続する |
| NFR-3 | **遅延**: 注入による追加遅延はメタ生成 1 呼び出し + 埋め込み 1 呼び出し分のみ。メンテナンスは応答経路をブロックしない |
| NFR-4 | **単一バイナリ**: 外部ミドルウェア（ベクトル DB 等）に依存しない。ストアは SQLite 単一ファイル |
| NFR-5 | **観測性**: `tracing` による構造化ログ。ターン処理・メンテナンス各段の開始/終了/失敗を記録 |
| NFR-6 | **データ保全**: 状態遷移を伴う更新はトランザクションで原子的に行う |
| NFR-7 | **コード品質**: 100 行超の関数・4 重超のネストを禁止。注入・忘却判定等のドメインロジックは I/O から分離した純粋関数とする |

---

## 4. 技術スタック

| 領域 | 採用 | 根拠 |
|------|------|------|
| 言語 | Rust (edition 2024) | 既存プロジェクトとの統一 |
| Web | axum 0.8 | 同上。SSE 中継は `axum::body::Body::from_stream` で実現 |
| 非同期 | tokio 1 (`macros`, `rt-multi-thread`, `net`, `signal`) | |
| HTTP クライアント | reqwest 0.12 (`json`, `rustls-tls`, `stream`) | 上流転送・埋め込み・メタ生成 |
| DB | PostgreSQL + pgvector + sqlx 0.8 (`runtime-tokio`, `postgres`, `migrate`, `chrono`, `macros`) | pgvector でコサイン類似度検索。`migrations/` で管理 |
| ベクトル検索 | pgvector (`<=>` 演算子) | 忘却カスケードにより memory 件数は高々数百〜数千。pgvector でコサイン類似度を計算 |
| シリアライズ | serde / serde_json | リクエスト透過のため `Value` ベースで操作 |
| 設定 | 環境変数 (`.env`) | dotenvy で `.env` を読み込み、`REVERIE_<SECTION>_<KEY>` 形式で指定 |
| ログ | tracing + tracing-subscriber | |
| エラー | thiserror（ライブラリ層）/ anyhow（バイナリ層） | |

採用しないもの: ベクトル DB（Qdrant 等）、ORM、フレームワーク付き RAG ライブラリ。
小さいものは美しい。

---

## 5. アーキテクチャ

### 5.1 構成図

```mermaid
flowchart LR
    client["クライアント<br>(無改変)"]
    subgraph reverie["reverie-api"]
        db[("PostgreSQL<br>pgvector")]
    end
    chat["チャット上流<br>(OpenAI互換)"]
    embed["埋め込み上流<br>/v1/embeddings"]

    client -- "POST /v1/chat/completions" --> reverie
    reverie -- "応答透過 (SSE/JSON)" --> client
    reverie <-- "転送 / メタ生成" --> chat
    reverie <-- "埋め込み生成" --> embed
```

### 5.2 モジュール構成

コードを長くするより、ディレクトリ構成で責務を分ける。

```
src/
├── main.rs              # 起動・設定読込・ルーティング・AppState 構築
├── config.rs            # Config 構造体、環境変数の読込
├── error.rs             # ドメインエラー型
├── proxy/
│   ├── mod.rs
│   ├── chat.rs          # /v1/chat/completions ハンドラ（ターン処理の編成）
│   ├── passthrough.rs   # その他 /v1/* の素通し転送
│   └── stream.rs        # SSE 中継 + delta 蓄積
├── inject.rs            # 注入規則（純粋関数のみ。I/O 禁止）
├── llm/
│   ├── mod.rs
│   ├── client.rs        # 上流 OpenAI 互換クライアント（補完・埋め込み）
│   └── prompts.rs       # メタ生成・要約圧縮・曖昧化・人物像統合の各プロンプト定数
├── memory/
│   ├── mod.rs
│   ├── store.rs         # sqlx による CRUD（message / memory / profile / state）
│   ├── search.rs        # コサイン類似度・上位 K 選択（純粋関数）
│   ├── consolidate.rs   # 要約圧縮
│   ├── forget.rs        # 忘却カスケード（判定は純粋関数、適用が I/O）
│   └── profile.rs       # 人物像更新
└── maintenance.rs       # 忘却→圧縮→人物像の編成、多重起動排他
migrations/
└── 0001_init.sql
```

### 5.3 並行性

- ターン処理はリクエスト単位で独立。`turn_counter` の加算は
  `UPDATE ... SET turn_counter = turn_counter + 1 RETURNING turn_counter` で原子的に行う。
- メンテナンスは `tokio::spawn` で起動し、`AppState` 内の `AtomicBool`
  （compare_exchange）で多重起動を排他する。
- PostgreSQL は標準的な MVCC で読み書きの競合を緩和する。

---

## 6. データベーススキーマ

`migrations/0001_init.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE message (
    id            BIGSERIAL PRIMARY KEY,
    role          TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content       TEXT NOT NULL,
    token_est     BIGINT NOT NULL,
    consolidated  BOOLEAN NOT NULL DEFAULT FALSE,
    created_at    TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD HH24:MI:SS')
);
CREATE INDEX idx_message_unconsolidated ON message (consolidated) WHERE NOT consolidated;

CREATE TABLE memory (
    id            BIGSERIAL PRIMARY KEY,
    summary       TEXT NOT NULL,
    importance    DOUBLE PRECISION NOT NULL,  -- 0.0..=1.0
    resolution    INTEGER NOT NULL DEFAULT 0, -- 0=鮮明, 1=曖昧化済み
    embedding     vector(4096) NOT NULL,       -- pgvector拡張型
    created_turn  BIGINT NOT NULL,
    updated_at    TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD HH24:MI:SS')
);

CREATE TABLE user_profile (
    version       BIGINT PRIMARY KEY,          -- 単調増加（手動採番: MAX+1）
    body          TEXT NOT NULL,
    update_cursor BIGINT NOT NULL,             -- 取り込み済み memory の created_turn
    created_at    TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD HH24:MI:SS')
);

CREATE TABLE system_state (
    id            INTEGER PRIMARY KEY CHECK (id = 1),  -- 単一レコード強制
    turn_counter  BIGINT NOT NULL DEFAULT 0
);
INSERT INTO system_state (id, turn_counter) VALUES (1, 0);
```

embedding の次元数は埋め込みモデルに従う（Qwen3-VL-Embedding-8B: 4096 等）。
pgvector の `<=>` 演算子でコサイン類似度を計算する（`1 - (embedding <=> query)`）。

---

## 7. 処理仕様の詳細

### 7.1 ターン処理シーケンス（チャット補完）

```
受信 ─▶ 当ターン入力特定 ──(無ければ素通し)──▶ 透過転送して終了
  │
  ├▶ turn_counter += 1
  ├▶ 埋め込み生成 ─▶ memory 類似検索 (上位K) ─▶ 重要度増幅
  ├▶ user_profile 最新版取得
  ├▶ メタ生成（失敗時は注入スキップ）
  ├▶ inject() で messages へ注入
  ├▶ 上流へ転送 ─▶ 応答をクライアントへ透過（ストリームなら蓄積しつつ中継）
  ├▶ message へ user / assistant の 2 件を追記
  └▶ 未統合 message 数 >= N ならメンテナンス起動（spawn）
```

### 7.2 類似検索

- 類似度: pgvector の `<=>` 演算子によるコサイン距離。`1 - (embedding <=> query)` で類似度に変換する。
- SQL で上位K件を取得し、アプリ側で足切り閾値を適用する。
- 件数が忘却で抑制される前提のため、近似索引は導入しない。

### 7.3 メタ生成（動的システムプロンプト合成）

上流チャット補完への独立呼び出し。入力テンプレート（`prompts.rs`）:

- system: 「あなたは会話アシスタントの記憶担当である。以下の人物像と関連記憶をもとに、
  アシスタントが応答時に踏まえるべき背景情報を簡潔な指示文として出力せよ。
  指示文のみを出力し、前置きや説明を含めないこと。」
- user: 人物像本文 + 検索ヒット memory の要約（類似度降順、解像度・重要度は付さない）+ 当ターン入力

出力（応答本文そのもの）を注入文字列とする。`stream: false`、`temperature` は設定値
（既定 0.3）。最大トークンは設定値（既定 512）。

### 7.4 SSE 中継

- 上流応答の `Content-Type` が `text/event-stream` の場合、reqwest の `bytes_stream()` を
  そのまま axum の `Body::from_stream` へ橋渡しする。チャンクは無加工で転送する。
- 蓄積系統は転送と並行して同じストリームを観測する（`inspect` 相当）。
  `data:` 行を JSON パースし `choices[0].delta.content` を連結。パース不能行は無視する。
- クライアント切断時は上流リクエストを中断し、蓄積済みの部分応答は破棄する
  （不完全な応答を記憶しない）。

### 7.5 トークン概算

`token_est = ceil(content.chars().count() / 2)`。
日本語主体の利用を想定した粗い見積もりであり、用途は統計・将来の圧縮単位制御のみ。
正確なトークナイザは導入しない。

### 7.6 要約圧縮の入出力契約

- 入力: 未統合 message を時系列順に `発話者: 本文` 形式で連結したもの。
- LLM への指示: 「会話ログから、利用者に関する長期的に有用な事実・嗜好・出来事を抽出し、
  独立した記憶単位ごとに 1 文〜数文で要約せよ。出力は JSON 文字列配列のみとする。」
- 出力パース: `Vec<String>` として JSON デコード。コードフェンスで囲まれていれば剥がす。
  デコード失敗時は応答全文を 1 件の memory として扱う（取りこぼし防止）。

### 7.7 曖昧化（劣化 Stage 1）の入出力契約

- LLM への指示: 「以下の記憶を、細部（固有名詞・数値・日時）を落とした
  おぼろげな記憶の文面に書き換えよ。書き換え後の文面のみを出力せよ。」
- 書き換え後に埋め込みを再生成し、`summary`・`resolution=1`・`embedding` を同時更新する。
  埋め込み再生成に失敗した場合はその memory の劣化を見送る（次回メンテで再試行される）。

### 7.8 人物像統合の入出力契約

- 入力: 現行 user_profile 本文（初版時は空）+ 差分 memory の要約一覧。
- LLM への指示: 「現行の人物像に新しい記憶を統合し、{上限}文字以内の人物像記述として
  更新せよ。古い記述と矛盾する場合は新しい情報を優先せよ。本文のみを出力せよ。」
- 出力が上限文字数を超えた場合は超過分を切り詰めて保存し、警告ログを残す。

---

## 8. 設定仕様

`.env` ファイルまたはシェル/コンテナ環境変数で `REVERIE_<SECTION>_<KEY>` 形式で指定する。
シェル/コンテナ環境変数が `.env` の値より優先される（dotenvy の仕様）。
全項目に既定値があり、省略可能。

```env
REVERIE_SERVER_LISTEN=127.0.0.1:8087
REVERIE_SERVER_DATABASE_URL=postgres://reverie:reverie@localhost:5432/reverie

REVERIE_UPSTREAM_CHAT_BASE_URL=http://localhost:8080/v1   # チャット上流
REVERIE_UPSTREAM_API_KEY=                                  # 空なら Authorization を付与しない

REVERIE_EMBEDDING_BASE_URL=http://localhost:8080/v1
REVERIE_EMBEDDING_MODEL=qwen3-embedding
REVERIE_EMBEDDING_API_KEY=

REVERIE_META_MODEL=                # 空ならクライアント要求の model を流用
REVERIE_META_TEMPERATURE=0.3
REVERIE_META_MAX_TOKENS=512
REVERIE_META_DISABLE_THINKING=false  # 推論モデルの思考出力を抑制
REVERIE_META_SYNTHESIS=llm           # llm または template

REVERIE_MEMORY_TOP_K=3                 # 類似検索の取得件数 K
REVERIE_MEMORY_SIMILARITY_THRESHOLD=0.0 # 類似度の足切り閾値（0.0=無効）
REVERIE_MEMORY_MAINTENANCE_THRESHOLD=20 # メンテ閾値 N
REVERIE_MEMORY_INITIAL_IMPORTANCE=0.5
REVERIE_MEMORY_AMPLIFICATION=0.05
REVERIE_MEMORY_DECAY_RATE=0.95
REVERIE_MEMORY_DECAY_AFTER_TURNS=50
REVERIE_MEMORY_DEGRADE_THRESHOLD=0.3
REVERIE_MEMORY_MIN_IMPORTANCE=0.1
REVERIE_MEMORY_DELETE_GRACE_TURNS=200
REVERIE_MEMORY_PROFILE_MAX_CHARS=2000
REVERIE_MEMORY_DEGRADE_BATCH_LIMIT=0   # 1メンテサイクルあたりの劣化上限（0=無制限）
REVERIE_MEMORY_MERGE_THRESHOLD=0.85    # 重複統合の類似度閾値
```

---

## 9. エラーハンドリング方針

| 障害 | 振る舞い |
|------|----------|
| 上流チャット到達不能 | 502 を返す。ターン不成立（カウンタ・記憶とも更新しない） |
| 上流が 4xx/5xx | ステータス・ボディを透過。ターン不成立 |
| 埋め込み/メタ生成失敗 | 注入スキップで透過転送続行（FR-2.7）。message 取り込みは行う |
| DB 障害（ターン中） | 注入スキップ + 取り込みスキップで透過転送続行。ERROR ログ |
| メンテナンス中の LLM/DB 障害 | 当該段で中断、コミット済み前段は維持（FR-4.2） |
| クライアント切断（ストリーム中） | 上流中断、部分応答は記憶しない（§7.4） |

---

## 10. テスト方針

- **単体（純粋関数）**: `inject.rs`（既存 system あり/なし/非文字列 content）、
  `search.rs`（top_k・次元不一致）、`forget.rs` の判定ロジック（減衰・劣化・削除の境界値）。
- **統合**: `sqlx::test` で in-memory SQLite を用い、store・consolidate・profile の
  トランザクション整合を検証。LLM 呼び出しはモックサーバ（`wiremock` 等の OpenAI 互換
  スタブ）で代替する。
- **E2E（手動）**: ローカル LLM サーバを上流に、実クライアント（任意の OpenAI 互換 CLI）で
  ストリーム/非ストリーム双方の透過と注入を確認する。

---

## 11. マイルストーン

1. **M1 透過プロキシ**: 素通し転送 + SSE 中継のみ。記憶機能なし。透過性を E2E で確認
2. **M2 記憶蓄積**: message 取り込み + ターンカウンタ + DB 基盤
3. **M3 注入経路**: 埋め込み・類似検索・増幅・メタ生成・注入
4. **M4 メンテナンス**: 要約圧縮 → 人物像更新 → 忘却カスケード
5. **M5 調整**: 設定外部化の総点検・プロンプト調整・ログ整備

---

## 12. 未決事項（v1 では対象外と決定済み）

- マルチモーダル content（配列形式）内のテキスト抽出による当ターン入力特定
- 類似検索への重要度・新しさの重み付け（現状は純粋なコサイン類似度のみ）
- memory 件数の絶対上限（忘却カスケードで自然減を期待する）
- tool calls（`role: "tool"`）を含む会話の記憶への取り込み方
