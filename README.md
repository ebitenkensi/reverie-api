# reverie-api

**English** | [日本語](README.ja.md)

A transparent proxy that sits between a client and an upstream OpenAI-compatible
chat completion API. It injects a dynamic system prompt derived from hierarchical
long-term memory (message / memory / user_profile) to build an understanding of
the user.

## Features

- **Hierarchical memory**: a three-layer structure of messages → summarized compression (memory) → persona (user_profile)
- **Cosine similarity search**: retrieval of relevant memories via embedding vectors (no vector DB required)
- **Forgetting cascade**: natural memory decay through decay → degradation → deletion
- **Transparent proxy**: intercepts `/v1/chat/completions` to inject a memory-based system prompt and forward it upstream. All other `/v1/*` paths pass straight through.

## Architecture

### Overview

```mermaid
flowchart TB
    Client["Client"]

    subgraph reverie["reverie-api"]
        Chat["POST /v1/chat/completions<br/>injection pipeline"]
        Pass["Other /v1/*<br/>transparent proxy"]
        Maint["Maintenance (background)<br/>forget → consolidate → profile update"]
    end

    subgraph upstream["OpenAI-compatible upstream"]
        direction LR
        ChatUp["Chat upstream"]
        EmbUp["Embedding upstream"]
    end

    DB[("PostgreSQL + pgvector<br/>message / memory /<br/>user_profile / system_state")]

    Client -->|chat completion| Chat
    Client -->|other /v1/*| Pass

    Chat -->|meta generation & forwarding| ChatUp
    Chat -->|embedding generation| EmbUp
    Chat -->|search, amplify, record| DB
    Chat -.->|triggers when unconsolidated exceeds threshold| Maint
    Pass -->|forward| ChatUp

    Maint -->|summarize, degrade, generate persona| ChatUp
    Maint -->|embed summaries| EmbUp
    Maint -->|read & write| DB
```

## Requirements

- An OpenAI-compatible server (llama.cpp, Ollama, etc.) providing both an LLM and an embedding model

**Running with containers**

- Podman or Docker (+ Compose)

**Running locally**

- Rust 2024 edition (1.85+)
- PostgreSQL (with the pgvector extension)

## Quick Start

```sh
cp .env.example .env       # adjust the endpoints
podman compose up -d       # or: docker compose up -d
```

## Configuration

### Key parameters

| Environment variable | Default | Description |
|---|---|---|
| `REVERIE_SERVER_LISTEN` | `127.0.0.1:8087` | Listen address |
| `REVERIE_SERVER_DATABASE_URL` | `postgres://reverie:reverie@localhost:5432/reverie` | PostgreSQL connection URL |
| `REVERIE_UPSTREAM_CHAT_BASE_URL` | `http://localhost:8080/v1` | Chat upstream URL |
| `REVERIE_UPSTREAM_API_KEY` | `""` | Chat upstream API key (no auth if empty) |
| `REVERIE_EMBEDDING_BASE_URL` | `http://localhost:8080/v1` | Embedding upstream URL |
| `REVERIE_EMBEDDING_MODEL` | `qwen3-embedding` | Embedding model name |
| `REVERIE_EMBEDDING_API_KEY` | `""` | Embedding upstream API key |
| `REVERIE_META_MODEL` | `""` | Meta-generation model (falls back to the request's model if empty) |
| `REVERIE_META_TEMPERATURE` | `0.3` | Meta-generation temperature |
| `REVERIE_META_MAX_TOKENS` | `512` | Meta-generation max tokens |
| `REVERIE_META_DISABLE_THINKING` | `false` | Suppress reasoning output on internal calls (llama.cpp extension) |
| `REVERIE_META_SYNTHESIS` | `llm` | Meta-generation method (`llm` = LLM synthesis / `template` = template) |
| `REVERIE_MEMORY_TOP_K` | `3` | Number of results retrieved by similarity search |
| `REVERIE_MEMORY_SIMILARITY_THRESHOLD` | `0.0` | Minimum cosine similarity required for injection |
| `REVERIE_MEMORY_MAINTENANCE_THRESHOLD` | `20` | Maintenance trigger threshold |
| `REVERIE_MEMORY_INITIAL_IMPORTANCE` | `0.5` | Initial importance of a new memory |
| `REVERIE_MEMORY_AMPLIFICATION` | `0.05` | Importance amplification on retrieval |
| `REVERIE_MEMORY_DECAY_RATE` | `0.95` | Decay rate during maintenance |
| `REVERIE_MEMORY_DECAY_AFTER_TURNS` | `50` | Number of turns before decay begins |
| `REVERIE_MEMORY_DEGRADE_THRESHOLD` | `0.3` | Degradation threshold |
| `REVERIE_MEMORY_MIN_IMPORTANCE` | `0.1` | Minimum importance for deletion |
| `REVERIE_MEMORY_DELETE_GRACE_TURNS` | `200` | Grace period (in turns) before deletion |
| `REVERIE_MEMORY_PROFILE_MAX_CHARS` | `2000` | Maximum persona length in characters |
| `REVERIE_MEMORY_DEGRADE_BATCH_LIMIT` | `0` | Max memories degraded per maintenance run (0 = unlimited) |
| `REVERIE_MEMORY_MERGE_THRESHOLD` | `0.85` | Similarity threshold for merging (reactivating) duplicate memories |

### Client configuration

Point your existing OpenAI-compatible client's `base_url` to reverie-api's listen address:

```python
# Example: Python OpenAI client
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8087/v1",
    api_key="any"  # set the upstream API key via the REVERIE_UPSTREAM_API_KEY env var
)
```

## Data Model

Four tables in PostgreSQL. There is a single, global user; sessions are not identified.

- **`message`** — raw utterance log. `role` (user/assistant) / `content` / `token_est` (≈ characters ÷ 2) / `consolidated` (compressed flag). A partial index covers unconsolidated rows.
- **`memory`** — summarized memory. `summary` / `importance` (0.0–1.0) / `resolution` (0 = vivid, 1 = degraded) / `embedding vector(4096)` / `created_turn`.
- **`user_profile`** — versioned persona. `version` (monotonically increasing) / `body` / `update_cursor` (the generation turn of the last memory incorporated). Only the latest version is ever used for injection.
- **`system_state`** — a single row (`id=1`). Holds only `turn_counter`.

> The embedding dimension is hardcoded to `vector(4096)` (conforming to qwen3-embedding). Using an embedding model with a different dimension requires a migration change.

---

## Logic in Detail

### Request handling (injection pipeline)

On receipt, the trailing `role:"user"` utterance in `messages` is extracted as the "current-turn input". If it is absent, the request is not treated as a turn and passes straight through with no memory operations.

If there is a current-turn input, the injection pipeline (`try_injection`) runs:

1. **Embed**: vectorize the current-turn input via the embedding upstream.
2. **Search**: query `memory` using pgvector's cosine distance (`<=>`). Retrieve up to `top_k` entries at or above `similarity_threshold`, sorted by descending similarity.
3. **No hits**: if no memories match, skip injection.
4. **Amplify**: add `amplification` to the `importance` of each hit memory (capped at 1.0). Degraded memories (`resolution=1`) are not amplified.
5. **Fetch persona**: load the latest `user_profile`.
6. **Meta-generation**: synthesize a dynamic system prompt from the persona, relevant memories, and the current-turn input.
   - `synthesis=llm` (default): issue an independent completion to the upstream LLM to synthesize. If the model judges nothing relevant ("none" / empty output), injection is skipped.
   - `synthesis=template`: embed into a fixed template without an LLM call.
7. **Inject**: insert the resulting prompt into the conversation and forward it upstream.

If any stage of injection fails, the request is forwarded upstream unmodified.

### Injection rules (`inject`)

A pure transformation with no side effects:

- If there is a `system` message with string `content`, the prompt is appended to its end with a `\n\n` separator (preserving the client's original instructions).
- If there is no `system` message, or its `content` is not a string (e.g. a multimodal array), a new `system` message is inserted at the head of the conversation.

### Turn recording and streaming

Recording happens only after the upstream response succeeds (not 4xx/5xx):

1. Atomically increment `turn_counter` by 1.
2. Append the current-turn input to `message` as a user message.
3. Extract the assistant response and, if non-empty, append it as an assistant message.
4. If the number of unconsolidated messages reaches `maintenance_threshold`, trigger maintenance.

For streams (SSE), raw chunks are relayed to the client while `delta.content` is accumulated; the above runs upon receiving `[DONE]`. On client disconnect or a missing `[DONE]`, the partial content is discarded and the turn is not recorded.

> If the upstream returns an error response (4xx/5xx), the turn counter is not advanced and no message is recorded.

### Maintenance (background)

`maintenance_running` (an `AtomicBool`) is locked via `compare_exchange` to prevent concurrent runs. The following execute **in this order**. Each stage catches and logs errors independently without halting the rest.

```mermaid
flowchart LR
    F["Forget<br/>forget"] --> C["Consolidate<br/>consolidate"] --> P["Profile update<br/>profile"]
```

**① Forgetting cascade** (`memory::forget` + `store`, filtered SQL-side)
- **Decay**: multiply the `importance` of memories whose `created_turn` is older than `current_turn - decay_after_turns` by `decay_rate` (once per maintenance run).
- **Degradation (Stage 1)**: rewrite memories with `importance < degrade_threshold` and `resolution=0` into vague text with details (proper nouns, numbers, dates) dropped by the LLM, and raise `resolution` to 1. **The embedding is kept as-is.**
- **Deletion (Stage 2)**: remove memories with `importance < min_importance` and `created_turn < current_turn - delete_grace_turns` via a single SQL `DELETE`.

> **Why degraded memories don't get re-embedded**: re-creating an embedding from the vagued text would turn it into a "universal matcher" that hits every search. To keep it matching searches by its original meaning (e.g. "cat", "Kyoto"), only the displayed text is vagued while the vector preserves the original sense. For the same reason, degraded memories are not amplified even when they hit a search (breaking the zombie loop of vague → broad match → amplify → life extension).

**② Consolidation** (`memory::consolidate`)
- Pass the group of unconsolidated messages to the LLM and obtain summaries as a JSON string array, one per independent memory unit (with code fences / SSE framing stripped, and a fallback that treats the whole as a single entry on parse failure). Empty summaries are discarded.
- Generate an embedding for each summary; if an existing memory at or above `merge_threshold` (0.85) is found, **reactivate it instead of creating a new one** (deduplication). Otherwise insert a new memory at `initial_importance`.
- Set the consolidated flag on the incorporated messages (within a transaction, preventing double consolidation).

**③ Profile update** (`memory::profile`)
- Take the memories generated since `update_cursor` as a delta and integrate them into the current persona via the LLM.
- Apply the `profile_max_chars` length limit, and reject empty output, invalid characters (U+FFFD / control characters), extreme shrinkage, etc. (so that corrupt output doesn't break the accumulation).
- If validation passes, record it as a new version and advance the cursor to the maximum `created_turn` of the delta.

### Pass-through handling

- Non-chat `/v1/*` requests forward the method, path, query, body, and headers to the upstream unchanged.
- Hop-by-hop headers (`connection`, etc.) and `content-length` are stripped.
- If `REVERIE_UPSTREAM_API_KEY` is set, an `Authorization: Bearer …` header is injected (overriding). If empty, the client's header passes through.
- SSE (`text/event-stream`) is relayed as a stream; everything else is buffered and returned with the same status and headers. A failed upstream connection yields `502 Bad Gateway`.

### Reasoning model support

A countermeasure for models that emit `reasoning_content` before the main answer (e.g. Gemma):

- Response extraction prefers `content` and falls back to `reasoning_content` when it is empty (for both non-streaming and streaming).
- With `REVERIE_META_DISABLE_THINKING=true`, internal meta-generation, consolidation, degradation, and profile calls attach `chat_template_kwargs:{enable_thinking:false}`, preventing reasoning output from exhausting `max_tokens` and producing an empty response.

## License

Licensed under the [MIT License](LICENSE).
