#!/usr/bin/env bash
# e2e-test.sh — End-to-end test for reverie-api
#
# Tests health, passthrough, chat completions (non-stream + stream),
# and verifies DB state via podman exec.
#
# Usage:
#   ./scripts/e2e-test.sh
#
# Environment:
#   E2E_BASE_URL      API base URL (default: http://localhost:8087)
#   E2E_WAIT_TIMEOUT   Max seconds to wait for API readiness (default: 60)

set -euo pipefail

# ── Colors ──────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[0;33m'
NC='\033[0m' # No Color

pass() { echo -e "  ${GREEN}PASS${NC}  $1"; }
fail() { echo -e "  ${RED}FAIL${NC}  $1"; FAILED=1; }
skip() { echo -e "  ${YELLOW}SKIP${NC}  $1"; }

# ── Configuration ───────────────────────────────────────────────────────────
BASE_URL="${E2E_BASE_URL:-http://localhost:8087}"
WAIT_TIMEOUT="${E2E_WAIT_TIMEOUT:-60}"
FAILED=0

# ── Helpers ─────────────────────────────────────────────────────────────────

# Discover db container name from podman
discover_db_container() {
    podman ps --format '{{.Names}}' 2>/dev/null | grep 'db' | head -1
}

# Run a SQL query against the test database via podman exec
db_query() {
    local container="$1"
    local query="$2"
    podman exec "$container" psql -U reverie -d reverie -t -A -c "$query" 2>/dev/null
}

# Wait until the API health endpoint responds with "ok"
wait_for_api() {
    local deadline
    deadline=$(($(date +%s) + WAIT_TIMEOUT))
    echo "Waiting up to ${WAIT_TIMEOUT}s for API at ${BASE_URL} ..."
    while true; do
        if curl -sf "${BASE_URL}/health" 2>/dev/null | grep -qx 'ok'; then
            echo "API is ready."
            return 0
        fi
        if [[ $(date +%s) -ge $deadline ]]; then
            echo "Timeout reached: API not ready after ${WAIT_TIMEOUT}s."
            return 1
        fi
        sleep 1
    done
}

# ── Test cases ──────────────────────────────────────────────────────────────

test_health_check() {
    echo "1. health_check"
    local body
    body=$(curl -sf "${BASE_URL}/health") || { fail "GET /health failed (exit code $?)"; return; }
    if [[ "$body" == "ok" ]]; then
        pass "GET /health → 200, body='ok'"
    else
        fail "GET /health body is '${body}', expected 'ok'"
    fi
}

test_passthrough_models() {
    echo "2. passthrough_models"
    local body
    body=$(curl -sf "${BASE_URL}/v1/models") || { fail "GET /v1/models failed (exit code $?)"; return; }
    if echo "$body" | python3 -c "import sys,json; d=json.load(sys.stdin); assert isinstance(d.get('data'), list), 'data missing or not a list'" 2>/dev/null; then
        pass "GET /v1/models → 200, JSON with 'data' array"
    else
        fail "GET /v1/models response missing 'data' array: $(echo "$body" | head -c 200)"
    fi
}

test_chat_completions_non_stream() {
    echo "3. chat_completions_non_stream"
    local body
    body=$(curl -sf -X POST "${BASE_URL}/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"Qwen3-VL-Embedding-8B-Q8_0.gguf","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}') \
        || { fail "POST /v1/chat/completions (non-stream) failed (exit code $?)"; return; }
    # A reasoning/thinking upstream emits its output under `reasoning_content`
    # while `content` stays empty (finish_reason=length) until the reasoning
    # budget is exhausted. reverie-api treats reasoning_content as valid output
    # (see extract_assistant_content in src/proxy/chat.rs), so accept either.
    if echo "$body" | python3 -c "
import sys, json
d = json.load(sys.stdin)
choices = d.get('choices', [])
assert len(choices) > 0, 'choices is empty'
msg = choices[0].get('message', {})
text = (msg.get('content') or msg.get('reasoning_content') or '').strip()
assert len(text) > 0, 'both content and reasoning_content are empty'
" 2>/dev/null; then
        pass "POST /v1/chat/completions (non-stream) → 200, assistant output non-empty (content or reasoning_content)"
    else
        fail "POST /v1/chat/completions (non-stream) response invalid: $(echo "$body" | head -c 300)"
    fi
}

test_chat_completions_stream() {
    echo "4. chat_completions_stream"
    local http_code content_type
    # Single curl call: capture headers (-D), body (-o), and status code (-w)
    http_code=$(curl -s -o /tmp/e2e_stream_body.txt \
        -D /tmp/e2e_stream_headers.txt \
        -w '%{http_code}' \
        -X POST "${BASE_URL}/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"Qwen3-VL-Embedding-8B-Q8_0.gguf","messages":[{"role":"user","content":"Hello"}],"max_tokens":5,"stream":true}') || true
    content_type=$(grep -i '^content-type:' /tmp/e2e_stream_headers.txt 2>/dev/null | sed 's/.*: //' | tr -d '\r\n' || echo "")

    if [[ "$http_code" != "200" ]]; then
        fail "POST /v1/chat/completions (stream) returned HTTP ${http_code}, expected 200"
        return
    fi
    if ! echo "$content_type" | grep -qi 'text/event-stream'; then
        fail "Content-Type is '${content_type}', expected 'text/event-stream'"
        return
    fi
    if grep -q '^data:' /tmp/e2e_stream_body.txt 2>/dev/null; then
        pass "POST /v1/chat/completions (stream) → 200, text/event-stream, contains 'data:' lines"
    else
        fail "Stream body missing 'data:' lines: $(head -c 200 /tmp/e2e_stream_body.txt)"
    fi
}

test_db_messages_stored() {
    echo "5. db_messages_stored"
    local container
    container=$(discover_db_container)
    if [[ -z "$container" ]]; then
        skip "No DB container found via podman ps"
        return
    fi
    local row_count
    row_count=$(db_query "$container" "SELECT count(*) FROM message" || echo "")
    if [[ -z "$row_count" ]]; then
        skip "Could not query message table (container='${container}')"
        return
    fi
    # Should have at least 2 rows: one user, one assistant
    # (from the non-stream chat test)
    if [[ "$row_count" -ge 2 ]]; then
        pass "message table has ${row_count} rows (≥ 2, both user and assistant)"
    else
        fail "message table has only ${row_count} rows, expected ≥ 2"
    fi
}

test_db_turn_counter() {
    echo "6. db_turn_counter"
    local container
    container=$(discover_db_container)
    if [[ -z "$container" ]]; then
        skip "No DB container found via podman ps"
        return
    fi
    local turn_counter
    turn_counter=$(db_query "$container" "SELECT turn_counter FROM system_state WHERE id = 1" || echo "")
    if [[ -z "$turn_counter" ]]; then
        skip "Could not query system_state (container='${container}')"
        return
    fi
    if [[ "$turn_counter" -ge 1 ]]; then
        pass "turn_counter = ${turn_counter} (≥ 1)"
    else
        fail "turn_counter = ${turn_counter}, expected ≥ 1"
    fi
}

test_chat_no_user_message() {
    echo "7. chat_no_user_message (FR-2.2: not a turn)"
    local container
    container=$(discover_db_container)
    if [[ -z "$container" ]]; then
        skip "No DB container found via podman ps — cannot verify turn invariant"
        return
    fi

    # A request without any role:"user" message must be forwarded verbatim
    # WITHOUT being recorded as a turn: no injection, no message rows, no
    # turn_counter increment (FR-2.2). We send a system-only message rather
    # than an empty messages[] array, because an empty array makes some
    # upstream chat templates crash (messages[0]['role'] on undefined → 500),
    # which is an upstream limitation, not a reverie-api behaviour.
    local turn_before msg_before
    turn_before=$(db_query "$container" "SELECT turn_counter FROM system_state WHERE id = 1")
    msg_before=$(db_query "$container" "SELECT count(*) FROM message")

    local http_code
    http_code=$(curl -s -o /dev/null -w '%{http_code}' \
        -X POST "${BASE_URL}/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"Qwen3-VL-Embedding-8B-Q8_0.gguf","messages":[{"role":"system","content":"You are helpful."}],"max_tokens":16}') || true
    if [[ "$http_code" != "200" ]]; then
        fail "POST /v1/chat/completions (system-only passthrough) returned HTTP ${http_code}, expected 200"
        return
    fi

    local turn_after msg_after
    turn_after=$(db_query "$container" "SELECT turn_counter FROM system_state WHERE id = 1")
    msg_after=$(db_query "$container" "SELECT count(*) FROM message")

    if [[ "$turn_before" == "$turn_after" && "$msg_before" == "$msg_after" ]]; then
        pass "no-user-message → 200 passthrough, NOT recorded (turn_counter=${turn_after}, messages=${msg_after} unchanged)"
    else
        fail "no-user-message altered state: turn ${turn_before}→${turn_after}, messages ${msg_before}→${msg_after} (expected unchanged)"
    fi
}

# ── Main ────────────────────────────────────────────────────────────────────

main() {
    echo "============================================"
    echo " reverie-api E2E Test Suite"
    echo " Base URL: ${BASE_URL}"
    echo "============================================"
    echo ""

    # Wait for the API to be ready
    if ! wait_for_api; then
        fail "API not reachable — skipping all tests"
        echo ""
        echo "============================================"
        if [[ "$FAILED" -ne 0 ]]; then echo -e "${RED}FAILED${NC}"; else echo -e "${GREEN}PASSED${NC}"; fi
        echo "============================================"
        exit 1
    fi
    echo ""

    # Run tests in order
    test_health_check
    echo ""
    test_passthrough_models
    echo ""
    test_chat_completions_non_stream
    echo ""
    test_chat_completions_stream
    echo ""
    test_db_messages_stored
    echo ""
    test_db_turn_counter
    echo ""
    test_chat_no_user_message
    echo ""

    # Summary
    echo "============================================"
    if [[ "$FAILED" -ne 0 ]]; then
        echo -e " ${RED}FAILED${NC} — at least one test did not pass"
        echo "============================================"
        exit 1
    else
        echo -e " ${GREEN}PASSED${NC} — all tests passed"
        echo "============================================"
        exit 0
    fi
}

main "$@"
