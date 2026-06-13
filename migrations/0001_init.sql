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
    importance    DOUBLE PRECISION NOT NULL,
    resolution    INTEGER NOT NULL DEFAULT 0,
    embedding     vector(4096) NOT NULL,
    created_turn  BIGINT NOT NULL,
    updated_at    TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD HH24:MI:SS')
);

CREATE TABLE user_profile (
    version       BIGINT PRIMARY KEY,
    body          TEXT NOT NULL,
    update_cursor BIGINT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT TO_CHAR(NOW(), 'YYYY-MM-DD HH24:MI:SS')
);

CREATE TABLE system_state (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    turn_counter  BIGINT NOT NULL DEFAULT 0
);
INSERT INTO system_state (id, turn_counter) VALUES (1, 0);
