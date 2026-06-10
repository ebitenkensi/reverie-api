CREATE TABLE message (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    role          TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    content       TEXT    NOT NULL,
    token_est     INTEGER NOT NULL,
    consolidated  INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX idx_message_unconsolidated ON message (consolidated) WHERE consolidated = 0;

CREATE TABLE memory (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    summary       TEXT    NOT NULL,
    importance    REAL    NOT NULL,
    resolution    INTEGER NOT NULL DEFAULT 0,
    embedding     BLOB    NOT NULL,
    created_turn  INTEGER NOT NULL,
    updated_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE user_profile (
    version       INTEGER PRIMARY KEY,
    body          TEXT    NOT NULL,
    update_cursor INTEGER NOT NULL,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE system_state (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    turn_counter  INTEGER NOT NULL DEFAULT 0
);
INSERT INTO system_state (id, turn_counter) VALUES (1, 0);