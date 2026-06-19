//! Configuration loading via environment variables.
//!
//! Loads `.env` file (if present) then reads `REVERIE_*` environment variables.
//! Shell/container env vars take precedence over `.env` values (dotenvy behavior).

use std::fmt;

// ---------------------------------------------------------------------------
// Secret string wrapper (masks contents in Debug output)
// ---------------------------------------------------------------------------

/// A string whose [`Debug`] implementation masks the actual value.
#[derive(Clone, Default)]
pub struct SecretString(String);

impl SecretString {
    /// Create a new `SecretString`.
    pub fn new(s: String) -> Self {
        SecretString(s)
    }

    /// Expose the inner value as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("***")
    }
}

impl std::ops::Deref for SecretString {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

impl From<String> for SecretString {
    fn from(s: String) -> Self {
        SecretString(s)
    }
}

// ---------------------------------------------------------------------------
// Sub-config types
// ---------------------------------------------------------------------------

/// Server listening address and database connection URL.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Bind address, e.g. `127.0.0.1:8087`.
    pub listen: String,
    /// PostgreSQL connection URL.
    pub database_url: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8087".into(),
            database_url: "postgres://reverie:reverie@localhost:5432/reverie".into(),
        }
    }
}

/// Upstream chat-completion endpoint configuration.
#[derive(Clone)]
pub struct UpstreamConfig {
    /// Base URL of the upstream chat-completion API.
    pub chat_base_url: String,
    /// Optional API key (sent as `Authorization: Bearer <key>`).
    pub api_key: SecretString,
}

/// Manual Debug impl to mask the API key.
impl fmt::Debug for UpstreamConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamConfig")
            .field("chat_base_url", &self.chat_base_url)
            .field("api_key", &self.api_key)
            .finish()
    }
}

impl Default for UpstreamConfig {
    fn default() -> Self {
        Self {
            chat_base_url: "http://localhost:8080/v1".into(),
            api_key: SecretString::default(),
        }
    }
}

/// Embedding endpoint configuration.
#[derive(Clone)]
pub struct EmbeddingConfig {
    /// Base URL of the embedding API.
    pub base_url: String,
    /// Model name for embedding generation.
    pub model: String,
    /// Optional API key for the embedding endpoint.
    pub api_key: SecretString,
}

/// Manual Debug impl to mask the API key.
impl fmt::Debug for EmbeddingConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key)
            .finish()
    }
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:8080/v1".into(),
            model: "qwen3-embedding".into(),
            api_key: SecretString::default(),
        }
    }
}

/// Parameters for the meta-generation (dynamic system prompt) call.
#[derive(Debug, Clone)]
pub struct MetaConfig {
    /// Model override. Empty means use the client request's model.
    pub model: String,
    /// Temperature for the meta-generation call.
    pub temperature: f64,
    /// Max tokens for the meta-generation call.
    pub max_tokens: u32,
    /// When true, inject `chat_template_kwargs: {enable_thinking: false}` into
    /// internal meta-generation requests. This suppresses the long
    /// `reasoning_content` that reasoning models (e.g. gemma) emit before the
    /// real answer, which otherwise exhausts `max_tokens` and yields empty
    /// content. Off by default to preserve standard OpenAI compatibility.
    pub disable_thinking: bool,
    /// Meta-generation synthesis mode: "llm" (default) or "template".
    ///
    /// - "llm": Call the LLM to synthesize a meta-prompt from profile + memories
    ///   + user input. Higher quality but adds ~1.5-2s latency per injection.
    /// - "template": Construct the injection prompt from a fixed template without
    ///   any LLM call. Reduces injection latency to embedding-generation time only
    ///   (~0.5s). Recommended when low latency is prioritized over nuanced prompts.
    pub synthesis: String,
}

impl Default for MetaConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            temperature: 0.3,
            max_tokens: 512,
            disable_thinking: false,
            synthesis: "llm".into(),
        }
    }
}

impl MetaConfig {
    /// The configured meta-generation model, or `None` when unset.
    ///
    /// Maintenance tasks (consolidation, degradation, profile update) require
    /// an explicit model and skip themselves when this returns `None`.
    pub fn model(&self) -> Option<&str> {
        if self.model.is_empty() {
            None
        } else {
            Some(self.model.as_str())
        }
    }

    /// The sampling parameters for an internal meta-generation call.
    pub fn sampling(&self) -> MetaSampling {
        MetaSampling {
            temperature: self.temperature,
            max_tokens: self.max_tokens,
            disable_thinking: self.disable_thinking,
        }
    }
}

/// Sampling parameters for an internal meta-generation LLM call.
///
/// Bundled so callers pass one value instead of three positional arguments.
#[derive(Debug, Clone, Copy)]
pub struct MetaSampling {
    /// Sampling temperature.
    pub temperature: f64,
    /// Maximum tokens to generate.
    pub max_tokens: u32,
    /// Whether to suppress reasoning-model thinking output.
    pub disable_thinking: bool,
}

/// Memory-system tuning parameters.
#[derive(Debug, Clone)]
pub struct MemoryConfig {
    /// Number of top-K memories to retrieve during similarity search.
    pub top_k: u32,
    /// Minimum cosine similarity for a memory to be injected.
    /// Memories below this threshold are excluded even if they rank in top-K.
    /// Default 0.0 preserves current behaviour (any positive similarity passes).
    pub similarity_threshold: f64,
    /// Number of un-consolidated messages before triggering maintenance.
    pub maintenance_threshold: u32,
    /// Default importance assigned to newly created memories.
    pub initial_importance: f64,
    /// Importance increment on memory retrieval.
    pub amplification: f64,
    /// Multiplicative decay factor applied during maintenance.
    pub decay_rate: f64,
    /// Turns after which decay begins.
    pub decay_after_turns: u32,
    /// Importance threshold below which a memory enters degradation.
    pub degrade_threshold: f64,
    /// Minimum importance before a memory is eligible for deletion.
    pub min_importance: f64,
    /// Grace turns before a low-importance memory is deleted.
    pub delete_grace_turns: u32,
    /// Maximum character count for the user profile.
    pub profile_max_chars: u32,
    /// Maximum number of memories to degrade per maintenance cycle.
    /// 0 means no limit (process all eligible memories in one cycle).
    pub degrade_batch_limit: u32,
    /// Cosine similarity threshold for merging duplicate memories during
    /// consolidation. If a new summary's embedding matches an existing memory
    /// at or above this threshold, the existing memory is re-activated instead
    /// of creating a duplicate.
    pub merge_threshold: f64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            top_k: 3,
            similarity_threshold: 0.0,
            maintenance_threshold: 20,
            initial_importance: 0.5,
            amplification: 0.05,
            decay_rate: 0.95,
            decay_after_turns: 50,
            degrade_threshold: 0.3,
            min_importance: 0.1,
            delete_grace_turns: 200,
            profile_max_chars: 2000,
            degrade_batch_limit: 0,
            merge_threshold: 0.85,
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level Config
// ---------------------------------------------------------------------------

/// Application-wide configuration.
#[derive(Debug, Clone, Default)]
pub struct Config {
    /// Server settings.
    pub server: ServerConfig,
    /// Upstream chat API settings.
    pub upstream: UpstreamConfig,
    /// Embedding API settings.
    pub embedding: EmbeddingConfig,
    /// Meta-generation settings.
    pub meta: MetaConfig,
    /// Memory system tuning parameters.
    pub memory: MemoryConfig,
}

// ---------------------------------------------------------------------------
// Helpers for env-var parsing
// ---------------------------------------------------------------------------

/// Parse an env-var string into `u32`, updating the field on success.
/// Logs a warning on parse failure.
fn override_u32(field: &mut u32, name: &str, val: &str) {
    match val.parse::<u32>() {
        Ok(parsed) => *field = parsed,
        Err(e) => tracing::warn!("ignoring env var {name}: failed to parse {val:?} as u32: {e}"),
    }
}

/// Parse an env-var string into `f64`, updating the field on success.
/// Logs a warning on parse failure.
fn override_f64(field: &mut f64, name: &str, val: &str) {
    match val.parse::<f64>() {
        Ok(parsed) => *field = parsed,
        Err(e) => tracing::warn!("ignoring env var {name}: failed to parse {val:?} as f64: {e}"),
    }
}

/// Parse an env-var string into `bool`, updating the field on success.
/// Logs a warning on parse failure.
fn override_bool(field: &mut bool, name: &str, val: &str) {
    match val.parse::<bool>() {
        Ok(parsed) => *field = parsed,
        Err(e) => tracing::warn!("ignoring env var {name}: failed to parse {val:?} as bool: {e}"),
    }
}

// ---------------------------------------------------------------------------
// Environment variable overrides
// ---------------------------------------------------------------------------

/// Override config fields from `REVERIE_<SECTION>_<KEY>` environment variables.
///
/// For example, `REVERIE_UPSTREAM_CHAT_BASE_URL` overrides
/// `config.upstream.chat_base_url`.
fn apply_env_overrides(config: &mut Config) {
    // -- Server --
    if let Ok(val) = std::env::var("REVERIE_SERVER_LISTEN") {
        config.server.listen = val;
    }
    if let Ok(val) = std::env::var("REVERIE_SERVER_DATABASE_URL") {
        config.server.database_url = val;
    }

    // -- Upstream --
    if let Ok(val) = std::env::var("REVERIE_UPSTREAM_CHAT_BASE_URL") {
        config.upstream.chat_base_url = val;
    }
    if let Ok(val) = std::env::var("REVERIE_UPSTREAM_API_KEY") {
        config.upstream.api_key = SecretString::new(val);
    }

    // -- Embedding --
    if let Ok(val) = std::env::var("REVERIE_EMBEDDING_BASE_URL") {
        config.embedding.base_url = val;
    }
    if let Ok(val) = std::env::var("REVERIE_EMBEDDING_MODEL") {
        config.embedding.model = val;
    }
    if let Ok(val) = std::env::var("REVERIE_EMBEDDING_API_KEY") {
        config.embedding.api_key = SecretString::new(val);
    }

    // -- Meta --
    if let Ok(val) = std::env::var("REVERIE_META_MODEL") {
        config.meta.model = val;
    }
    if let Ok(val) = std::env::var("REVERIE_META_TEMPERATURE") {
        override_f64(&mut config.meta.temperature, "REVERIE_META_TEMPERATURE", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_META_MAX_TOKENS") {
        override_u32(&mut config.meta.max_tokens, "REVERIE_META_MAX_TOKENS", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_META_DISABLE_THINKING") {
        override_bool(&mut config.meta.disable_thinking, "REVERIE_META_DISABLE_THINKING", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_META_SYNTHESIS") {
        config.meta.synthesis = val;
    }

    // -- Memory --
    if let Ok(val) = std::env::var("REVERIE_MEMORY_TOP_K") {
        override_u32(&mut config.memory.top_k, "REVERIE_MEMORY_TOP_K", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_SIMILARITY_THRESHOLD") {
        override_f64(&mut config.memory.similarity_threshold, "REVERIE_MEMORY_SIMILARITY_THRESHOLD", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_MAINTENANCE_THRESHOLD") {
        override_u32(&mut config.memory.maintenance_threshold, "REVERIE_MEMORY_MAINTENANCE_THRESHOLD", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_INITIAL_IMPORTANCE") {
        override_f64(&mut config.memory.initial_importance, "REVERIE_MEMORY_INITIAL_IMPORTANCE", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_AMPLIFICATION") {
        override_f64(&mut config.memory.amplification, "REVERIE_MEMORY_AMPLIFICATION", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_DECAY_RATE") {
        override_f64(&mut config.memory.decay_rate, "REVERIE_MEMORY_DECAY_RATE", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_DECAY_AFTER_TURNS") {
        override_u32(&mut config.memory.decay_after_turns, "REVERIE_MEMORY_DECAY_AFTER_TURNS", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_DEGRADE_THRESHOLD") {
        override_f64(&mut config.memory.degrade_threshold, "REVERIE_MEMORY_DEGRADE_THRESHOLD", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_MIN_IMPORTANCE") {
        override_f64(&mut config.memory.min_importance, "REVERIE_MEMORY_MIN_IMPORTANCE", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_DELETE_GRACE_TURNS") {
        override_u32(&mut config.memory.delete_grace_turns, "REVERIE_MEMORY_DELETE_GRACE_TURNS", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_PROFILE_MAX_CHARS") {
        override_u32(&mut config.memory.profile_max_chars, "REVERIE_MEMORY_PROFILE_MAX_CHARS", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_DEGRADE_BATCH_LIMIT") {
        override_u32(&mut config.memory.degrade_batch_limit, "REVERIE_MEMORY_DEGRADE_BATCH_LIMIT", &val);
    }
    if let Ok(val) = std::env::var("REVERIE_MEMORY_MERGE_THRESHOLD") {
        override_f64(&mut config.memory.merge_threshold, "REVERIE_MEMORY_MERGE_THRESHOLD", &val);
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Load configuration from environment variables.
///
/// Reads `.env` file first (if present in the current directory), then
/// applies `REVERIE_<SECTION>_<KEY>` environment variable overrides.
/// Shell/container env vars take precedence over `.env` values.
pub fn load() -> Config {
    // Load .env file (silently ignore if missing).
    match dotenvy::dotenv() {
        Ok(path) => tracing::debug!("loaded .env from {}", path.display()),
        Err(dotenvy::Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!("failed to load .env: {e}"),
    }

    let mut config = Config::default();
    apply_env_overrides(&mut config);

    // Validate enum-like string fields.
    if !matches!(config.meta.synthesis.as_str(), "llm" | "template") {
        tracing::warn!(
            "meta.synthesis = {:?} is not recognized; expected \"llm\" or \"template\". \
             Falling back to \"llm\".",
            config.meta.synthesis
        );
        config.meta.synthesis = "llm".into();
    }

    config
}
