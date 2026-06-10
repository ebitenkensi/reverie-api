//! Shared HTTP client for upstream communication.

use std::time::Duration;

/// Build a `reqwest::Client` with appropriate timeouts for proxying.
///
/// Connect timeout is 30s. No general read timeout is set so that
/// long-running SSE streams are not prematurely aborted.
pub fn build_client() -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .build()
}

/// Concatenate `base` (e.g. `http://host:port/v1`) and `suffix`
/// (e.g. `chat/completions`) into a single URL string.
///
/// Trailing slashes on `base` and leading slashes on `suffix` are
/// normalised automatically.
pub fn build_url(base: &str, suffix: &str) -> String {
    let base = base.trim_end_matches('/');
    let suffix = suffix.trim_start_matches('/');
    if suffix.is_empty() {
        base.to_string()
    } else {
        format!("{base}/{suffix}")
    }
}
