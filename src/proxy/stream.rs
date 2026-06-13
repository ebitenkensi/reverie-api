//! SSE stream relay — bridges a `reqwest` streaming response into an
//! `axum` response while optionally accumulating `delta.content` for
//! turn recording (§7.4).

use axum::body::Body;
use axum::http::{Response, StatusCode};
use bytes::Bytes;
use futures::channel::mpsc;
use futures::StreamExt;
use tokio::sync::oneshot;

/// Receiver for accumulated assistant content from an SSE stream.
///
/// `Some(content)` means the stream completed with `[DONE]`.
/// `None` means the stream was interrupted (client disconnect / error)
/// and partial content must be discarded (§7.4).
pub type AccumulatedRx = oneshot::Receiver<Option<String>>;

// ---------------------------------------------------------------------------
// Simple relay (no accumulation) — used by passthrough for non-chat SSE
// ---------------------------------------------------------------------------

/// Convert a `reqwest::Response` with `Content-Type: text/event-stream`
/// into a plain streaming `axum::Response` without accumulation.
pub fn into_response(upstream: reqwest::Response) -> Response<Body> {
    let status = upstream.status();
    let headers = upstream.headers().clone();
    let stream = upstream.bytes_stream();

    let mut builder = Response::builder().status(status);

    for (name, value) in headers.iter() {
        if !super::is_hop_by_hop(name) {
            builder = builder.header(name, value);
        }
    }

    match builder.body(Body::from_stream(stream)) {
        Ok(resp) => resp,
        Err(_) => {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
            resp
        }
    }
}

// ---------------------------------------------------------------------------
// Relay with accumulation — used by chat handler for turn recording
// ---------------------------------------------------------------------------

/// Convert a `reqwest::Response` with `Content-Type: text/event-stream`
/// into an `axum::Response` that streams bytes directly to the client,
/// **and** a receiver that yields the accumulated assistant content once
/// the stream completes.
///
/// If the client disconnects mid-stream, the receiver yields `None`
/// so partial content is discarded (§7.4).
pub fn into_response_with_accumulator(
    upstream: reqwest::Response,
) -> (Response<Body>, AccumulatedRx) {
    let status = upstream.status();
    let headers = upstream.headers().clone();

    let (accum_tx, accum_rx) = oneshot::channel();
    let (chunk_tx, chunk_rx) = mpsc::unbounded::<Result<Bytes, std::io::Error>>();

    tokio::spawn(relay_sse_task(upstream, chunk_tx, accum_tx));

    let body = Body::from_stream(chunk_rx);

    let mut builder = Response::builder().status(status);

    for (name, value) in headers.iter() {
        if !super::is_hop_by_hop(name) {
            builder = builder.header(name, value);
        }
    }

    let response = match builder.body(body) {
        Ok(resp) => resp,
        Err(_) => {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
            resp
        }
    };

    (response, accum_rx)
}

// ---------------------------------------------------------------------------
// SSE relay task
// ---------------------------------------------------------------------------

/// Background task that reads SSE chunks from upstream, forwards them
/// to the client, and accumulates `choices[0].delta.content` from
/// `data:` lines.
async fn relay_sse_task(
    upstream: reqwest::Response,
    chunk_tx: mpsc::UnboundedSender<Result<Bytes, std::io::Error>>,
    accum_tx: oneshot::Sender<Option<String>>,
) {
    let mut stream = std::pin::pin!(upstream.bytes_stream());
    let mut state = SseAccumulator::new();
    let mut result_sent = false;

    while let Some(chunk_result) = stream.next().await {
        match chunk_result {
            Ok(bytes) => {
                // Forward the raw chunk to the client.
                if chunk_tx.unbounded_send(Ok(bytes.clone())).is_err() {
                    // Client disconnected — discard partial content.
                    send_result(accum_tx, None, &mut result_sent);
                    return;
                }
                // Accumulate delta content from SSE lines.
                state.feed(&bytes);
            }
            Err(e) => {
                tracing::warn!("SSE upstream error: {e}");
                let _ = chunk_tx.unbounded_send(Err(std::io::Error::other(e)));
                send_result(accum_tx, None, &mut result_sent);
                return;
            }
        }
    }

    let result = if state.got_done {
        Some(state.result())
    } else {
        tracing::warn!("SSE stream ended without [DONE]");
        None
    };
    send_result(accum_tx, result, &mut result_sent);
}

/// Send the accumulated result through the oneshot channel.
fn send_result(
    tx: oneshot::Sender<Option<String>>,
    result: Option<String>,
    sent: &mut bool,
) {
    if !*sent {
        *sent = true;
        let _ = tx.send(result);
    }
}

// ---------------------------------------------------------------------------
// SSE line accumulator — handles partial UTF-8 across chunks
// ---------------------------------------------------------------------------

/// Accumulates `delta.content` / `delta.reasoning_content` from SSE
/// `data:` lines, correctly handling byte chunks that may split UTF-8
/// sequences or `data:` lines.
///
/// For reasoning models (e.g. Gemma) that stream text under
/// `reasoning_content` before any `content`, the accumulator keeps both
/// buffers separate and returns whichever is meaningful via [`result()`].
struct SseAccumulator {
    /// Reasoning content accumulated before any real `content` appeared.
    reasoning_buf: String,
    /// Real content accumulated from `delta.content`.
    content_buf: String,
    /// Byte buffer for lines that span multiple chunks.
    byte_buf: Vec<u8>,
    /// Whether `data: [DONE]` was received.
    got_done: bool,
}

impl SseAccumulator {
    fn new() -> Self {
        Self {
            reasoning_buf: String::new(),
            content_buf: String::new(),
            byte_buf: Vec::new(),
            got_done: false,
        }
    }

    /// Return the accumulated result: real content if any, otherwise
    /// reasoning content.
    fn result(&self) -> String {
        if self.content_buf.trim().is_empty() {
            self.reasoning_buf.clone()
        } else {
            self.content_buf.clone()
        }
    }

    /// Feed a raw byte chunk from the upstream. Bytes are accumulated
    /// in the byte buffer until complete lines (ending with `\n`) are
    /// available. This correctly handles multi-byte UTF-8 split across
    /// chunk boundaries.
    fn feed(&mut self, chunk: &[u8]) {
        self.byte_buf.extend_from_slice(chunk);

        while let Some(pos) = self.byte_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.byte_buf.drain(..=pos).collect();
            // Strip the trailing \n (always present via drain) and \r if present.
            let line_bytes = &line_bytes[..line_bytes.len() - 1];
            let line_bytes = if line_bytes.last() == Some(&b'\r') {
                &line_bytes[..line_bytes.len() - 1]
            } else {
                line_bytes
            };
            // Convert to String, replacing invalid sequences.
            let line = String::from_utf8_lossy(line_bytes);
            self.process_line(&line);
        }
    }

    /// Process a single complete SSE line.
    fn process_line(&mut self, line: &str) {
        if line == "data: [DONE]" {
            self.got_done = true;
        } else if let Some(data) = line.strip_prefix("data: ") {
            self.extract_delta(data);
        }
    }

    /// Parse a single `data: ...` line and extract `choices[0].delta.content`
    /// and `choices[0].delta.reasoning_content`.
    ///
    /// - Non-empty `content` is always accumulated and takes priority.
    /// - `reasoning_content` is only accumulated when no `content` has been
    ///   seen yet in this stream (i.e. `content_buf` is still empty).
    fn extract_delta(&mut self, data: &str) {
        let value: serde_json::Result<serde_json::Value> = serde_json::from_str(data);
        let Ok(value) = value else { return };

        let delta = value
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("delta"));

        let content = delta
            .and_then(|d| d.get("content"))
            .and_then(|v| v.as_str());

        let reasoning = delta
            .and_then(|d| d.get("reasoning_content"))
            .and_then(|v| v.as_str());

        // Always accumulate non-empty content.
        if let Some(text) = content && !text.is_empty() {
            self.content_buf.push_str(text);
        }

        // Only accumulate reasoning_content when no real content has appeared.
        if let Some(text) = reasoning && !text.is_empty() && self.content_buf.is_empty() {
            self.reasoning_buf.push_str(text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta_line(text: &str) -> String {
        format!(r#"data: {{"choices":[{{"delta":{{"content":"{text}"}}}}]}}"#)
    }

    fn reasoning_delta_line(text: &str) -> String {
        format!(r#"data: {{"choices":[{{"delta":{{"reasoning_content":"{text}"}}}}]}}"#)
    }

    #[test]
    fn test_accumulator_lf_terminated_done() {
        let mut acc = SseAccumulator::new();
        let stream = format!("{}\n\n{}\n\ndata: [DONE]\n\n", delta_line("こん"), delta_line("にちは"));
        acc.feed(stream.as_bytes());
        assert!(acc.got_done);
        assert_eq!(acc.result(), "こんにちは");
    }

    #[test]
    fn test_accumulator_crlf_terminated_done() {
        let mut acc = SseAccumulator::new();
        let stream = format!("{}\r\n\r\ndata: [DONE]\r\n\r\n", delta_line("hi"));
        acc.feed(stream.as_bytes());
        assert!(acc.got_done);
        assert_eq!(acc.result(), "hi");
    }

    #[test]
    fn test_accumulator_no_done() {
        let mut acc = SseAccumulator::new();
        acc.feed(format!("{}\n\n", delta_line("partial")).as_bytes());
        assert!(!acc.got_done);
        assert_eq!(acc.result(), "partial");
    }

    #[test]
    fn test_accumulator_utf8_split_across_chunks() {
        let mut acc = SseAccumulator::new();
        let stream = format!("{}\n\ndata: [DONE]\n\n", delta_line("猫"));
        let bytes = stream.as_bytes();
        // Split inside the multi-byte UTF-8 sequence of 猫.
        let mid = stream.find('猫').unwrap() + 1;
        acc.feed(&bytes[..mid]);
        acc.feed(&bytes[mid..]);
        assert!(acc.got_done);
        assert_eq!(acc.result(), "猫");
    }

    #[test]
    fn test_accumulator_reasoning_content_only() {
        let mut acc = SseAccumulator::new();
        // Stream with only reasoning_content deltas (no content).
        let stream = format!(
            "{}\n\n{}\n\ndata: [DONE]\n\n",
            reasoning_delta_line("思考中"),
            reasoning_delta_line("完了"),
        );
        acc.feed(stream.as_bytes());
        assert!(acc.got_done);
        assert_eq!(acc.result(), "思考中完了");
    }

    #[test]
    fn test_accumulator_content_preferred_over_reasoning() {
        let mut acc = SseAccumulator::new();
        // reasoning_content deltas first, then content deltas.
        // Once content appears, reasoning_content is discarded.
        let stream = format!(
            "{}\n\n{}\n\n{}\n\ndata: [DONE]\n\n",
            reasoning_delta_line("思考"),
            delta_line("回答"),
            delta_line("追加"),
        );
        acc.feed(stream.as_bytes());
        assert!(acc.got_done);
        // result() should return content_buf only (reasoning discarded).
        assert_eq!(acc.result(), "回答追加");
    }

    #[test]
    fn test_accumulator_mixed_reasoning_then_content() {
        let mut acc = SseAccumulator::new();
        // Some reasoning, then content starts — reasoning should be replaced.
        let stream = format!(
            "{}\n\n{}\n\n{}\n\n{}\n\ndata: [DONE]\n\n",
            reasoning_delta_line("step1"),
            reasoning_delta_line("step2"),
            delta_line("final"),
            delta_line(" answer"),
        );
        acc.feed(stream.as_bytes());
        assert!(acc.got_done);
        assert_eq!(acc.result(), "final answer");
    }

    #[test]
    fn test_accumulator_empty_content_with_reasoning() {
        let mut acc = SseAccumulator::new();
        // content="" and reasoning_content has text — reasoning is kept.
        let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning_content\":\"reasoned\"}}]}\n\ndata: [DONE]\n\n";
        acc.feed(stream.as_bytes());
        assert!(acc.got_done);
        assert_eq!(acc.result(), "reasoned");
    }
}