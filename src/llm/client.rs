//! OpenAI-compatible client for embedding and meta-generation.

use crate::config::SecretString;
use crate::error::AppError;
use serde_json::Value;

/// Generate an embedding vector for the given text.
///
/// Calls POST `{base_url}/embeddings` with the given model.
/// Decodes the response's `data[0].embedding` as `Vec<f32>`.
/// On any failure, returns `AppError::Embedding` with a descriptive message.
pub async fn generate_embedding(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    api_key: &SecretString,
    text: &str,
) -> Result<Vec<f32>, AppError> {
    let url = crate::upstream::build_url(base_url, "embeddings");

    let mut req = client.post(&url);

    if !api_key.is_empty() {
        let auth = format!("Bearer {}", api_key.as_str());
        req = req.header("Authorization", auth);
    }

    let body = serde_json::json!({
        "model": model,
        "input": text,
    });

    let response = req
        .json(&body)
        .send()
        .await
        .map_err(|e| AppError::Embedding(format!("request failed: {e}")))?;

    let status = response.status();
    if !status.is_success() {
        let text = response
            .text()
            .await
            .unwrap_or_else(|_| String::new());
        return Err(AppError::Embedding(format!(
            "upstream returned {status}: {text}"
        )));
    }

    let json: Value = response
        .json()
        .await
        .map_err(|e| AppError::Embedding(format!("failed to parse response: {e}")))?;

    let embedding = json
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|arr| arr.first())
        .and_then(|item| item.get("embedding"))
        .and_then(|e| e.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_f64().map(|f| f as f32))
                .collect::<Vec<f32>>()
        });

    embedding.ok_or_else(|| AppError::Embedding("response missing embedding field".into()))
}

/// Generate a meta prompt (dynamic system prompt) via a non-streaming chat completion.
///
/// Calls POST `{base_url}/chat/completions` with `stream: false`.
/// Returns the assistant's content string.
/// On any failure, returns `AppError::MetaGeneration` with a descriptive message.
#[allow(clippy::too_many_arguments)]
pub async fn generate_meta(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    temperature: f64,
    max_tokens: u32,
    api_key: &SecretString,
    disable_thinking: bool,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, AppError> {
    let url = crate::upstream::build_url(base_url, "chat/completions");

    let mut req = client.post(&url);

    if !api_key.is_empty() {
        let auth = format!("Bearer {}", api_key.as_str());
        req = req.header("Authorization", auth);
    }

    let mut body = serde_json::json!({
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": false,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    });

    // Suppress reasoning-model thinking output on internal calls when enabled.
    // Non-standard llama.cpp extension; only sent when explicitly opted in.
    if disable_thinking {
        body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": false});
    }

    let response = req
        .json(&body)
        .send()
        .await
        .map_err(|e| AppError::MetaGeneration(format!("request failed: {e}")))?;

    let status = response.status();
    if !status.is_success() {
        let text = response
            .text()
            .await
            .unwrap_or_else(|_| String::new());
        return Err(AppError::MetaGeneration(format!(
            "upstream returned {status}: {text}"
        )));
    }

    let json: Value = response
        .json()
        .await
        .map_err(|e| AppError::MetaGeneration(format!("failed to parse response: {e}")))?;

    let content = json
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    content.ok_or_else(|| AppError::MetaGeneration("response missing content field".into()))
}

/// Encode a `Vec<f32>` as little-endian f32 bytes (for storing in DB BLOB).
#[allow(dead_code)]
pub fn encode_embedding(vec: &[f32]) -> Vec<u8> {
    vec.iter()
        .flat_map(|f| f.to_le_bytes())
        .collect()
}

/// Decode little-endian f32 bytes into `Vec<f32>` (for reading from DB BLOB).
pub fn decode_embedding(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4)
        .map(|chunk| {
            let bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
            f32::from_le_bytes(bytes)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_decode_roundtrip() {
        let original = vec![1.0f32, 2.0, -3.5, 0.0, 1e-6];
        let encoded = encode_embedding(&original);
        assert_eq!(encoded.len(), original.len() * 4);
        let decoded = decode_embedding(&encoded);
        assert_eq!(original, decoded);
    }

    #[test]
    fn test_decode_empty() {
        let decoded = decode_embedding(&[]);
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_decode_ignores_trailing_bytes() {
        // 9 bytes = 2 full f32s + 1 trailing byte.
        let mut blob = encode_embedding(&[1.0f32, 2.0f32]);
        blob.push(0u8);
        let decoded = decode_embedding(&blob);
        assert_eq!(decoded, vec![1.0f32, 2.0f32]);
    }
}
