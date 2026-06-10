//! Pure function for injecting a system prompt into a message array.
//!
//! See FR-3 in REQUIREMENTS.md for the full specification.

/// Inject `prompt` into the message list as a system message.
///
/// * **FR-3.2** — If a `role: "system"` message with **string** `content`
///   exists, append `"\n\n"` + prompt to its content string.
/// * **FR-3.3** — If no system message exists, prepend a new system message.
/// * **FR-3.4** — If a system message exists but `content` is NOT a string,
///   treat it as if no system message exists (FR-3.3 applies).
#[must_use]
pub fn inject(messages: Vec<serde_json::Value>, prompt: &str) -> Vec<serde_json::Value> {
    let mut result = messages;
    let mut system_updated = false;

    for msg in result.iter_mut() {
        // Only consider messages with role == "system".
        if msg.get("role").and_then(|r| r.as_str()) != Some("system") {
            continue;
        }

        match msg.get("content") {
            // FR-3.2: system message with string content → append.
            Some(content) if content.is_string() => {
                let existing = content.as_str().unwrap_or("");
                let new_content = format!("{existing}\n\n{prompt}");
                msg["content"] = serde_json::Value::String(new_content);
                system_updated = true;
                break;
            }
            // FR-3.4: system message has non-string content → ignore this
            // message and continue scanning (may be multiple system msgs).
            _ => continue,
        }
    }

    // FR-3.3 / FR-3.4 fallback: no suitable system message found → prepend.
    if !system_updated {
        let system_msg = serde_json::json!({
            "role": "system",
            "content": prompt,
        });
        result.insert(0, system_msg);
    }

    result
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// FR-3.2: system message with string content gets prompt appended.
    #[test]
    fn test_inject_appends_to_existing_system() {
        let messages = vec![
            json!({"role": "system", "content": "You are helpful"}),
            json!({"role": "user", "content": "Hello"}),
        ];
        let prompt = "Be concise and accurate.";
        let result = inject(messages, prompt);

        assert_eq!(result.len(), 2);
        assert_eq!(
            result[0]["content"],
            "You are helpful\n\nBe concise and accurate."
        );
        assert_eq!(result[1]["role"], "user");
    }

    /// FR-3.3: no system message → new one is prepended.
    #[test]
    fn test_inject_prepends_when_no_system() {
        let messages = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "Hello!"}),
        ];
        let prompt = "You are a helpful assistant.";
        let result = inject(messages, prompt);

        assert_eq!(result.len(), 3);
        assert_eq!(result[0]["role"], "system");
        assert_eq!(result[0]["content"], "You are a helpful assistant.");
        assert_eq!(result[1]["role"], "user");
    }

    /// FR-3.4: system message with non-string content (multimodal array)
    /// is treated as if no system message exists.
    #[test]
    fn test_inject_prepends_when_system_content_non_string() {
        let messages = vec![
            json!({"role": "system", "content": [
                {"type": "text", "text": "You are a vision model."}
            ]}),
            json!({"role": "user", "content": "What do you see?"}),
        ];
        let prompt = "Describe images in detail.";
        let result = inject(messages, prompt);

        // A new system message should be prepended; original stays.
        assert_eq!(result.len(), 3);
        assert_eq!(result[0]["role"], "system");
        assert_eq!(result[0]["content"], "Describe images in detail.");
        assert_eq!(result[1]["role"], "system");
        assert!(result[1]["content"].is_array());
    }
}
