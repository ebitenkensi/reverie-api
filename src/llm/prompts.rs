//! Prompt constants and builders for meta-generation.

/// System prompt for meta-generation (§7.3).
pub const META_SYSTEM_PROMPT: &str = "あなたは会話アシスタントの記憶担当である。以下の人物像と関連記憶をもとに、アシスタントが応答時に踏まえるべき背景情報を簡潔な指示文として出力せよ。指示文のみを出力し、前置きや説明を含めないこと。";

/// Build the user prompt for meta-generation (§7.3).
///
/// Takes: profile body (may be empty), memory summaries (sorted by similarity desc), user input.
pub fn build_meta_user_prompt(
    profile: Option<&str>,
    memory_summaries: &[String],
    user_input: &str,
) -> String {
    let profile_text = profile.unwrap_or("（人物像はまだありません）");

    let memories_text = memory_summaries
        .iter()
        .map(|s| format!("- {s}"))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "## 人物像\n{profile_text}\n\n## 関連記憶\n{memories_text}\n\n## 当ターン入力\n{user_input}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_meta_user_prompt_with_profile() {
        let profile = Some("user likes cats");
        let memories = vec!["cat memory".to_string(), "dog memory".to_string()];
        let user_input = "hello";
        let prompt = build_meta_user_prompt(profile, &memories, user_input);
        assert!(prompt.contains("## 人物像"));
        assert!(prompt.contains("user likes cats"));
        assert!(prompt.contains("## 関連記憶"));
        assert!(prompt.contains("- cat memory"));
        assert!(prompt.contains("- dog memory"));
        assert!(prompt.contains("## 当ターン入力"));
        assert!(prompt.contains("hello"));
    }

    #[test]
    fn test_build_meta_user_prompt_without_profile() {
        let memories = vec!["memory1".to_string()];
        let prompt = build_meta_user_prompt(None, &memories, "hi");
        assert!(prompt.contains("（人物像はまだありません）"));
        assert!(prompt.contains("- memory1"));
    }

    #[test]
    fn test_build_meta_user_prompt_empty_memories() {
        let prompt = build_meta_user_prompt(Some("profile"), &[], "hi");
        assert!(prompt.contains("## 関連記憶\n\n\n## 当ターン入力"));
    }
}
