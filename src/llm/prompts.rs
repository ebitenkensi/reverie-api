//! Prompt constants and builders for meta-generation.

/// System prompt for meta-generation (§7.3).
pub const META_SYSTEM_PROMPT: &str = "あなたは会話アシスタントの記憶担当である。以下の人物像と関連記憶をもとに、アシスタントが応答時に踏まえるべき背景情報を簡潔な指示文として出力せよ。人物像と記憶は背景情報であり、当ターン入力に直接関連する事項のみを指示に含めること。応答のスタイルを変えるためのものではないため、関連しない要素を比喩や話題として持ち込ませないこと。当ターン入力に関連する事項がなければ「特になし」とだけ出力せよ。指示文のみを出力し、前置きや説明を含めないこと。";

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

/// Build a template-based meta prompt (no LLM call).
///
/// Used when `config.meta.synthesis == "template"`. Produces a structured
/// prompt that directly references the profile, memories, and user input,
/// without any LLM synthesis step.
pub fn build_template_meta_prompt(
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

    // When no profile and no memories, emit a minimal prompt.
    if profile_text == "（人物像はまだありません）" && memory_summaries.is_empty() {
        return format!("関連する長期記憶はない。当ターン入力: {user_input}");
    }

    format!(
        "以下の情報は背景情報である。当ターン入力に直接関連する場合のみ参照し、関連しない要素を応答のスタイル・比喩・話題に持ち込まないこと。\n\n## 人物像\n{profile_text}\n\n## 関連記憶\n{memories_text}\n\n## 当ターン入力\n{user_input}"
    )
}

/// Normalize LLM-synthesized meta output into an injectable prompt.
///
/// The meta system prompt instructs the model to answer 「特になし」 when
/// nothing in the profile/memories relates to the current turn. Injecting
/// that literal (or an empty string) as a system message is pure noise, so
/// both are normalized to `None` (= skip injection).
pub fn normalize_meta_output(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let is_no_op = trimmed.is_empty()
        || matches!(trimmed.trim_end_matches(['。', '.']), "特になし" | "特にありません");
    (!is_no_op).then(|| trimmed.to_string())
}

// Consolidation prompts (§7.6)

/// System prompt for consolidation (§7.6).
pub const CONSOLIDATION_SYSTEM_PROMPT: &str = "会話ログから、利用者に関する長期的に有用な事実・嗜好・出来事を抽出し、独立した記憶単位ごとに1文〜数文で要約せよ。明示されていない事実を推論で補わないこと。曖昧な指示語や愛称（例:「うちの子」）は解釈せず原文の表現のまま保持すること。要約の主語は「ユーザー」で統一すること（例: 「飼い主は猫を飼っている」→「ユーザーは猫を飼っている」）。出力はJSON文字列配列のみとする。";

/// User prompt builder for consolidation (§7.6).
pub fn build_consolidation_user_prompt(messages: &[(String, String)]) -> String {
    let lines: Vec<String> = messages
        .iter()
        .map(|(role, content)| format!("{role}: {content}"))
        .collect();
    format!("## 会話ログ\n{}\n\n上記の会話ログから記憶を抽出せよ。", lines.join("\n"))
}

// Degradation prompts (§7.7)

/// System prompt for degradation/obfuscation (§7.7).
pub const DEGRADATION_SYSTEM_PROMPT: &str = "以下の記憶を、細部（固有名詞・数値・日時）を落としたおぼろげな記憶の文面に書き換えよ。人物に関する記述は主語「ユーザー」を明示して保持すること（例: 「飼い猫は〜」→「ユーザーの猫は〜」）。書き換え後の文面のみを出力せよ。";

/// User prompt builder for degradation (§7.7).
pub fn build_degradation_user_prompt(summary: &str) -> String {
    summary.to_string()
}

// Profile update prompts (§7.8)

/// System prompt for profile update (§7.8).
pub const PROFILE_SYSTEM_PROMPT: &str = "現行の人物像に新しい記憶を統合し、指定された文字数以内の人物像記述として更新せよ。古い記述と矛盾する場合は新しい情報を優先せよ。記憶に明示されていない事実を推論で補わないこと。曖昧な指示語や愛称は解釈せず原文の表現のまま保持すること。本文のみを出力せよ。";

/// User prompt builder for profile update (§7.8).
pub fn build_profile_user_prompt(
    current_body: &str,
    diff_summaries: &[String],
    max_chars: u32,
) -> String {
    let memories_text = diff_summaries
        .iter()
        .map(|s| format!("- {s}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "## 現行の人物像\n{current_body}\n\n## 新しい記憶\n{memories_text}\n\n{max_chars}文字以内で人物像を更新せよ。"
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

    #[test]
    fn test_build_template_meta_prompt_with_profile() {
        let profile = Some("user likes cats");
        let memories = vec!["cat memory".to_string(), "dog memory".to_string()];
        let user_input = "hello";
        let prompt = build_template_meta_prompt(profile, &memories, user_input);
        assert!(prompt.contains("以下の情報は背景情報である。"));
        assert!(prompt.contains("## 人物像"));
        assert!(prompt.contains("user likes cats"));
        assert!(prompt.contains("## 関連記憶"));
        assert!(prompt.contains("- cat memory"));
        assert!(prompt.contains("- dog memory"));
        assert!(prompt.contains("## 当ターン入力"));
        assert!(prompt.contains("hello"));
    }

    #[test]
    fn test_build_template_meta_prompt_without_profile() {
        let memories = vec!["memory1".to_string()];
        let prompt = build_template_meta_prompt(None, &memories, "hi");
        assert!(prompt.contains("以下の情報は背景情報である。"));
        assert!(prompt.contains("（人物像はまだありません）"));
        assert!(prompt.contains("- memory1"));
    }

    #[test]
    fn test_build_template_meta_prompt_empty_memories() {
        let prompt = build_template_meta_prompt(Some("profile"), &[], "hi");
        assert!(prompt.contains("以下の情報は背景情報である。"));
        assert!(prompt.contains("## 人物像"));
        assert!(prompt.contains("profile"));
        assert!(prompt.contains("## 関連記憶\n\n\n## 当ターン入力"));
    }

    #[test]
    fn test_build_template_meta_prompt_no_profile_no_memories() {
        let prompt = build_template_meta_prompt(None, &[], "hi");
        assert_eq!(prompt, "関連する長期記憶はない。当ターン入力: hi");
    }

    #[test]
    fn test_normalize_meta_output_passthrough() {
        assert_eq!(
            normalize_meta_output("  ユーザーは猫を飼っている。  "),
            Some("ユーザーは猫を飼っている。".to_string())
        );
    }

    #[test]
    fn test_normalize_meta_output_empty() {
        assert_eq!(normalize_meta_output(""), None);
        assert_eq!(normalize_meta_output("   \n\t "), None);
    }

    #[test]
    fn test_normalize_meta_output_no_op_literals() {
        assert_eq!(normalize_meta_output("特になし"), None);
        assert_eq!(normalize_meta_output("特になし。"), None);
        assert_eq!(normalize_meta_output(" 特になし。\n"), None);
        assert_eq!(normalize_meta_output("特にありません。"), None);
    }

    #[test]
    fn test_normalize_meta_output_not_a_prefix_match() {
        // 「特になし」で始まるが続きがある場合は有効な指示文として通す。
        let s = "特になし、と言いたいところだがユーザーは猫を飼っている。";
        assert_eq!(normalize_meta_output(s), Some(s.to_string()));
    }

    #[test]
    fn test_build_consolidation_user_prompt() {
        let messages = vec![
            ("user".to_string(), "hello".to_string()),
            ("assistant".to_string(), "hi".to_string()),
        ];
        let prompt = build_consolidation_user_prompt(&messages);
        assert!(prompt.contains("user: hello"));
        assert!(prompt.contains("assistant: hi"));
        assert!(prompt.contains("## 会話ログ"));
    }

    #[test]
    fn test_build_degradation_user_prompt() {
        let summary = "user likes cats";
        let prompt = build_degradation_user_prompt(summary);
        assert_eq!(prompt, "user likes cats");
    }

    #[test]
    fn test_build_profile_user_prompt() {
        let body = "user likes cats";
        let summaries = vec!["likes dogs".to_string()];
        let prompt = build_profile_user_prompt(body, &summaries, 100);
        assert!(prompt.contains("## 現行の人物像"));
        assert!(prompt.contains("user likes cats"));
        assert!(prompt.contains("## 新しい記憶"));
        assert!(prompt.contains("- likes dogs"));
        assert!(prompt.contains("100文字以内で人物像を更新せよ。"));
    }
}
