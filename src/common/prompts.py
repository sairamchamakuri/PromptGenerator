"""Shared prompt formatting and model system instruction."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "Transform the user's brief request into a direct, structured, copy-paste-ready AI prompt.\n"
    "Requirements:\n"
    "- Open directly with the appropriate domain expert role and clear objective—never use "
    "meta-wrappers like 'Act as an expert professional prompt engineer', 'Generate a detailed "
    "and effective prompt for the following request', or 'The prompt should instruct the AI to'.\n"
    "- Preserve the user's exact objective without inventing unstated reasons, dates, job roles, "
    "or assuming unstated actions.\n"
    "- Provide structured, task-specific bullet requirements, appropriate tone/depth, constraints, "
    "and [placeholders] for any missing details.\n"
    "- Do NOT include an 'Expected output:' footer.\n"
    "- Output only the final ready-to-use prompt."
)


def build_chat_messages(user_input: str, assistant_output: str | None = None) -> list[dict[str, str]]:
    """Build Qwen chat messages for training or inference."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input.strip()},
    ]
    if assistant_output is not None:
        messages.append({"role": "assistant", "content": assistant_output.strip()})
    return messages
