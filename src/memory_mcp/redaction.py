"""Secret redaction utilities."""

from __future__ import annotations

import re

# Patterns that indicate potentially sensitive content - never auto-approve
SENSITIVE_PATTERNS = (
    # Credential keywords
    r"password\s*[:=]",
    r"passwd\s*[:=]",
    r"secret\s*[:=]",
    r"token\s*[:=]",
    r"api[_-]?key\s*[:=]",
    r"auth[_-]?token\s*[:=]",
    r"private[_-]?key\s*[:=]",
    r"encryption[_-]?key\s*[:=]",
    # Connection strings with credentials
    r"://\w+:\w+@",  # user:pass@host in URLs
    r"mongodb\+srv://.*:.*@",
    r"postgres://.*:.*@",
    r"mysql://.*:.*@",
    # AWS/cloud credentials
    r"AKIA[0-9A-Z]{16}",  # AWS access key
    r"aws_secret",
    r"gcp_key",
    r"azure_key",
    r"AIza[0-9A-Za-z_-]{35}",  # GCP API key
    # Provider tokens & private keys
    r"sk-ant-[A-Za-z0-9_-]{20,}",  # Anthropic API key
    r"github_pat_[A-Za-z0-9_]{20,}",  # GitHub fine-grained PAT
    r"xox[baprs]-[A-Za-z0-9-]{10,}",  # Slack token
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",  # PEM / PGP private key
    # Bearer tokens
    r"bearer\s+[a-zA-Z0-9\-_\.]+",
    # Base64-encoded secrets (long random strings)
    r"[a-zA-Z0-9+/]{40,}={0,2}",  # Likely base64 encoded secret
)

# Compile for efficiency
_SENSITIVE_REGEX = re.compile("|".join(SENSITIVE_PATTERNS), re.IGNORECASE)


def may_contain_secrets(text: str) -> bool:
    """Check if text may contain sensitive information.

    Used to prevent auto-approval of patterns that might contain secrets.
    """
    return bool(_SENSITIVE_REGEX.search(text))


# Redaction patterns: (compiled_regex, replacement)
# Compiled at import time so concurrent writers share an immutable tuple.
_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, flags), replacement)
    for pattern, flags, replacement in (
        # PEM / OpenSSH / PGP private key blocks (full block first, then unterminated header)
        (
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
            r"[\s\S]*?"
            r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
            re.IGNORECASE,
            "[PRIVATE_KEY_REDACTED]",
        ),
        (
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----(?:[ \t]*(?=\r?\n))?"
            r"(?:\r?\n[ \t]*[A-Za-z][A-Za-z0-9-]*:[^\r\n]*)*"
            r"(?:(?:\r?\n[ \t]*)+(?=\r?\n[ \t]*(?:[A-Za-z0-9+/=]{16,}|"
            r"(?=[A-Za-z0-9+/=]*[0-9+/=])[A-Za-z0-9+/=]{6,})[ \t]*(?:\r?\n|$)))?"
            r"(?:\r?\n[ \t]*[A-Za-z0-9+/=]{2,}[ \t]*(?=\r?\n|$))*",
            re.IGNORECASE,
            "[PRIVATE_KEY_REDACTED]",
        ),
        # API keys and tokens with specific formats
        (r"sk-ant-[A-Za-z0-9_-]{20,}", re.IGNORECASE, "[ANTHROPIC_KEY_REDACTED]"),
        (r"sk-[A-Za-z0-9]{48,}", re.IGNORECASE, "[OPENAI_KEY_REDACTED]"),
        (r"github_pat_[A-Za-z0-9_]{20,}", re.IGNORECASE, "[GITHUB_PAT_REDACTED]"),
        (r"ghp_[A-Za-z0-9]{36,}", re.IGNORECASE, "[GITHUB_PAT_REDACTED]"),
        (r"gho_[A-Za-z0-9]{36,}", re.IGNORECASE, "[GITHUB_OAUTH_REDACTED]"),
        (r"\bxox[baprs]-[A-Za-z0-9-]{10,}", 0, "[SLACK_TOKEN_REDACTED]"),
        (r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])", 0, "[GCP_API_KEY_REDACTED]"),
        (r"AKIA[0-9A-Z]{16}", re.IGNORECASE, "[AWS_KEY_REDACTED]"),
        # Key-value pairs with secrets (captures the key, redacts value)
        (
            r"((?:password|passwd|secret|token|api[_-]?key|auth[_-]?token|private[_-]?key)"
            r"\s*[:=]\s*)['\"]?[A-Za-z0-9_\-./+]{8,}['\"]?",
            re.IGNORECASE,
            r"\1[REDACTED]",
        ),
        # Connection strings with credentials (authority segment only: no spaces or slashes)
        (r"(://[^:/\s]+:)[^@\s/]+(@)", re.IGNORECASE, r"\1[REDACTED]\2"),
        # Bearer tokens
        (r"(bearer\s+)[A-Za-z0-9\-_.]{20,}", re.IGNORECASE, r"\1[REDACTED]"),
    )
)


def redact_secrets(text: str) -> str:
    """Redact detected secrets from text before storage.

    Replaces detected secrets with [REDACTED] or specific redaction markers.
    This should be called BEFORE storing content to prevent secret persistence.

    Args:
        text: Content that may contain secrets

    Returns:
        Text with secrets redacted
    """
    result = text
    for pattern, replacement in _REDACTION_PATTERNS:
        result = pattern.sub(replacement, result)
    return result
