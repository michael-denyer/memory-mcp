"""Secret redaction utilities."""

from __future__ import annotations

import re

# Token shapes shared by detection and redaction. The left boundary keeps out slugs such as
# "task-proj-..." and "highs_and_lows_...".
_OPENAI_SCOPED_KEY = r"(?<![A-Za-z0-9])sk-(?:proj|svcacct|service|admin)-[A-Za-z0-9_-]{20,}"
# User, installation and refresh tokens. An installation token can be a JWT, which has dots.
_GITHUB_APP_TOKEN = r"(?<![A-Za-z0-9])gh[usr]_[A-Za-z0-9._-]{35,}[A-Za-z0-9_-]"

_LABEL = r"(?i:password|passwd|secret|token|api[_-]?key|auth[_-]?token|private[_-]?key)"
_SEPARATOR = r"['\"]?\s*[:=]"  # JSON and dict literals quote the label

# Patterns that indicate potentially sensitive content - never auto-approve
SENSITIVE_PATTERNS = (
    # Credential keywords
    _LABEL + _SEPARATOR,
    r"encryption[_-]?key" + _SEPARATOR,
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
    _OPENAI_SCOPED_KEY,
    r"github_pat_[A-Za-z0-9_]{20,}",  # GitHub fine-grained PAT
    r"gh[po]_[A-Za-z0-9]{36,}",  # GitHub classic PAT and OAuth token
    _GITHUB_APP_TOKEN,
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


_PLAIN = r"[A-Za-z0-9_\-./+]"
_QUOTE = r"['\"`]"

# Closing punctuation belongs to a bare value unless the value ends there or another key follows,
# as in "password=...&user=bob". A bare value also stops at the next label.
_CLOSER = r"[,;&)\]}'\"`]"
_BARE_CHAR = (
    rf"(?:(?!{_CLOSER}|{_LABEL}{_SEPARATOR}\s)\S"
    rf"|{_CLOSER}(?!{_CLOSER}{{0,8}}(?:\s|\Z|[\w-]{{1,40}}{_SEPARATOR})))"
)
_BRACKETED = r"\([^\s()]*\)|\[[^\s\[\]]*\]"
_CODE_SUFFIX = r"\(\)|[(\[]['\"][^'\"\s]*['\"][)\],]"  # get_token() or os.environ["TOKEN"]

_VALUE_END = rf"(?:{_CLOSER}|\s|\Z)"
_NOT_SECRET = (
    r"=|~/|[A-Za-z][A-Za-z0-9+.\-]*://"  # comparison, home path, URL
    # Already redacted here, by a provider pattern, or as the password in "://user:password@host"
    rf"|\[REDACTED\]|\[[A-Z_]+_REDACTED\](?:{_VALUE_END}|@)"
    r"|(?::?//)?[^:\s'\"]{0,64}:\[REDACTED\]@"
    r"|\$\([\w./\-]+\s"  # $(command with arguments)
    # $NAME, ${NAME}, $(command), %(name)s and {name!r}
    r"|(?:\$(?:[A-Z0-9_]+|[a-z_]+)|[$%][({]+[\w.:\-]+[)}]+s?|\{+[\w.]+![rsa]\}+)"
    rf"{_VALUE_END}"
)


def _secret_start(char: str) -> str:
    """Build a lookahead for a value that reads as a secret.

    That is eight plain characters, or eight of any kind with a password symbol or a digit among
    them. Each search repeats ``char``, which cannot leave the value, so nothing in a neighbouring
    field affects the result. The bound keeps a long line of labels linear.
    """
    # f(user1), tuple[int32, ...], (RFC-7519) or <token-1>
    bracketed_term = rf"[\w.]*[(\[{{<]{char}{{0,64}}[)\]}}>,]{_VALUE_END}"
    return (
        rf"(?={_PLAIN}{{8}}|(?!{_NOT_SECRET})(?={char}{{8}})"
        rf"(?:{char}{{0,64}}?[!@#$%^~]|(?!{bracketed_term}){char}{{0,64}}?[0-9]))"
    )


def _quoted_rest(group: int) -> str:
    """Match up to the closing quote that pairs with the opening quote in ``group``."""
    return rf"(?:\\.|(?!\{group})[^\\\r\n])*\{group}"


# Groups in _LABELLED_SECRET: 1 is the label, 2 a quote that closes, 3 a quote that never closes.
_QUOTED_CHAR = r"(?:(?!\2)\S)"
_QUOTED_VALUE = rf"({_QUOTE}){_secret_start(_QUOTED_CHAR)}{_quoted_rest(2)}"
_BARE_VALUE = (
    rf"(?:({_QUOTE})(?!{_quoted_rest(3)}))?(?!{_QUOTE}){_secret_start(_BARE_CHAR)}"
    rf"(?:{_PLAIN}{{8,}}(?={_CODE_SUFFIX})|(?:{_BRACKETED}|{_BARE_CHAR})+)"
)
_LABELLED_SECRET = rf"({_LABEL}{_SEPARATOR}\s*)(?:{_QUOTED_VALUE}|{_BARE_VALUE})"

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
        (_OPENAI_SCOPED_KEY, re.IGNORECASE, "[OPENAI_KEY_REDACTED]"),
        (r"sk-[A-Za-z0-9]{48,}", re.IGNORECASE, "[OPENAI_KEY_REDACTED]"),
        (r"github_pat_[A-Za-z0-9_]{20,}", re.IGNORECASE, "[GITHUB_PAT_REDACTED]"),
        (r"ghp_[A-Za-z0-9]{36,}", re.IGNORECASE, "[GITHUB_PAT_REDACTED]"),
        (r"gho_[A-Za-z0-9]{36,}", re.IGNORECASE, "[GITHUB_OAUTH_REDACTED]"),
        (_GITHUB_APP_TOKEN, re.IGNORECASE, "[GITHUB_APP_TOKEN_REDACTED]"),
        (r"\bxox[baprs]-[A-Za-z0-9-]{10,}", 0, "[SLACK_TOKEN_REDACTED]"),
        (r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])", 0, "[GCP_API_KEY_REDACTED]"),
        (r"AKIA[0-9A-Z]{16}", re.IGNORECASE, "[AWS_KEY_REDACTED]"),
        # A plain URL password goes first, so "x-access-token:...@github.com" keeps its host. The
        # character sets are narrow so that a match cannot run into another field.
        (
            r"(://[\w.%+\-]+:)[\w.~%+\-]+(?=@[\w.\-]+(?:[:/?#\s'\"`)\],]|\Z))",
            0,
            r"\1[REDACTED]",
        ),
        # Key-value pairs with secrets (captures the key, redacts value)
        (_LABELLED_SECRET, 0, r"\1[REDACTED]"),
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
