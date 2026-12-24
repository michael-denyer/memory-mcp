"""Secret redaction utilities."""

from __future__ import annotations

import re

# Token shapes shared by detection and redaction. A slug such as "task-proj-..." is kept out by the
# left boundary, which allows for "\n", "%3D" or a terminal colour code just before a real key, and
# one such as "sk-admin-..." by the need for a capital or a digit.
_OPENAI_SCOPED_KEY = (
    r"(?-i:(?:(?<![A-Za-z0-9])|(?<=\\[nrt])|(?<=%[0-9A-Fa-f]{2})|(?<=[\[0-9]m))"
    r"sk-(?:proj|svcacct|service|admin)-(?=[a-z_-]{0,64}[A-Z0-9])[A-Za-z0-9_-]{20,})"
)
# User, installation and refresh tokens. The longer form is an app ID and a JWT.
_GITHUB_APP_TOKEN = (
    r"gh[usr]_(?:[A-Za-z0-9]{36,}|[A-Za-z0-9]+_eyJ[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){0,2})"
)

_LABEL = r"(?i:password|passwd|secret|token|api[_-]?key|auth[_-]?token|private[_-]?key)"
# Markdown puts bold, italics or backticks around a label. They close before or after the colon.
_MARKUP = r"[*_`]{1,4}"
_COLON = rf":(?!=)(?:{_MARKUP}(?=\s))?"
# JSON and dict literals quote the label, and JSON inside a string escapes that quote. Go assigns
# with ":=", and Ruby and PHP write a pair with "=>".
_SEPARATOR = rf"(?:\\?['\"]|{_MARKUP})?\s*(?:{_COLON}|:=|=>|=(?!>))"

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
_SYMBOL = r"[!@#$%^~]"
# A symbol or digit nearby. Rules that need one check this first, because it is cheap.
_SIGN_AHEAD = rf"(?=\S{{0,64}}?(?:{_SYMBOL}|[0-9]))"
_QUOTE = r"\\?['\"`]"

# Where a bare value stops short of the next whitespace: at closing punctuation before whitespace or
# another field, at an escaped newline before another field, at a second secret, and at a closing
# tag. A second secret counts even when it is already redacted, so that a second pass over the text
# sees the same values as the first.
_CLOSER = r"[,;&|)\]}'\"`]"
_MARKER = r"\[(?:[A-Z_]+_)?REDACTED\]"
# A Markdown field name is left out, because its markup could be part of a password.
_NEXT_FIELD = (
    r"(?:(?:[\w.\-]{1,40}|[A-Z]\w{0,20}(?: \w{1,20}){1,3})(?:\\?['\"])?\s*[:=]|(?i:bearer)\s)"
)
_NEXT_SECRET = (
    rf"(?:{_LABEL}{_SEPARATOR}(?:\s*(?:{_QUOTE}|{_MARKER})|\s+\S{{8}})"
    rf"|(?i:bearer)\s+(?:[\w.\-]{{20}}|{_MARKER})|:{_MARKER}@)"
)
_VALUE_STOP = (
    rf"(?:{_CLOSER}{{1,9}}(?:\s|\Z|{_NEXT_FIELD})|(?:\\[nrt]){{1,4}}{_NEXT_FIELD}"
    rf"|{_NEXT_SECRET}|</[A-Za-z])"
)
_BARE_CHAR = rf"(?:(?!{_VALUE_STOP})\S)"
_BRACKETED = r"\([^\s()]*\)|\[[^\s\[\]]*\]"

_VALUE_END = rf"(?:[\\'\"`]|\s|\Z|{_VALUE_STOP})"
# get_token() or os.environ["TOKEN"]
_CODE_SUFFIX = rf"(?:\(\)|[(\[]['\"][^'\"\s]*['\"][)\],])(?:{_VALUE_END}|[.(\[])"

_NOT_SECRET = (
    # Comparison (in ":==", the first "=" belongs to ":="), home path, URL
    r"(?<=[^:]=)=|~/|[A-Za-z][A-Za-z0-9+.\-]*://"
    r"|!?\[[^\[\]\r\n]{0,80}\]\("  # Markdown link or image
    # Already redacted, here or by a provider pattern
    rf"|\[REDACTED\]|\[[A-Z_]+_REDACTED\](?:{_VALUE_END}|@)"
    r"|\$\([\w./\-]+\s"  # $(command with arguments)
    r"|[A-Za-z_][\w.]*[(\[]['\"]"  # get("name") or settings["name"]
    # $name, $NAME, $this->name, $env:NAME, $_POST["name"]
    r"|\$(?:[A-Z0-9_]+|[a-z_]+)(?:(?:->|[.:])[A-Za-z_]+)*"
    rf"(?:{_VALUE_END}|\(\)|[(\[]['\"])"
    # ${NAME}, $(command), %(name)s, {name!r}, %NAME%, 1,000,000, $0.15 and u64::MAX
    r"|(?:[$%][({]+[\w.:\-]+[)}]+s?|\{+[\w.]+![rsa]\}+|%[A-Z_]+%|\$?\d[\d,.]*|\w+(?:::\w+)+)"
    rf"{_VALUE_END}"
)


def _secret_start(char: str) -> str:
    """Build a lookahead for a value that reads as a secret.

    That is eight plain characters, or eight of any kind with a password symbol or a digit among
    them. Each search repeats ``char``, which cannot leave the value. The bound keeps a long line of
    labels linear.
    """
    # f(user1), tuple[int32, ...], (RFC-7519) or <token-1>
    bracketed_term = rf"[\w.]*[(\[{{<]{char}{{0,64}}[)\]}}>,]{_VALUE_END}"
    return (
        rf"(?={_PLAIN}{{8}}|{_SIGN_AHEAD}(?!{_NOT_SECRET})(?={char}{{8}})"
        rf"(?:{char}{{0,64}}?{_SYMBOL}|(?!{bracketed_term}){char}{{0,64}}?[0-9]))"
    )


def _quoted_rest(group: int) -> str:
    """Match up to the closing quote that pairs with the opening quote in ``group``.

    A quote around another label, or one that opens its value, is not a closing quote. The same goes
    for a quote after a redacted label, so that a second pass changes nothing.
    """
    next_label = rf"\\?{_LABEL}(?:{_SEPARATOR}\s*(?:\{group}|\[REDACTED\])|\{group}\s*[:=])"
    return rf"(?:(?!\{group}|{next_label})(?:\\.|[^\\\r\n]))*+\{group}"


# Groups in _LABELLED_SECRET: 1 is the label, 2 a quote that closes, 3 a quote that never closes.
# The repeats are possessive because backtracking state would take over 200 bytes per character.
_QUOTED_CHAR = r"(?:(?!\2)\S)"
_QUOTED_VALUE = (
    rf"({_QUOTE})(?:{_secret_start(_QUOTED_CHAR)}"
    # A symbol inside the first word also marks a secret that contains spaces
    rf"|(?!{_NOT_SECRET})(?={_QUOTED_CHAR}{{0,64}}?\w{_SYMBOL}\w)(?=(?:(?!\2)[^\r\n]){{8}}))"
    rf"{_quoted_rest(2)}"
)
_TAIL = rf"(?:{_BRACKETED}|{_BARE_CHAR})"
_BARE_VALUE = (
    rf"(?:({_QUOTE})(?!{_quoted_rest(3)}))?(?!{_QUOTE}){_secret_start(_BARE_CHAR)}"
    rf"(?:(?:(?!{_NEXT_SECRET}){_PLAIN}){{8,}}+(?:(?={_CODE_SUFFIX})|{_TAIL}*+)|{_TAIL}++)"
)
# After these, a bare word can be a secret. After any other separator, such as "=>" or the one that
# follows a quoted label, it is a variable name.
_PLAIN_SEPARATOR = rf"(?:(?:{_MARKUP})?\s*{_COLON}|\s*(?::=|=(?!>)))"
_NOT_A_WORD = rf"(?=\s*(?:{_QUOTE}|{_SIGN_AHEAD}{_BARE_CHAR}{{0,64}}?(?:{_SYMBOL}|[0-9])))"
_LABELLED_SECRET = (
    rf"({_LABEL}(?:{_PLAIN_SEPARATOR}|{_SEPARATOR}{_NOT_A_WORD})\s*)"
    rf"(?:{_QUOTED_VALUE}|{_BARE_VALUE})"
)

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
        # A URL password goes first, so "x-access-token:...@github.com" keeps its host. Neither the
        # user nor the password may contain a character that could start another field.
        (
            r"(://[\w.%+\-]+:)[^\s@/:'\"`,;&|=()\[\]\\]+(?=@[\w.\-]+(?:[:/?#\s'\"`)\],;|\\]|\Z))",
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
