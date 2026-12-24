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
# These are also common names for variables, so a value after one needs more signs of a secret.
_KEY_LABEL = (
    r"(?i:(?:secret|access|encryption)[ _-]?key|(?:api|private) key"
    r"|pass[ _-]?phrase|passcode|passwords)"
)
_ANY_LABEL = rf"(?:{_LABEL}|{_KEY_LABEL})"
# pwd, DB_PWD and userPwd
_PWD = r"(?:(?i:(?<![A-Za-z])pwd)|(?<=[a-z])Pwd)"
# JSON and dict literals quote the label, and JSON inside a string escapes that quote.
_LABEL_QUOTE = r"\\?['\"]"
_QUOTE = r"\\?['\"`]"
_PLAIN_SEPARATOR = rf"(?:{_LABEL_QUOTE})?\s*[:=]"
# Markdown puts bold, italics or backticks around a label. They close before or after the colon.
_MARKUP = r"[*_`]{1,4}"
_MARKDOWN = rf"(?:(?:{_MARKUP})?\s*:{_MARKUP}(?=\s)|(?!_+\s*[:=]){_MARKUP}\s*[:=])"
# Go assigns with ":=", and Ruby and PHP write a pair with "=>". An underscore before the separator
# is more often the end of a variable name than Markdown, so "token_:" belongs here too.
_ASSIGNMENT = rf"(?:(?:{_LABEL_QUOTE}|{_MARKUP})?\s*(?::=|=>)|_{{1,4}}\s*[:=])"
_SEPARATOR = rf"(?:{_ASSIGNMENT}|{_MARKDOWN}|{_PLAIN_SEPARATOR})"
# password: str = and var password string =
_TYPED = (
    r"(?:\s*:\s*|[ \t]+)(?:Optional\[)?(?:str|bytes|[sS]tring|SecretStr|&(?:'static )?str)\]?"
    r"(?:\s*\|\s*(?:None|null|undefined))?\s*=(?!=)"
)
# config['password'] = and [password] =>
_SUBSCRIPT = rf"(?:{_LABEL_QUOTE})?\]\s*=(?!=)"
# {"name": "password", "value": and the same two fields on two lines, as in YAML
_PAIRED = (
    rf"(?:{_LABEL_QUOTE})?(?:\s*,|[ \t]*\r?\n)\s*(?:{_LABEL_QUOTE})?(?i:value)(?:{_LABEL_QUOTE})?"
    r"[ \t]*[:=](?![=>])(?=[ \t]*\S)"
)
# define('password', and os.Setenv("DB_PASSWORD",
_ARGUMENT = rf"(?i:define|setenv)\(\s*['\"][\w.\-]{{0,60}}?{_ANY_LABEL}['\"]\s*,"
# | **Password:** |
_CELL = rf"\|[ \t]*[*_`]{{0,4}}[\w \-]{{0,30}}?{_ANY_LABEL}[*_`:]{{0,5}}[ \t]*\|"
# "password is", "password" and "--password", with a space where a separator would be
_GAP = rf"[ \t]+(?:(?:is|was)[ \t]+)?(?:{_QUOTE})?"
# <password> and <db:password type="x">
_TAG_NAME = rf"[\w.:\-]{{0,60}}?(?:{_ANY_LABEL}|{_PWD})"
_TAG = rf"<{_TAG_NAME}(?:\s[^<>]{{0,200}})?>"

# Patterns that indicate potentially sensitive content - never auto-approve
SENSITIVE_PATTERNS = (
    # Credential keywords
    rf"{_ANY_LABEL}(?:{_SEPARATOR}|{_TYPED}|{_SUBSCRIPT}|{_PAIRED})",
    rf"{_PWD}(?:{_SEPARATOR}|{_PAIRED})",
    _ARGUMENT,
    _CELL,
    rf"{_ANY_LABEL}{_GAP}(?=\S{{0,64}}?(?:[0-9]|\w[!$%^~*]\w))\S{{8}}",
    _TAG,
    # Connection strings with credentials
    r"://[^:/\s]+:[^@\s/]+@",  # user:pass@host in URLs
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

# Where a bare value stops short of the next whitespace: at closing punctuation before whitespace or
# another field, at an escaped newline before another field, at a second secret, and at a closing
# tag. A second secret counts even when it is already redacted, so that a second pass over the text
# sees the same values as the first.
_CLOSER = r"[,;&|)\]}'\"`]"
_MARKER = r"\[(?:[A-Z_]+_)?REDACTED\]"
# A Markdown field name is left out, because its markup could be part of a password. So is a name of
# several words with a digit in the first, as in "Tom&Jerry99 User: bob".
_FIELD = r"(?:[\w.\-]{1,40}|[A-Z][A-Za-z]{0,20}(?: \w{1,20}){1,3})"  # user_id, Initial Catalog
_NEXT_FIELD = rf"(?:{_FIELD}{_PLAIN_SEPARATOR}|(?i:bearer)\s)"
# In "A0000)A0 user: bob", the field is "user" and "A0" is the end of the password.
_CLOSING = rf"{_CLOSER}{{1,9}}(?:\s|\Z|(?!(?<=[)\]}}])\w{{1,21}} [a-z]){_NEXT_FIELD})"
_FIELD_END = rf"{_CLOSING}|(?:\\[nrt]){{1,4}}{_NEXT_FIELD}|</[A-Za-z]"
# What follows a quote that opens a value. Anything else follows a closing quote.
_OPENS = rf"(?!\s|{_CLOSING})(?=[^\r\n]{{8}})"


def _next_secret(label: str, separator: str) -> str:
    """Match the start of a second secret, with ``separator`` after its ``label``."""
    return (
        rf"(?:{label}{separator}(?:\s*(?:{_QUOTE}{_OPENS}|{_MARKER})|\s+\S{{8}})"
        rf"|{_PWD}{separator}\s*{_MARKER}"
        rf"|(?i:bearer)\s+(?:[\w.\-]{{20}}|{_MARKER})|:{_MARKER}@)"
    )


_NEXT_SECRET = _next_secret(_ANY_LABEL, _SEPARATOR)
_BARE_CHAR = rf"(?:(?!{_FIELD_END}|{_NEXT_SECRET})\S)"
_BRACKETED = r"\([^\s()]*\)|\[[^\s\[\]]*\]"

# A bare value stops at any label, but the checks for a secret read on through a Markdown label, one
# with an operator, or one from _KEY_LABEL. Otherwise a short value that touches such a label would
# be kept.
_CHECK_STOP = rf"(?:{_FIELD_END}|{_next_secret(_LABEL, _PLAIN_SEPARATOR)})"
_CHECKED_CHAR = rf"(?:(?!{_CHECK_STOP})\S)"
_VALUE_END = rf"(?:[\\'\"`]|\s|\Z|{_CHECK_STOP})"
# get_token() or os.environ["TOKEN"]
_CODE_SUFFIX = rf"(?:\(\)|[(\[]['\"][^'\"\s]*['\"][)\],])(?:{_VALUE_END}|[.(\[])"


def _not_secret(end: str) -> str:
    """Match a value that refers to a secret or is ordinary text, up to its ``end``."""
    return (
        r"(?<==)=|~/|[A-Za-z][A-Za-z0-9+.\-]*://"  # comparison, home path, URL
        r"|!?\[[^\[\]\r\n]{0,80}\]\("  # Markdown link or image
        r"|\$\([\w./\-]+\s"  # $(command with arguments)
        rf"|\$\{{\w+:{_MARKER}"  # ${SECRET_KEY:-...}, with the default already redacted
        r"|[A-Za-z_][\w.]*[(\[]['\"]"  # get("name") or settings["name"]
        # The next two may follow an operator that was read as part of the value
        r"|(?:(?<=:)=|(?<==)>)?(?:"
        # Already redacted, here or by a provider pattern
        rf"\[REDACTED\]|\[[A-Z_]+_REDACTED\](?:{end}|@)"
        # $name, $NAME, $this->name, $env:NAME, $_POST["name"]
        r"|\$(?:[A-Z0-9_]+|[a-z_]+)(?:(?:->|[.:])[A-Za-z_]+)*"
        rf"(?:{end}|\(\)|[(\[]['\"]))"
        # ${NAME}, $(command), %(name)s, {name!r}, %NAME%, 1,000,000, $0.15 and u64::MAX
        r"|(?:[$%][({]+[\w.:\-]+[)}]+s?|\{+[\w.]+![rsa]\}+|%[A-Z_]+%|\$?\d[\d,.]*|\w+(?:::\w+)+)"
        rf"{end}"
    )


_NOT_SECRET = _not_secret(_VALUE_END)


def _secret_start(char: str, end: str = _VALUE_END) -> str:
    """Build a lookahead for a value that reads as a secret.

    That is eight plain characters, or eight of any kind with a password symbol or a digit among
    them. Each search repeats ``char``, which cannot leave the value. The bound keeps a long line of
    labels linear.
    """
    # f(user1), (RFC-7519) or <token-1>, and tuple[int32, ...] if the line ends there or the bracket
    # closes later. If it closes on a later line, a field such as "user: bob" on this one marks a
    # password, except after "= ".
    closed = rf"[(\[{{<]{char}{{0,64}}[)\]}}>]"

    def unclosed(not_a_password: str) -> str:
        return "|".join(
            rf"\{start}{char}{{0,64}},(?=\s*?[\r\n]|[^\r\n]{{0,200}}\{end_bracket}|{not_a_password}"
            rf"[^\r\n]{{0,200}}[,(\[{{][ \t]*\r?\n[^\{start}\{end_bracket}]{{0,400}}\{end_bracket})"
            for start, end_bracket in ("()", "[]", "{}", "<>")
        )

    no_field = r"(?![^\r\n]{0,200}\w:\s)"
    bracketed_term = (
        rf"(?:[\w.]*(?:{closed}|{unclosed(no_field)})|(?<==[ ])[\w.]*(?:{unclosed('')})){end}"
    )
    return (
        rf"(?={_PLAIN}{{8}}|{_SIGN_AHEAD}(?!{_not_secret(end)})(?={char}{{8}})"
        rf"(?:{char}{{0,64}}?{_SYMBOL}|(?!{bracketed_term}){char}{{0,64}}?[0-9]))"
    )


def _quoted_rest(group: int) -> str:
    """Match up to the closing quote that pairs with the opening quote in ``group``.

    A quote around another label, or one that opens its value, is not a closing quote. The same goes
    for a quote after a redacted label, so that a second pass changes nothing.
    """
    value = rf"\s*(?:\{group}{_OPENS}|\[REDACTED\])"
    next_label = rf"\\?(?:{_ANY_LABEL}|{_PWD})(?:{_SEPARATOR}{value}|\{group}\s*[:=])"
    return rf"(?:(?!\{group}|{next_label})(?:\\.|[^\\\r\n]))*+\{group}"


# Groups in _LABELLED_SECRET: 1 is the label, 2 a quote that closes, 3 a quote that never closes.
# The repeats are possessive because backtracking state would take over 200 bytes per character.
_QUOTED_CHAR = r"(?:(?!\2)\S)"
# 'correct horse battery staple'. A message has a word such as "the" or "invalid" in it.
_MESSAGE_WORD = (
    r"\b(?i:an|and|are|as|at|be|by|can|for|from|has|if|in|is|it|must|no|not|of|on|or|should|that"
    r"|the|this|to|will|with|you|your|again|enter|error|expired|failed|invalid|missing|please"
    r"|required|wrong)\b"
)
# A seed phrase has 12, 15, 18, 21 or 24 words, and any of them may be one of those.
_PASSPHRASE = (
    r"(?:(?:[a-z]{3,8} ){11}(?:(?:[a-z]{3,8} ){3}){0,4}[a-z]{3,8}"
    rf"|(?![a-z ]*{_MESSAGE_WORD})[a-z]{{2,20}}(?: [a-z]{{2,20}}){{3,23}})\2"
)
# 'Your token is invalid.' and 'Passwords differ'
_SPOKEN = r"[A-Za-z]{1,20}(?:'[a-z]{1,2})?,?"
_MESSAGE = (
    rf"['\"](?={_SPOKEN} )(?:(?:{_SPOKEN} ){{0,12}}{_MESSAGE_WORD}[ .,!?'\"]"
    rf"|{_ANY_LABEL}s?(?: {_SPOKEN}){{1,12}}[.!?]?['\"])"
)
_QUOTED_VALUE = (
    rf"({_QUOTE})(?:{_secret_start(_QUOTED_CHAR)}"
    # A symbol inside the first word also marks a secret that contains spaces
    rf"|(?!{_NOT_SECRET})(?={_QUOTED_CHAR}{{0,64}}?\w{_SYMBOL}\w)(?=(?:(?!\2)[^\r\n]){{8}})"
    rf"|(?={_PASSPHRASE}))"
    rf"{_quoted_rest(2)}"
)
_TAIL = rf"(?:{_BRACKETED}|{_BARE_CHAR})"
_BARE_VALUE = (
    rf"(?:({_QUOTE})(?!{_quoted_rest(3)}))?(?!{_QUOTE}){_secret_start(_CHECKED_CHAR)}"
    rf"(?:(?:(?!{_NEXT_SECRET}){_PLAIN}){{8,}}+(?:(?={_CODE_SUFFIX})|{_TAIL}*+)|{_TAIL}++)"
)
# After an assignment or a quoted label, a bare word is a variable name. After a Markdown label it
# is prose, and one in backticks is a type or a name.
_SIGN = rf"{_SIGN_AHEAD}{_BARE_CHAR}{{0,64}}?(?:{_SYMBOL}|[0-9])"
_NOT_A_NAME = rf"(?=\s*(?:{_QUOTE}|{_SIGN}))"
_NOT_PROSE = rf"(?=\s*(?:['\"]|{_SIGN}))"
# parse(token), !token.has(1), $this->hash(1), &oauth2.Token{}, tokens[0] and `Bearer ${token}`. A
# letter or digit after the closing bracket, or before a symbol other than "!=", marks a password.
# So does a bracket that does not close on its line, unless the line ends right after it.
_CODE = (
    r"(?:(?:[!&]{0,2}|\$(?=\w+->))[A-Za-z_]\w*+(?:(?:\.|::|->)[A-Za-z_]\w*+)*+"
    rf"[(\[{{](?!\S{{0,64}}?\w{_SYMBOL}(?!=)|[^\s()\[\]{{}}]*[)\]}}]\w)"
    r"(?=[^)\]}\r\n]{0,200}[)\]}]|[ \t]*(?:[\r\n]|\Z))|`[^`\r\n]{0,80}\$\{)"
)
# settings.s3_secret_key, KEY_2, @access_key and @passphrase
_WORD = r"[A-Za-z]{0,30}[0-9]{0,3}"
_MORE_WORDS = rf"(?:(?:_|(?:\??\.|->|::)(?=[A-Za-z_])){_WORD}){{1,9}}"
# k8s_secret_key, ed25519_key and s3SecretKey
_KEY_NAME = (
    r"(?:(?:ed25519|(?:[A-Za-z]{1,20}[0-9]{1,2}){1,3})[A-Za-z_]{0,40}_(?i:key|token|secret)"
    r"|(?:[a-z]{1,3}|oauth)[0-9]{1,2}[A-Za-z]{0,20}(?:Key|Token|Secret))"
)
# AES-256-GCM, argon2id, sha256sum, id_ed25519, secp256k1 and 2048-bit
_ALGORITHM = (
    r"(?i:(?:id_)?(?:aes|rsa|ecdsa|ed25519|x25519|sha|md5|hmac|argon2|bcrypt|scrypt|pbkdf2|chacha20)"
    r"(?:[-_]?(?:gcm|cbc|ctr|siv|id|sum|sha|hmac|poly1305|2048|3072|4096|[0-9]{1,3}(?![0-9]))){0,4}"
    r"|secp[0-9]{3}[kr]1|[0-9]{3,4}-bit)"
)
_FILE = r"[\w.\-~/]{1,200}\.(?:key|pem|crt|cer|p8|p12|pfx|json|ya?ml|txt)"
# The full stop may end a sentence.
_NAME = (
    rf"(?:@?(?=[A-Za-z_]){_WORD}{_MORE_WORDS}|@[a-z]{{1,30}}|(?:{_ALGORITHM}|{_FILE})(?:\.(?!\S))?"
    rf"|process\.env\.\w+!|Uint8Array){_VALUE_END}"
)
# Option<[u8; 32]> and [u8; 32]
_TYPE = r"(?:[A-Z][A-Za-z]{2,20}<[^\r\n<>]{1,60}>(?:[\s,;)\]}>=]|\Z)|&?\[[iu][0-9]{1,3};)"
# "client_secret", as in a list of fields
_FIELD_NAME = rf"{_QUOTE}(?:\w{{0,60}}_)?{_ANY_LABEL}(?:_?[Ii][Dd])?{_QUOTE}"
_ADDRESS = rf"{_QUOTE}?(?:arn:|<https?:)"
# "SECRET_KEY=" has no value if the next line is "DB_PORT=5432", "s3_bucket: files", "S3_BUCKET=",
# "[profile2]" or "[hostname1] => db1".
_NOT_EMPTY = (
    r"(?![ \t]*\r?\n\s*(?:#?[ \t]*(?:[\w.\-]{1,40}[ \t]*:(?!\S)"
    r"|(?:[a-z][a-z0-9_.\-]{2,40}|[A-Z][A-Z0-9_.\-]{2,40})[ \t]*=[ \t]*[^\s=])"
    r"|[A-Z][A-Z0-9_]{0,40}=[ \t]*(?:[\r\n]|\Z)|\[[\w .:\-]{1,40}\][ \t]*(?:=>|[\r\n]|\Z)))"
)
_NOT_A_REFERENCE = (
    rf"{_NOT_EMPTY}(?!\s*(?:{_CODE}|{_NAME}|{_KEY_NAME}{_VALUE_END}|{_FIELD_NAME}|{_ADDRESS}"
    rf"|{_TYPE})){_NOT_A_NAME}"
)
# {"name": "max_token", "value": 4096.5}
_PAIR_SEPARATOR = rf"{_PAIRED}(?!\s*[0-9.]+{_VALUE_END}){_NOT_A_REFERENCE}"


def _pair(label: str) -> str:
    """Match a pair with ``label`` as a string, or as the bare value of a name or key field."""
    field = r"(?i:(?<![A-Za-z])(?:name|key))\s*[:=]\s*[\w.\-/]{0,60}?"
    return rf"(?:{label}(?={_LABEL_QUOTE})|{field}{label}){_PAIR_SEPARATOR}"


_KEY_SEPARATOR = (
    rf"(?:(?:{_ASSIGNMENT}|{_PLAIN_SEPARATOR}(?![=>])){_NOT_A_REFERENCE}"
    rf"|{_MARKDOWN}{_NOT_EMPTY}{_NOT_PROSE})"
)
# "pwd" is also the working directory, as in "PWD=/home/user1".
_NOT_A_PATH = rf"(?=\s*['\"]?{_SIGN_AHEAD}[^\s'\"`/\\]{{8}})"
# A row of a Markdown table, with the label in one cell and the value in the next. A value in
# backticks goes up to the closing one. Any other value ends at a tag, or at another field if it has
# eight characters by then.
_CELL_CHAR = r"(?:\\\||(?!</)[^\s|])"
_BACKTICKED_CHAR = r"(?:\\\||[^\s|`])"
_CELL_FIELD = rf"{_CLOSER}{{1,9}}{_NEXT_FIELD}"
_CELL_END = rf"(?:{_VALUE_END}|\|)"
# argon2id, nvarchar(255), [REDACTED] and token=[REDACTED]
_NOT_IN_CELL = (
    rf"(?:`?(?:{_NAME}|(?:{_ALGORITHM}|{_FILE}|[A-Za-z_.]+\([\w.,]*\)){_CELL_END})"
    rf"|(?:[\w.\-]{{1,40}}[:=])?['\"`]?{_MARKER}['\"`]?(?:[ \t]*\||</|{_CELL_FIELD}))"
)


def _signed_secret(char: str, end: str) -> str:
    """Build a lookahead for a secret of ``char`` with a letter, and a digit or a symbol."""
    return (
        rf"(?={char}*[A-Za-z])(?={char}{{0,64}}?(?:{_SYMBOL}|[0-9]))"
        rf"{_secret_start(char, end)}"
    )


_CELL_LINE = (
    rf"({_CELL}[ \t]*(?:<\w{{1,10}}>)*+)(?!{_NOT_IN_CELL})"
    rf"(?:`{_signed_secret(_BACKTICKED_CHAR, _CELL_END)}{_BACKTICKED_CHAR}++`(?=[ \t]*\|)"
    rf"|['\"`]?+{_signed_secret(_CELL_CHAR, _CELL_END)}"
    rf"(?:(?:(?!{_CELL_FIELD}){_CELL_CHAR}){{8,}}+(?={_CELL_FIELD})"
    rf"|{_CELL_CHAR}++(?=[ \t]*\||</)))"
    r"(?=[^\r\n]{0,400}\|[ \t]*\r?$)"
)
# With underscores on both sides, a label is Markdown and not a variable name.
_UNDERSCORED = rf"(?<![A-Za-z0-9_])_{{1,4}}{_ANY_LABEL}_{{1,4}}\s*[:=]"
# SECRET_KEY=... or SECRET_KEY: ... on a line of its own. A Django key can contain "&", ")" and "=".
# After "=" with no space, a name is the value itself and not a variable.
_ENV_FIELD = r"&[A-Z][A-Z0-9_]+="
_ENV_LINE = (
    rf"^([ \t]*(?:export[ \t]+|-[ \t]+)?(?=[A-Z0-9_]+[ \t]*[:=])\w{{0,60}}?{_ANY_LABEL}"
    r"[ \t]*[:=][ \t]*)=?"
    rf"(?!{_CODE}|(?<=\s){_NAME}|{_NOT_SECRET}){_SIGN_AHEAD}"
    rf"(?:(?!{_ENV_FIELD})[\w\-./+!@#$%^~&*()=]){{8,}}(?=[ \t]*\r?$|{_ENV_FIELD})"
)
# The last two forms are tried even where an operator matched. They read the end of "=>" or ":=" as
# the start of the value, which catches a short secret with no space before it.
_LABEL_SEPARATOR = (
    rf"(?:{_ASSIGNMENT}(?!\s*{_CODE}){_NOT_A_NAME}|{_MARKDOWN}{_NOT_PROSE}"
    rf"|{_LABEL_QUOTE}\s*[:=]{_NOT_A_NAME}|\s*[:=])"
)
# The first line has every character that a form can start with, which makes the search much faster.
# It includes U+017F, which matches "s" when case is ignored.
# Each line after it is one form of label and separator. In "password: SecretStr = [REDACTED]", the
# type is not a value.
_LABELLED_SECRET = (
    r"(?=[_adeknpst\u017fADEKNPST])((?:"
    rf"{_UNDERSCORED}{_NOT_PROSE}"
    rf"|(?:{_ANY_LABEL}{_TYPED}|{_ARGUMENT})(?=\s*['\"]{_SIGN_AHEAD})"
    rf"|{_LABEL}(?!{_TYPED}\s*{_MARKER}){_LABEL_SEPARATOR}"
    rf"|{_KEY_LABEL}{_KEY_SEPARATOR}"
    rf"|{_pair(_ANY_LABEL)}"
    rf"|(?:{_PWD}{_KEY_SEPARATOR}|{_pair(_PWD)}){_NOT_A_PATH}"
    rf"|{_ANY_LABEL}{_SUBSCRIPT}(?:>{_NOT_A_REFERENCE}"
    rf"|(?!\s*(?:{_FIELD_NAME}|{_MESSAGE}))(?=\s*['\"]))"
    rf")\s*)(?:{_QUOTED_VALUE}|{_BARE_VALUE})"
)

# After a gap, a secret is a whole word with a letter, and a digit or a symbol. A bot token has a
# colon, and a long base64 key can have slashes.
_GAP_CHAR = r"(?:[A-Za-z0-9_\-+=!@#$%^&*~?]|\.(?=[\w\-])|:(?=[A-Za-z0-9_\-]{20}))"
_GAP_END = rf"(?=[.:)\]]{{0,3}}{_VALUE_END})"
_GAP_WORD = (
    rf"(?:(?={_GAP_CHAR}{{0,64}}?(?:[0-9]|\w[!$%^~*]\w))(?={_GAP_CHAR}{{0,64}}?[A-Za-z])"
    rf"{_GAP_CHAR}{{8,}}+"
    r"|(?=[A-Za-z+/]{0,64}[0-9])(?=[A-Z0-9+/]{0,64}[a-z])(?=[a-z0-9+/]{0,64}[A-Z])"
    rf"[A-Za-z0-9+/]{{40,}}+={{0,2}}){_GAP_END}"
)
_DESCRIPTION = (
    rf"(?:{_FILE}|(?i:(?:scram-)?{_ALGORITHM}|base[0-9]{{2}}(?:url)?|curve25519"
    r"|utf-?(?:8|16|32)(?:le|be)?|iso-8859-[0-9]{1,2})(?:-[a-z]{2,20}+)?"
    # base64-encoded, 32-character, v1.2.3-beta4 and OAuth2.0
    r"|[A-Za-z]{0,10}+[0-9]{1,4}+[a-z]{0,3}+(?:-[a-z]{2,20}+){1,4}+"
    r"|[A-Za-z]{0,12}+[0-9]{1,4}+(?:\.[0-9]{1,4}+)++[\w.\-]{0,40}+"
    # cl100k_base and __STEP_2__
    r"|_{0,2}+(?:[a-z]{1,20}+[0-9]{0,4}+[a-z]?+(?:_{1,2}+[a-z]{0,20}+[0-9]{0,4}+[a-z]?+){1,9}+"
    r"|[A-Z]{1,20}+[0-9]{0,4}+(?:_{1,2}+[A-Z]{0,20}+[0-9]{0,4}+){1,9}+)"
    # $env:PASSWORD2, %PASSWORD2%, bob2@example.com and user=service1
    r"|\$(?:[eE]nv:)?[A-Za-z_]\w*+|%[A-Z_][A-Z0-9_]*+%"
    r"|[\w.+\-]{1,40}@(?:[\w\-]{1,40}\.){1,4}[a-z]{2,6}|[A-Za-z_]{2,20}+=\S*+"
    rf"){_GAP_END}"
)
# prod-db-2, ERC-1155, gpt-4o-mini, com.example.v1#Name and *oauth2.Token. After "password", a word
# like that is the password.
_NAME_PART = r"[A-Za-z]{0,40}+[0-9]{0,5}+[a-z]{0,3}+"
_JOINED_NAME = (
    rf"[@*&]?(?=[A-Za-z_]|[0-9]{{1,4}}[.\-]){_NAME_PART}"
    rf"(?:(?:_{{1,2}}+|[.\-#$](?=[A-Za-z0-9])){_NAME_PART}){{1,9}}+{_GAP_END}"
)
# "token !=x", "token &&x", "--password --verbose", "-Password $config.Value" and
# "Password password2 =", but not "password is -x" or "password '-x'"
_BEFORE_CODE = (
    rf"{_ANY_LABEL}[ \t]+(?:[=&?\-]|[!%^~*+]=|\$[A-Za-z_]\w*+(?:\.\w++)++{_GAP_END}"
    r"|[A-Za-z_]\w*+[ \t]+=[ \t])"
)
# A label that starts a word, which "tiktoken" does not. The first part is the search aid of
# _LABELLED_SECRET. The rest tells "token is x", "--token x" and "Authorization: Token x" from code
# such as "Token nextToken2".
_LONG_KEY = r"(?=(?:[A-Za-z+/_\-]{0,64}[0-9]){3})[A-Za-z0-9+/_\-]{32}"
_GAP_LABEL = (
    r"(?:(?=[aepst\u017fAEPST])(?:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z]))"
    rf"(?=(?i:pass)|{_ANY_LABEL}[ \t]+(?:(?:is|was)[ \t]|(?:{_QUOTE})?{_LONG_KEY})"
    rf"|(?i:access[ _-]?key)[ \t]+(?:{_QUOTE})?[A-Za-z0-9+/]{{40}})"
    r"|(?<![\w\-])--?[\w\-]{0,40}?"
    rf"|(?i:authorization)(?:{_LABEL_QUOTE}\]?)?[ \t]*[:=][ \t]*(?:{_QUOTE})?(?=(?i:token)[ \t]))"
)
_GAP_SECRET = (
    rf"({_GAP_LABEL}"
    rf"(?!{_BEFORE_CODE})(?:(?=(?i:pass))|(?!{_ANY_LABEL}{_GAP}{_JOINED_NAME}))"
    rf"{_ANY_LABEL}{_GAP})(?!{_DESCRIPTION}){_GAP_WORD}"
)
# The value of an XML element goes up to the closing tag. ${user.home}/.ssh/key is a reference.
_TAG_CHAR = r"[^\s<>]"
# @jdbc.password@, #{bean.password} and /home/service1/.ssh/id_rsa
_TAG_REFERENCE = (
    r"(?:@[A-Za-z_.\-]++@|#\{[^\s<>{}]++\}"
    r"|/(?:home|Users|root|etc|usr|var|opt|srv|mnt|run|tmp)/[\w./\-]++)(?=\s*<)"
)
_TAG_SECRET = (
    rf"({_TAG}\s*+)(?!{_DESCRIPTION}|{_TAG_REFERENCE}|{_TAG_CHAR}{{0,64}}?\$\{{)"
    rf"{_signed_secret(_TAG_CHAR, _VALUE_END)}{_TAG_CHAR}++(?:[ \t]++{_TAG_CHAR}++)*+"
    rf"(?=\s*</{_TAG_NAME}\s*>)"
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
        (r"github_pat_[A-Za-z0-9_]{20,}", re.IGNORECASE, "[GITHUB_PAT_REDACTED]"),
        # Before the short prefixes below, which can occur by chance inside its JWT
        (_GITHUB_APP_TOKEN, re.IGNORECASE, "[GITHUB_APP_TOKEN_REDACTED]"),
        (r"sk-[A-Za-z0-9]{48,}", re.IGNORECASE, "[OPENAI_KEY_REDACTED]"),
        (r"ghp_[A-Za-z0-9]{36,}", re.IGNORECASE, "[GITHUB_PAT_REDACTED]"),
        (r"gho_[A-Za-z0-9]{36,}", re.IGNORECASE, "[GITHUB_OAUTH_REDACTED]"),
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
        (_ENV_LINE, re.MULTILINE, r"\1[REDACTED]"),
        (_CELL_LINE, re.MULTILINE, r"\1[REDACTED]"),
        # Key-value pairs with secrets (captures the key, redacts value)
        (_LABELLED_SECRET, 0, r"\1[REDACTED]"),
        # Connection strings with credentials (authority segment only: no spaces or slashes)
        (r"(://[^:/\s]+:)[^@\s/]+(@)", re.IGNORECASE, r"\1[REDACTED]\2"),
        # Bearer tokens
        (r"(bearer\s+)[A-Za-z0-9\-_.]{20,}", re.IGNORECASE, r"\1[REDACTED]"),
        # Last, so that they only add to what the rules above remove
        (_TAG_SECRET, 0, r"\1[REDACTED]"),
        (_GAP_SECRET, 0, r"\1[REDACTED]"),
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
