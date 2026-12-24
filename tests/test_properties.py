"""Property tests for secret redaction and salience scoring."""

import re
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from hypothesis import assume, example, given
from hypothesis import strategies as st

from memory_mcp.redaction import may_contain_secrets, redact_secrets
from memory_mcp.scoring import compute_salience_score

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return _NOW


def _frozen_clock():
    # compute_salience_score reads the clock itself. Two calls a few microseconds apart can round
    # to different values at a 0.001 boundary, so the comparisons below pin the clock.
    return patch("memory_mcp.scoring.datetime", _FrozenDatetime)


def _token(marker: str, prefix: str, alphabet: str, min_size: int, max_size: int | None = None):
    body = st.text(alphabet=alphabet, min_size=min_size, max_size=max_size or min_size + 30)
    return body.map(lambda b: (prefix + b, f"[{marker}_REDACTED]"))


_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_UPPER_DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_BASE64URL = _ALNUM + "_-"

# GitHub App installation tokens are either opaque or an app ID and a JWT.
_installation_jwts = st.lists(
    st.text(alphabet=_BASE64URL, min_size=20, max_size=60), min_size=3, max_size=3
).map(lambda parts: ("ghs_1234567_eyJ" + ".".join(parts), "[GITHUB_APP_TOKEN_REDACTED]"))

# A random key always has a capital or a digit. A slug such as "sk-admin-panel-..." has neither.
_scoped_openai_keys = (
    st.sampled_from(["sk-proj-", "sk-svcacct-", "sk-service-", "sk-admin-"])
    .flatmap(lambda prefix: _token("OPENAI_KEY", prefix, _BASE64URL, 20))
    .filter(lambda planted: re.search("[A-Z0-9]", planted[0]))
)

# Each value is a token and the marker that must replace all of it.
provider_tokens = st.one_of(
    _token("ANTHROPIC_KEY", "sk-ant-", _BASE64URL, 20),
    _token("OPENAI_KEY", "sk-", _ALNUM, 48),
    _scoped_openai_keys,
    _token("GITHUB_PAT", "github_pat_", _ALNUM + "_", 20),
    _token("GITHUB_PAT", "ghp_", _ALNUM, 36),
    _token("GITHUB_OAUTH", "gho_", _ALNUM, 36),
    _token("GITHUB_APP_TOKEN", "ghs_", _ALNUM, 36),
    _token("GITHUB_APP_TOKEN", "ghu_", _ALNUM, 36),
    _token("GITHUB_APP_TOKEN", "ghr_", _ALNUM, 36),
    _installation_jwts,
    _token("SLACK_TOKEN", "xoxb-", _ALNUM + "-", 10),
    _token("AWS_KEY", "AKIA", _UPPER_DIGITS, 16, 16),
    _token("GCP_API_KEY", "AIza", _BASE64URL, 35, 35),
)

# The second kind has more symbols. Its first and last characters keep it from reading as a variable
# or as the punctuation around a value. "%NAME%" is a Windows variable.
passwords = st.one_of(
    st.text(alphabet=_ALNUM + "_-./+!@#%^", min_size=8, max_size=40),
    st.builds(
        "{}{}{}".format,
        st.sampled_from(_UPPER_DIGITS),
        st.text(alphabet=_ALNUM + "_-./+!@#%^$*~?&;,|(){}[]", min_size=6, max_size=38),
        st.sampled_from("0123456789"),
    ),
).filter(lambda text: redact_secrets(text) == text and not re.fullmatch("%[A-Z_]+%", text))

# Assemble the key labels at runtime so secret scanners ignore them.
_DASHES = "-" * 5
_KEY_LABEL = " ".join(["PRIVATE", "KEY"])
_OPENSSH_LABEL = " ".join(["OPENSSH", "PRIVATE", "KEY"])

# Fragments that the redaction patterns key on, so generated text exercises them.
_FRAGMENTS = [
    "password: ",
    "token=",
    "api_key = ",
    "bearer ",
    "postgres://user:",
    "@host/db",
    f"{_DASHES}BEGIN {_KEY_LABEL}{_DASHES}",
    f"{_DASHES}END {_KEY_LABEL}{_DASHES}",
    f"{_DASHES}BEGIN {_OPENSSH_LABEL}{_DASHES}\n",
    "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n",
    "[REDACTED]",
    '"password": "',
    "**Password:** ",
    "`token`: ",
    "secret := ",
    "password => ",
    "'api_key' => '",
    "SECRET_KEY=",
    "${SECRET_KEY:-",
    "PASSWORD=${DB_PASSWORD:-",
    "changeme1}",
    "secret_key = ",
    "**API Key:** ",
    "access_key: '",
    "pwd=",
    "$config['api_key'] = '",
    "[password] => ",
    "define('password', '",
    "| password | ",
    " |\n",
    "- name: PASSWORD\n  value: ",
    '{"name": "api_key", "value": "',
    "password is ",
    "--token ",
    "api key '",
    "<password>",
    "</password>",
    "P@ssw0rd!2024",
    'os.environ["KEY1"]',
    "&user=",
    "://",
    "'",
    '"',
    "\n",
    " ",
]
texts = st.lists(st.one_of(st.text(max_size=20), st.sampled_from(_FRAGMENTS)), max_size=12).map(
    "".join
)


@given(planted=provider_tokens)
def test_redaction_replaces_provider_token_with_exactly_its_marker(
    planted: tuple[str, str],
) -> None:
    token, marker = planted
    assert redact_secrets(token) == marker
    assert redact_secrets(f"use {token} here") == f"use {marker} here"
    assert may_contain_secrets(token)


@given(prefix=texts, planted=provider_tokens, suffix=texts)
def test_redaction_removes_planted_provider_token(
    prefix: str, planted: tuple[str, str], suffix: str
) -> None:
    token, _ = planted
    tail = token[-12:]
    assume(tail not in prefix + suffix)
    assert tail not in redact_secrets(f"{prefix} {token} {suffix}")


_bare_labels = st.sampled_from(
    ["password: ", "password=", "**Password:** ", "**Password**: ", "`password`: "]
)
_quoted_labels = st.sampled_from(
    [
        "password=",
        "password := ",
        "password => ",
        "'password' => ",
        "**Password:** ",
        "secret_key = ",
        "$config['api_key'] = ",
    ]
)
# After a Markdown label or an operator, a bare word is prose or a variable name.
_signed_passwords = passwords.filter(lambda text: re.search(r"[0-9!@#$%^~]", text))


@given(label=_bare_labels, password=_signed_passwords)
def test_redaction_removes_the_whole_bare_password(label: str, password: str) -> None:
    assert redact_secrets(f"{label}{password}") == f"{label}[REDACTED]"


@given(
    label=st.sampled_from(["password:=", "password=>", "'password'=>"]),
    quote=st.sampled_from(["", "'", '"']),
    password=_signed_passwords,
)
def test_redaction_removes_a_password_right_after_an_operator(
    label: str, quote: str, password: str
) -> None:
    assert re.fullmatch(
        rf"{re.escape(label[:-1])}[=>]?\[REDACTED\]{quote}?",
        redact_secrets(f"{label}{quote}{password}{quote}"),
    )


@given(label=_quoted_labels, password=passwords)
def test_redaction_removes_the_whole_quoted_password(label: str, password: str) -> None:
    assert redact_secrets(f'{label}"{password}" next') == f"{label}[REDACTED] next"


# Closing punctuation can end a value when another field follows it.
_unpunctuated = _signed_passwords.filter(lambda text: not re.search(r"[,;&|)\]}]", text))


@given(
    first_label=_bare_labels, first=_unpunctuated, second_label=_bare_labels, second=_unpunctuated
)
def test_redaction_removes_two_passwords_on_one_line(
    first_label: str, first: str, second_label: str, second: str
) -> None:
    assert redact_secrets(f"{first_label}{first} {second_label}{second}") == (
        f"{first_label}[REDACTED] {second_label}[REDACTED]"
    )


_key_labels = st.sampled_from(
    ["SECRET_KEY=", "secret_key = ", "access_key: ", "**API Key:** ", "[password] => "]
)
# After these labels, "s3_key" and "@key" are variables, and "f(x)" is a call.
_keys = _signed_passwords.filter(lambda text: not re.search(r"[_.]|^@[a-z]+$|^\W*\w+[(\[{]", text))


@given(label=_key_labels, key=_keys)
def test_redaction_removes_the_whole_bare_key(label: str, key: str) -> None:
    assert redact_secrets(f"{label}{key}") == f"{label}[REDACTED]"
    assert redact_secrets(f"x: 1 {label}{key}") == f"x: 1 {label}[REDACTED]"


@given(password=_unpunctuated, label=_key_labels, key=_keys)
def test_redaction_removes_a_password_and_a_key_on_one_line(
    password: str, label: str, key: str
) -> None:
    assert redact_secrets(f"password: {password} {label}{key}") == (
        f"password: [REDACTED] {label}[REDACTED]"
    )


@given(password=_keys.filter(lambda text: re.search("^[^|]*[A-Za-z][^|]*$", text)))
def test_redaction_removes_a_password_in_a_table_cell(password: str) -> None:
    assert redact_secrets(f"| **Password:** | {password} | bob |") == (
        "| **Password:** | [REDACTED] | bob |"
    )


# A word with a letter and a digit
_words = st.text(alphabet=_ALNUM, min_size=8, max_size=80).filter(
    lambda text: re.search("[A-Za-z]", text) and re.search("[0-9]", text)
)


@given(
    label=st.sampled_from(["The password is ", "api key was '", "login bob password ", "--token "]),
    word=_words,
    after=st.sampled_from(["", " and", ", user: bob", "' next", ").", "\n"]),
)
def test_redaction_removes_a_password_with_no_separator(label: str, word: str, after: str) -> None:
    assert redact_secrets(f"{label}{word}{after}") == f"{label}[REDACTED]{after}"


@given(
    password=_keys.filter(
        lambda text: re.search("[A-Za-z]", text) and not re.search(r"-|\$\{", text)
    )
)
def test_redaction_removes_a_password_in_an_xml_element(password: str) -> None:
    assert redact_secrets(f"<db><password>{password}</password><user>bob</user></db>") == (
        "<db><password>[REDACTED]</password><user>bob</user></db>"
    )


@given(password=passwords, planted=provider_tokens)
def test_redaction_removes_a_password_next_to_a_provider_token(
    password: str, planted: tuple[str, str]
) -> None:
    token, marker = planted
    assert redact_secrets(f'{{"password":"{password}","next":"{token}"}}') == (
        f'{{"password":[REDACTED],"next":"{marker}"}}'
    )
    assert redact_secrets(f"password={password}&next={token}") == (
        f"password=[REDACTED]&next={marker}"
    )


@given(text=texts)
@example(text="token=postgres://user:x@host/db")
@example(text="token=mysql://user:x@host1/db")
@example(text="api_key=sk-proj-" + "A1" * 30)
@example(text="token://x:!y@")
@example(text="db://token:~@host")
@example(text="token://,:?@")
@example(text='password:"fakefake"0')
@example(text='passwd:password:"fakefake')
@example(text='passwd:"password:"fakefake""')
@example(text='password = os.environ["KEY1"]')
@example(text="access_key:'pwd='fakefake1'0")
def test_redaction_is_idempotent(text: str) -> None:
    once = redact_secrets(text)
    assert redact_secrets(once) == once


unit = st.floats(min_value=0.0, max_value=1.0)
access_counts = st.integers(min_value=0, max_value=1_000)
ages = st.floats(min_value=0.0, max_value=3_650.0)


@given(importance=unit, trust=unit, accesses=access_counts, age_days=st.none() | ages)
def test_salience_stays_within_unit_interval(
    importance: float, trust: float, accesses: int, age_days: float | None
) -> None:
    last = None if age_days is None else datetime.now(UTC) - timedelta(days=age_days)
    assert 0.0 <= compute_salience_score(importance, trust, accesses, last) <= 1.0


@given(importance=unit, trust=unit, low=access_counts, extra=access_counts, age_days=ages)
def test_salience_never_drops_with_more_accesses(
    importance: float, trust: float, low: int, extra: int, age_days: float
) -> None:
    last = _NOW - timedelta(days=age_days)
    with _frozen_clock():
        fewer = compute_salience_score(importance, trust, low, last)
        more = compute_salience_score(importance, trust, low + extra, last)
    assert more >= fewer


@given(importance=unit, trust=unit, accesses=access_counts, recent=ages, extra=ages)
def test_salience_never_rises_with_age(
    importance: float, trust: float, accesses: int, recent: float, extra: float
) -> None:
    with _frozen_clock():
        newer = compute_salience_score(importance, trust, accesses, _NOW - timedelta(days=recent))
        older = compute_salience_score(
            importance, trust, accesses, _NOW - timedelta(days=recent + extra)
        )
    assert older <= newer
