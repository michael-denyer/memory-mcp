"""Tests for the secret shapes that redaction must catch and the ordinary text it must keep."""

import pytest

from memory_mcp.redaction import may_contain_secrets, redact_secrets

# Assemble fake tokens at runtime so secret scanners ignore them.
_BODY = "Fake0123456789" * 12
_SCOPED_BODY = _BODY[:70] + "_x-Y" + _BODY[:60]
_JWT = ".".join(["eyJ" + _BODY[:30], "eyJ" + _BODY[:120] + "-_", _BODY[:80] + "_-x"])

TOKENS = [
    ("sk-proj-" + _SCOPED_BODY, "[OPENAI_KEY_REDACTED]"),
    ("sk-svcacct-" + _SCOPED_BODY, "[OPENAI_KEY_REDACTED]"),
    ("sk-service-" + _SCOPED_BODY, "[OPENAI_KEY_REDACTED]"),
    ("sk-admin-" + _SCOPED_BODY, "[OPENAI_KEY_REDACTED]"),
    ("sk-" + _BODY[:48], "[OPENAI_KEY_REDACTED]"),
    ("ghp_" + _BODY[:36], "[GITHUB_PAT_REDACTED]"),
    ("gho_" + _BODY[:36], "[GITHUB_OAUTH_REDACTED]"),
    ("ghs_" + _BODY[:36], "[GITHUB_APP_TOKEN_REDACTED]"),
    ("ghs_1234567_" + _JWT, "[GITHUB_APP_TOKEN_REDACTED]"),
    ("ghu_" + _BODY[:36], "[GITHUB_APP_TOKEN_REDACTED]"),
    ("ghr_" + _BODY[:76], "[GITHUB_APP_TOKEN_REDACTED]"),
]


@pytest.mark.parametrize(("token", "marker"), TOKENS, ids=[token[:9] for token, _ in TOKENS])
def test_bare_token_is_replaced_by_its_marker(token, marker):
    assert redact_secrets(token) == marker
    assert redact_secrets(f"Deploy with {token}. Then rotate it.") == (
        f"Deploy with {marker}. Then rotate it."
    )
    assert may_contain_secrets(token) is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A symbol inside the first eight characters
        ("password: P@ssw0rd!2024", "password: [REDACTED]"),
        ("password: P@ssword!", "password: [REDACTED]"),
        ("password: $ecret!Pass9", "password: [REDACTED]"),
        ("password: Pa(ss)w0rd12", "password: [REDACTED]"),
        ("password: P@ss&w0rd,20;24", "password: [REDACTED]"),
        (
            "password is set\npassword=P@ssw0rd!2024\nnext",
            "password is set\npassword=[REDACTED]\nnext",
        ),
        # A symbol after the first eight characters
        ("password: Abcdefgh12!tail@more", "password: [REDACTED]"),
        ("password: Abcdefgh12&tail", "password: [REDACTED]"),
        # A value stops at the next label, so the secret after it is caught too
        ("token=ab$-password: fakefake1234", "token=ab$-password: [REDACTED]"),
        # Quoted values run to the closing quote
        ("password='P@ssw0rd!2024'", "password=[REDACTED]"),
        ('password="Abcdefgh12 tail words"', "password=[REDACTED]"),
        (r'password="Abcdefgh12\"tail" next', "password=[REDACTED] next"),
        ("password: `P@ssw0rd!2024` (staging)", "password: [REDACTED] (staging)"),
        ('password="P@ssw0rd!2024', "password=[REDACTED]"),
        # JSON and dict keys carry a quote between the label and the separator
        (
            '{"password": "P@ssw0rd!2024", "user": "bob"}',
            '{"password": [REDACTED], "user": "bob"}',
        ),
        ("{'api_key': 'fakefake1234'}", "{'api_key': [REDACTED]}"),
        ('{"token":"fakefake1234","user":"bob"}', '{"token":[REDACTED],"user":"bob"}'),
    ],
)
def test_labelled_secret_is_redacted_whole(text, expected):
    assert redact_secrets(text) == expected
    assert redact_secrets(expected) == expected
    assert may_contain_secrets(text) is True


_GITHUB_PAT = "ghp_" + _BODY[:36]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            f'{{"password":"P@ssw0rd!2024","next":"{_GITHUB_PAT}"}}',
            '{"password":[REDACTED],"next":"[GITHUB_PAT_REDACTED]"}',
        ),
        (
            f"password=P@ssw0rd!2024&next={_GITHUB_PAT}",
            "password=[REDACTED]&next=[GITHUB_PAT_REDACTED]",
        ),
        (
            f"password=P@ssw0rd!2024;next={_GITHUB_PAT}",
            "password=[REDACTED];next=[GITHUB_PAT_REDACTED]",
        ),
        (
            "password=P@ssw0rd!2024;url=db://admin:s3cr3t@host",
            "password=[REDACTED];url=db://admin:[REDACTED]@host",
        ),
        ('{"password":"Pa(ssw0rd12","next":["x"]}', '{"password":[REDACTED],"next":["x"]}'),
        ("password=Pa(ssw0rd12;next=(x)", "password=[REDACTED];next=(x)"),
        (
            '{"url":"https://example.com","password":"P@ssw0rd!2024"}',
            '{"url":"https://example.com","password":[REDACTED]}',
        ),
        (
            '{"url":"https://localhost:8080","password":"P@ssw0rd!2024"}',
            '{"url":"https://localhost:8080","password":[REDACTED]}',
        ),
        ("password=P@ssw0rd!2024|db://admin:s3cr3t@host/app", "password=[REDACTED]"),
        ("https://token:P@ssw0rd!2024@host/app", "https://token:[REDACTED]"),
        # A provider token inside a longer value
        (f"password: P@ss!{_GITHUB_PAT}", "password: [REDACTED]"),
        (f"password: {_GITHUB_PAT}!tail9", "password: [REDACTED]"),
    ],
)
def test_neighbouring_text_does_not_shield_a_secret(text, expected):
    assert redact_secrets(text) == expected
    assert redact_secrets(expected) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("connect(token=fakefake1234)", "connect(token=[REDACTED])"),
        ("password=fakefake1234&user=bob", "password=[REDACTED]&user=bob"),
        ("Password=fakefake1234;Database=y", "Password=[REDACTED];Database=y"),
        ("(password: fakefake1234), then", "(password: [REDACTED]), then"),
        ("password: fakefake1234, user: bob", "password: [REDACTED], user: bob"),
        ('password = os.environ["DB_PASSWORD"]', 'password = [REDACTED]["DB_PASSWORD"]'),
        ("db://admin:s3cr3t@host/app", "db://admin:[REDACTED]@host/app"),
        (
            "clone https://x-access-token:fakefake1234@github.com/org/repo",
            "clone https://x-access-token:[REDACTED]@github.com/org/repo",
        ),
        (
            f"clone https://x-access-token:{_GITHUB_PAT}@github.com/org/repo",
            "clone https://x-access-token:[REDACTED]@github.com/org/repo",
        ),
    ],
)
def test_text_around_a_labelled_secret_is_kept(text, expected):
    assert redact_secrets(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "the token: see the docs",
        "the token: what?! no",
        "secret: shouldn't be logged",
        "token: (optional)",
        "token: (RFC-7519)",
        "password: **required**",
        "password: str",
        "password: str | None = None",
        "token: str|None=None",
        "password: list[str]",
        "token = f(user1)",
        "if token==user.token&&ok:",
        '"password": {"type": "string"}',
        '{"token": "v1", "next": "v2"}',
        # References to a secret, not the secret
        "password=$DB_PASSWORD",
        "password=${DB_PASSWORD}",
        'password="$DB_PASSWORD"',
        'token="$(openssl rand -hex 16)"',
        "password: ${{secrets.DB_PASSWORD}}",
        "password={password!r}",
        "password: %(password)s",
        "token: <your-token>",
        "private_key: ~/.ssh/id_ed25519",
        "api_key: https://example.com/v1/keys",
        # Slugs that contain a token prefix
        "sk-learn-compatible-estimators",
        "task-proj-rename-the-billing-module",
        "risk-admin-dashboard-access-review",
        "disk-service-account-cleanup-notes",
        "highs_and_lows_over_the_last_thirty_days_report",
    ],
)
def test_ordinary_text_is_unchanged(text):
    assert redact_secrets(text) == text
