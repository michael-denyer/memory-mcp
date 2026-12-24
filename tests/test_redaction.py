"""Tests for the secret shapes that redaction must catch and the ordinary text it must keep."""

import tracemalloc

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
    # A JWT can contain the prefix of another provider's token
    ("ghs_7654321_" + _JWT + "-sk-" + _BODY[:48] + "-x", "[GITHUB_APP_TOKEN_REDACTED]"),
    ("ghs_1111111_" + _JWT + "-ghp_" + _BODY[:36] + "-x", "[GITHUB_APP_TOKEN_REDACTED]"),
    ("ghu_" + _BODY[:36], "[GITHUB_APP_TOKEN_REDACTED]"),
    ("ghr_" + _BODY[:76], "[GITHUB_APP_TOKEN_REDACTED]"),
]


# "wrong" and "enter" are also words in error messages
_SEED_PHRASE = "legal wrong thank year wave sausage worth useful enter winner thank yellow"


@pytest.mark.parametrize(("token", "marker"), TOKENS, ids=[token[:9] for token, _ in TOKENS])
def test_bare_token_is_replaced_by_its_marker(token, marker):
    assert redact_secrets(token) == marker
    assert redact_secrets(f"Deploy with {token}. Then rotate it.") == (
        f"Deploy with {marker}. Then rotate it."
    )
    assert may_contain_secrets(token) is True


@pytest.mark.parametrize("before", ["\x1b[32m", r"key is\n", "key%3D"], ids=repr)
@pytest.mark.parametrize(("token", "marker"), TOKENS, ids=[token[:9] for token, _ in TOKENS])
def test_token_is_found_after_an_escape_sequence(before, token, marker):
    assert redact_secrets(before + token) == before + marker
    assert may_contain_secrets(before + token) is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A symbol inside the first eight characters
        ("password: P@ssw0rd!2024", "password: [REDACTED]"),
        ("password: P@ssword!", "password: [REDACTED]"),
        ("password: $ecret!Pass9", "password: [REDACTED]"),
        ("password: Pa(ss)w0rd12", "password: [REDACTED]"),
        ("password: P@ss&w0rd,20;24", "password: [REDACTED]"),
        ("password: $ecret;Pass9!", "password: [REDACTED]"),
        ("password: =P@ssw0rd!2024", "password: [REDACTED]"),
        (
            "password is set\npassword=P@ssw0rd!2024\nnext",
            "password is set\npassword=[REDACTED]\nnext",
        ),
        # A symbol after the first eight characters
        ("password: Abcdefgh12!tail@more", "password: [REDACTED]"),
        ("password: Abcdefgh12&tail", "password: [REDACTED]"),
        ("password: Passw0rd()!xyz99", "password: [REDACTED]"),
        # A bracket that never closes is not a call
        ("password: Pa(ssw0rd12, user: bob", "password: [REDACTED], user: bob"),
        ("{password: Pa(ssw0rd12, user: bob}", "{password: [REDACTED], user: bob}"),
        ("password: S3cret[9kLm, user: bob", "password: [REDACTED], user: bob"),
        ("password: Pa(ssw0rd12, user: bob,\n", "password: [REDACTED], user: bob,\n"),
        ("password=Pa(ssw0rd12, user=bob,\nx=1", "password=[REDACTED], user=bob,\nx=1"),
        ("(password: Pa(ssw0rd12, user: bob,\nx: 1)", "(password: [REDACTED], user: bob,\nx: 1)"),
        ("Passphrase: Falcon_Castle47. Next", "Passphrase: [REDACTED] Next"),
        # A capital letter after closing punctuation does not start a field name
        ("password: A0000)A0 user: bob", "password: [REDACTED] user: bob"),
        ("password: A0000)A0 User: bob", "password: [REDACTED] User: bob"),
        ("password: Tom&Jerry99 User: bob", "password: [REDACTED] User: bob"),
        # A value stops at the next label, so the secret after it is caught too
        ("token=ab$-password: fakefake1234", "token=ab$-password: [REDACTED]"),
        # A label word inside a value does not cut it
        ("password: MySuperSecret= used", "password: [REDACTED] used"),
        # Nor does punctuation that also closes a Markdown label
        ("password: P@ssw0rd,tail*:more", "password: [REDACTED]"),
        # Quoted values run to the closing quote
        ("password='P@ssw0rd!2024'", "password=[REDACTED]"),
        ('password="Abcdefgh12 tail words"', "password=[REDACTED]"),
        (r'password="Abcdefgh12\"tail" next', "password=[REDACTED] next"),
        ("password: `P@ssw0rd!2024` (staging)", "password: [REDACTED] (staging)"),
        ('password="P@ssw0rd!2024', "password=[REDACTED]"),
        # A label word at the end of a quoted value does not hide its closing quote
        ('password="P@ss9token:"', "password=[REDACTED]"),
        ('password="P@ss9token="', "password=[REDACTED]"),
        ('password="P@ss9token=>"', "password=[REDACTED]"),
        ("password='P@ss9secret_:' for the dev box", "password=[REDACTED] for the dev box"),
        ('{"password": "P@ss9token:", "a": 1}', '{"password": [REDACTED], "a": 1}'),
        ("run('password=P@ss9token=>')", "run('password=[REDACTED]')"),
        ("password: P@ss9wordtoken=>'x", "password: [REDACTED]"),
        # JSON and dict keys carry a quote between the label and the separator
        (
            '{"password": "P@ssw0rd!2024", "user": "bob"}',
            '{"password": [REDACTED], "user": "bob"}',
        ),
        ("{'api_key': 'fakefake1234'}", "{'api_key': [REDACTED]}"),
        ('{"token":"fakefake1234","user":"bob"}', '{"token":[REDACTED],"user":"bob"}'),
        ('{"password": "P@ss word 2024!"}', '{"password": [REDACTED]}'),
        ('"password": P@ssw0rd!2024', '"password": [REDACTED]'),
        ("'api_key': fakefake1234", "'api_key': [REDACTED]"),
        ('{"token": 1234567890}', '{"token": [REDACTED]}'),
        (
            r"{\"password\": \"P@ssw0rd!2024\", \"user\": \"bob\"}",
            r"{\"password\": [REDACTED], \"user\": \"bob\"}",
        ),
        # Markdown labels, with the colon inside or outside the markup
        ("**Password:** fakefake1234", "**Password:** [REDACTED]"),
        ("**Password**: fakefake1234", "**Password**: [REDACTED]"),
        ("__Password:__ fakefake1234", "__Password:__ [REDACTED]"),
        ("`password`: fakefake1234", "`password`: [REDACTED]"),
        ("`password:` fakefake1234", "`password:` [REDACTED]"),
        ("- **`password`:** P@ssw0rd!2024", "- **`password`:** [REDACTED]"),
        ("**Password:** `P@ssw0rd!2024` (staging)", "**Password:** [REDACTED] (staging)"),
        ('**Password:** "P@ss word 2024!"', "**Password:** [REDACTED]"),
        ("password_: fakefake1234", "password_: [REDACTED]"),
        # Go
        ("password := fakefake1234", "password := [REDACTED]"),
        ('password := "fakefake1234"', "password := [REDACTED]"),
        ("password := `P@ss word 2024!`", "password := [REDACTED]"),
        ('password:="P@ssw0rd!2024"', "password:=[REDACTED]"),
        ('password := []byte("fakefake1234")', "password := [REDACTED]"),
        ("password:==P@ssw0rd!2024", "password:[REDACTED]"),
        # Ruby and PHP
        ("password => 'fakefake1234'", "password => [REDACTED]"),
        ("password => P@ssw0rd!2024", "password => [REDACTED]"),
        ("password => Pa(ss)w0rd12", "password => [REDACTED]"),
        ("password => S3cret[9!kLm$2", "password => [REDACTED]"),
        ("password := Tr0ub4dor(&3xyz!", "password := [REDACTED]"),
        # A bracket that never closes is not a call
        ("__Password__: Tr0ub4dor(3xyz", "__Password__: [REDACTED]"),
        ("- _Password_: Tr0ub4dor(3xyz)", "- _Password_: [REDACTED]"),
        ("__Password__ = S3cret99[kLm2]", "__Password__ = [REDACTED]"),
        ("password_: S3cret99[kLm2", "password_: [REDACTED]"),
        ("password := Tr0ub4dor(3xyz", "password := [REDACTED]"),
        ("['password' => 'fakefake1234']", "['password' => [REDACTED]]"),
        ("'password' => 'fakefakefake'", "'password' => [REDACTED]"),
        ('{:password=>"fakefake1234"}', "{:password=>[REDACTED]}"),
        ("`password` => 'fakefake1234'", "`password` => [REDACTED]"),
        ("`password` := fakefake1234", "`password` := [REDACTED]"),
        # With no space after it, the end of the operator counts towards the eight characters
        ("'password'=>'S3cret!'", "'password'=[REDACTED]'"),
        ("password=>'abc123'", "password=[REDACTED]'"),
        ("password=>abc1234", "password=[REDACTED]"),
        ("password=>~/Secr3t!x", "password=[REDACTED]"),
        ("password=>Pa55(word)", "password=[REDACTED]"),
        ('password:="abc123"', 'password:[REDACTED]"'),
        ("password:=abc1234", "password:[REDACTED]"),
        ("password:=1,000,000", "password:[REDACTED]"),
        # Key, passphrase and pwd labels, as in Django and AWS settings
        ("SECRET_KEY=fakefake1234", "SECRET_KEY=[REDACTED]"),
        ("SECRET_KEY = 'django-insecure-fake1234'", "SECRET_KEY = [REDACTED]"),
        ("SECRET_KEY = 'fakefakefake'", "SECRET_KEY = [REDACTED]"),
        ("secret_key: P@ssw0rd!2024", "secret_key: [REDACTED]"),
        ("AWS_SECRET_ACCESS_KEY=fake/fake+1234", "AWS_SECRET_ACCESS_KEY=[REDACTED]"),
        ("aws_secret_access_key = fakefake1234", "aws_secret_access_key = [REDACTED]"),
        ("export AWS_SECRET_ACCESS_KEY='fakefake1234'", "export AWS_SECRET_ACCESS_KEY=[REDACTED]"),
        ('{"secretAccessKey": "fakefake1234"}', '{"secretAccessKey": [REDACTED]}'),
        ("Secret Access Key: fakefake1234", "Secret Access Key: [REDACTED]"),
        ("access_key: 'fakefake1234'", "access_key: [REDACTED]"),
        ("SharedAccessKey=fakefake1234;x=1", "SharedAccessKey=[REDACTED];x=1"),
        ("API Key: fakefake1234", "API Key: [REDACTED]"),
        ("**API Key:** fakefake1234", "**API Key:** [REDACTED]"),
        ("**Secret Key**: `fakefake1234`", "**Secret Key**: [REDACTED]"),
        ("__Access_Key__: fakefake1234", "__Access_Key__: [REDACTED]"),
        ("Private Key: fakefake1234", "Private Key: [REDACTED]"),
        ("Passphrase: P@ssw0rd!2024", "Passphrase: [REDACTED]"),
        ("Passphrase: @Fakefake123", "Passphrase: [REDACTED]"),
        ("passcode = 'fakefake1234'", "passcode = [REDACTED]"),
        ("passphrase: fake.123.fake", "passphrase: [REDACTED]"),
        ("passcode = 123_456_789", "passcode = [REDACTED]"),
        # A value that ends in a label word
        ("Passwords: Winter2024Password", "Passwords: [REDACTED]"),
        ("passcode: fake2024_key", "passcode: [REDACTED]"),
        ("Passwords: summer24Secret", "Passwords: [REDACTED]"),
        # A value that starts as a type or an algorithm does
        ("Passphrase: Tiger<3cats>2024!", "Passphrase: [REDACTED]"),
        ("Passphrase: Bcrypt2024", "Passphrase: [REDACTED]"),
        # A value on the next line
        ("AWS_SECRET_ACCESS_KEY=\nfakefake1234", "AWS_SECRET_ACCESS_KEY=\n[REDACTED]"),
        ("SECRET_KEY=\nZmFrZWZha2UxMjM0NTY=", "SECRET_KEY=\n[REDACTED]"),
        ("SECRET_KEY=\nfAk3=fake!1234", "SECRET_KEY=\n[REDACTED]"),
        ("API key:\nfakeid.fakeid:fakefake1234", "API key:\n[REDACTED]"),
        # A seed phrase may have any word in it
        (f"Passphrase: '{_SEED_PHRASE}'", "Passphrase: [REDACTED]"),
        ("| Password | fake22Password |", "| Password | [REDACTED] |"),
        ("password: 'correct horse secret battery'", "password: [REDACTED]"),
        ("secret_key:\n  fakefake1234", "secret_key:\n  [REDACTED]"),
        ("SECRET_KEY =\n    'fakefake1234'", "SECRET_KEY =\n    [REDACTED]"),
        ("\u017fecret: fakefake1234", "\u017fecret: [REDACTED]"),
        ("ENCRYPTION_KEY=fakefake1234", "ENCRYPTION_KEY=[REDACTED]"),
        ("Passwords: P@ssw0rd!2024", "Passwords: [REDACTED]"),
        ('secret_key := "fakefake1234"', "secret_key := [REDACTED]"),
        ("'secret_key' => 'fakefake1234'", "'secret_key' => [REDACTED]"),
        ("SECRET_KEY=fake_secret_12", "SECRET_KEY=[REDACTED]"),
        ("Uid=sa;Pwd=P@ssw0rd!2024;Encrypt=yes", "Uid=sa;Pwd=[REDACTED];Encrypt=yes"),
        ("db_pwd = 'fakefake1234'", "db_pwd = [REDACTED]"),
        ("https://example.com/j/1?pwd=fakefake1234", "https://example.com/j/1?pwd=[REDACTED]"),
        # A Django key can contain "&", ")" and "=", which end a value elsewhere
        ("SECRET_KEY=fake1&ab=cd)ef=#(gh)", "SECRET_KEY=[REDACTED]"),
        ("SECRET_KEY==fake1^(ab*)cd", "SECRET_KEY=[REDACTED]"),
        ("  SECRET_KEY: fake1&ab=cd)ef=#(gh)", "  SECRET_KEY: [REDACTED]"),
        ("  - SECRET_KEY=fake1&ab=cd)ef", "  - SECRET_KEY=[REDACTED]"),
        ("export DB_PASSWORD=fake1&ab=cd)ef", "export DB_PASSWORD=[REDACTED]"),
        ("SECRET_KEY=fake1&ab=cd)ef\r\nDEBUG=1\r\n", "SECRET_KEY=[REDACTED]\r\nDEBUG=1\r\n"),
        # A quoted passphrase of plain words
        ("'password' => 'correct horse battery staple'", "'password' => [REDACTED]"),
        ('Passphrase: "correct horse battery staple"', "Passphrase: [REDACTED]"),
        # A type between the label and the value, as in Python, TypeScript, Rust and Go
        ("password: str = 'fakefake1234'", "password: str = [REDACTED]"),
        ('SECRET_KEY: str | None = "fakefake1234"', "SECRET_KEY: str | None = [REDACTED]"),
        ('password: Optional[str] = "P@ssw0rd!"', "password: Optional[str] = [REDACTED]"),
        ('const apiKey: string = "fakefake1234";', "const apiKey: string = [REDACTED];"),
        ('const TOKEN: &str = "fakefake1234";', "const TOKEN: &str = [REDACTED];"),
        ('const TOKEN: &\'static str = "fakefake1234";', "const TOKEN: &'static str = [REDACTED];"),
        ('var password string = "fakefake1234"', "var password string = [REDACTED]"),
        # Subscripts, and the output of print_r
        ("$config['api_key'] = 'fakefake1234';", "$config['api_key'] = [REDACTED];"),
        ('os.environ["SECRET_KEY"] = "fakefake1234"', 'os.environ["SECRET_KEY"] = [REDACTED]'),
        ("config[:password] = 'P@ssw0rd!2024'", "config[:password] = [REDACTED]"),
        ("    [password] => fakefake1234", "    [password] => [REDACTED]"),
        ("    [secret_key] => P@ssw0rd!2024", "    [secret_key] => [REDACTED]"),
        # A name and a value as two arguments
        ("define('password', 'Fak3P@ssw0rd!');", "define('password', [REDACTED]);"),
        ('define( "SECRET_KEY", "fakefake1234" );', 'define( "SECRET_KEY", [REDACTED] );'),
        ('os.Setenv("DB_PASSWORD", "fakefake1234")', 'os.Setenv("DB_PASSWORD", [REDACTED])'),
        # Table cells
        ("| **Password:** | Fak3P@ssw0rd! |", "| **Password:** | [REDACTED] |"),
        ("| password | fakefake1234 |", "| password | [REDACTED] |"),
        ("| password | Fake1{[}$Fake1 |", "| password | [REDACTED] |"),
        ("| password | fakefake1234 |\r\n| x |", "| password | [REDACTED] |\r\n| x |"),
        ("| bob | API key | `fakefake1234` | x |", "| bob | API key | [REDACTED] | x |"),
        # A name and a value as two fields, as in Kubernetes, ECS and Terraform
        ("- name: SECRET_KEY\n  value: fakefake1234", "- name: SECRET_KEY\n  value: [REDACTED]"),
        (
            "- name: 'DB_PASSWORD'\r\n  value: 'P@ss word 2024!'\r\n",
            "- name: 'DB_PASSWORD'\r\n  value: [REDACTED]\r\n",
        ),
        (
            '{"name": "SECRET_KEY", "value": "fakefake1234"}',
            '{"name": "SECRET_KEY", "value": [REDACTED]}',
        ),
        (
            '{\n  "Name": "DB_PWD",\n  "Value": "P@ssw0rd!2024"\n}',
            '{\n  "Name": "DB_PWD",\n  "Value": [REDACTED]\n}',
        ),
        (
            r"{\"name\":\"api_key\",\"value\":\"fakefake1234\"}",
            r"{\"name\":\"api_key\",\"value\":[REDACTED]}",
        ),
        (
            'name  = "auth.password"\n  value = "fakefake1234"',
            'name  = "auth.password"\n  value = [REDACTED]',
        ),
        ("{key: token, value: 'fakefakefake'}", "{key: token, value: [REDACTED]}"),
        # No separator, as in a sentence, a .netrc file, SQL or a command line
        ("The password is fakefake1234.", "The password is [REDACTED]."),
        ("the password was 'P@ssw0rd!2024'", "the password was '[REDACTED]'"),
        ("password is Winter-2024", "password is [REDACTED]"),
        ("The API key is `fakefake1234`", "The API key is `[REDACTED]`"),
        ("clientSecret is fakefake1234", "clientSecret is [REDACTED]"),
        (
            "secret access key is fakeFAKEfake/FAKE+fakeFAKEfakeFAKEfa1234",
            "secret access key is [REDACTED]",
        ),
        (
            "the encryption key is fakeFAKE/12+fakeFAKE/12+fakeFAKE/12+fakeFAK=",
            "the encryption key is [REDACTED]",
        ),
        ("The bot token is 123456789:AAfake_fakeFAKEfakeFAKE", "The bot token is [REDACTED]"),
        ("API key is Winter2024#", "API key is [REDACTED]"),
        ("password is -Xk9fake1234", "password is [REDACTED]"),
        ("password is ?Fake1234", "password is [REDACTED]"),
        ("mysql --password '-Xk9fake1234'", "mysql --password '[REDACTED]'"),
        ("gh login --github-token fakefake1234", "gh login --github-token [REDACTED]"),
        ("-H 'Authorization: Token fakefake1234'", "-H 'Authorization: Token [REDACTED]'"),
        ("mysql --password ZmFrZWZha2Ux= -u bob", "mysql --password [REDACTED] -u bob"),
        ("password is $ecret.Word99", "password is [REDACTED]"),
        ("password is fakefake1234 = done", "password is [REDACTED] = done"),
        (
            "aws configure set aws_secret_access_key fakeFAKE/12+fakeFAKE/12+fakeFAKE/12+fake",
            "aws configure set aws_secret_access_key [REDACTED]",
        ),
        ("API key fake0123fake4567fake89abfakefake", "API key [REDACTED]"),
        (
            "aws configure set aws_secret_access_key fakeFAKEfake/FAKE+fakeFAKEfake/FAKE1fake",
            "aws configure set aws_secret_access_key [REDACTED]",
        ),
        ('{"authorization": "token fakefake1234"}', '{"authorization": "token [REDACTED]"}'),
        (
            'headers["Authorization"] = "token fakefake1234"',
            'headers["Authorization"] = "token [REDACTED]"',
        ),
        (
            "The token is eyJfakefake.eyJfakefake1234._fakeFAKE1234",
            "The token is [REDACTED]",
        ),
        ("password is Fake!pass$aa", "password is [REDACTED]"),
        ("password fakefake1234", "password [REDACTED]"),
        (
            "machine db1 login bob password fake1234fake",
            "machine db1 login bob password [REDACTED]",
        ),
        ("CREATE USER bob PASSWORD 'fakefake1234';", "CREATE USER bob PASSWORD '[REDACTED]';"),
        ("mysql --password fakefake1234", "mysql --password [REDACTED]"),
        ('login --db-password "P@ssw0rd!2024"', 'login --db-password "[REDACTED]"'),
        ("Connect-Db -Password fakefake1234", "Connect-Db -Password [REDACTED]"),
        # XML elements
        ("<password>fakefake1234</password>", "<password>[REDACTED]</password>"),
        ("<client-secret>Fak3P@ss</client-secret>", "<client-secret>[REDACTED]</client-secret>"),
        ("<password>$ecret.Word99</password>", "<password>[REDACTED]</password>"),
        ("<password>@Fake.1234@</password>", "<password>[REDACTED]</password>"),
        ("<password>#{fake}1234</password>", "<password>[REDACTED]</password>"),
        ("<password>/fake/FAKE1234</password>", "<password>[REDACTED]</password>"),
        (
            "<db:Password a='b'>Tom&amp;Jerry99</db:Password>",
            "<db:Password a='b'>[REDACTED]</db:Password>",
        ),
        ("<dbPwd>P@ssw0rd!2024</dbPwd>", "<dbPwd>[REDACTED]</dbPwd>"),
        ("<apiKey>Falcon_Castle47</apiKey>", "<apiKey>[REDACTED]</apiKey>"),
        ("<password>Abcdefgh12 tail words</password>", "<password>[REDACTED]</password>"),
        ("<password>\n  fakefake1234\n</password>", "<password>\n  [REDACTED]\n</password>"),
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
        (
            "password=P@ssw0rd!2024|db://admin:s3cr3t@host/app",
            "password=[REDACTED]|db://admin:[REDACTED]@host/app",
        ),
        (
            "password=P@ssw0rd!2024,user:[REDACTED]@host",
            "password=[REDACTED],user:[REDACTED]@host",
        ),
        ("https://token:P@ssw0rd!2024@host/app", "https://token:[REDACTED]"),
        # A provider token inside a longer value
        (f"password: P@ss!{_GITHUB_PAT}", "password: [REDACTED]"),
        (f"password: {_GITHUB_PAT}!tail9", "password: [REDACTED]"),
        (
            f"{_GITHUB_PAT.replace('ghp', 'ghs')}.client_secret=fakefake1234",
            "[GITHUB_APP_TOKEN_REDACTED].client_secret=[REDACTED]",
        ),
        # An unbalanced quote must not take the opening quote of the next value
        (
            'password="Fake1234 api_key="fakefake1234"',
            "password=[REDACTED] api_key=[REDACTED]",
        ),
        (
            r"password='C:\Users\svc1\' token='fakefake1234'",
            "password=[REDACTED]' token=[REDACTED]",
        ),
        (
            'secret: "abc12345, password: "fakefake1234"',
            "secret: [REDACTED], password: [REDACTED]",
        ),
        # A value must not take the word that introduces a bearer token
        (
            "token=fakefake1234|Bearer fakefakefakefakefakefake",
            "token=[REDACTED]|Bearer [REDACTED]",
        ),
        (
            r"client_secret=fakefake1234\nBearer fakefakefakefakefakefake",
            r"client_secret=[REDACTED]\nBearer [REDACTED]",
        ),
        (
            r'password="Fake1234\api_key="fakefake1234"',
            "password=[REDACTED]api_key=[REDACTED]",
        ),
        (
            """password="Fake1234!, api_key":'fakefake1234'""",
            'password=[REDACTED], api_key":[REDACTED]',
        ),
        # A label whose value starts with another label, as in nested YAML or an empty .env value
        (
            "secret:\n  client_secret: fakefake1234\n  user: bob",
            "secret:\n  [REDACTED]secret: [REDACTED]\n  user: bob",
        ),
        ("secret:\n  password: P@ssw0rd!2024", "secret:\n  password: [REDACTED]"),
        ('secret:\n  password: "P@ss word 2024!"', "secret:\n  password: [REDACTED]"),
        ("TOKEN=\nPASSWORD = fakefake1234", "TOKEN=\nPASSWORD = [REDACTED]"),
        (
            "token=fakefake1234-password: fakefake5678",
            "token=[REDACTED]password: [REDACTED]",
        ),
        (
            "token=fakefake1234Bearer fakefakefakefakefakefake",
            "token=[REDACTED]Bearer [REDACTED]",
        ),
        # A second labelled value with no whitespace in front of it
        (
            'token=fakefake1234>secret="fakefake5678"',
            "token=[REDACTED]secret=[REDACTED]",
        ),
        (
            "password=P@ssw0rd!2024*token='fakefake5678'",
            "password=[REDACTED]token=[REDACTED]",
        ),
        (
            "token=fakefake1234<br>Bearer fakefakefakefakefakefake",
            "token=[REDACTED]Bearer [REDACTED]",
        ),
        # Two secrets on one line, with a Markdown, Go, Ruby or PHP label on the second
        (
            "**Password:** fakefake1234 **Token:** fakefake5678",
            "**Password:** [REDACTED] **Token:** [REDACTED]",
        ),
        (
            "`password`: fakefake1234, `token`: fakefake5678",
            "`password`: [REDACTED], `token`: [REDACTED]",
        ),
        (
            "password=fakefake1234<br>**Token**: fakefake5678",
            "password=[REDACTED]Token**: [REDACTED]",
        ),
        (
            "password=fakefake1234<br>**Token:** fakefake5678",
            "password=[REDACTED]Token:** [REDACTED]",
        ),
        # A short value that touches the next label
        ("password=S3cret!**Token:** fakefake5678", "password=[REDACTED]Token:** [REDACTED]"),
        ("password:S3cret!`token`: fakefake5678", "password:[REDACTED]token`: [REDACTED]"),
        (
            'password := "fakefake1234"; token := "fakefake5678"',
            "password := [REDACTED]; token := [REDACTED]",
        ),
        (
            "password=P@ssw0rd!2024;token := fakefake5678",
            "password=[REDACTED];token := [REDACTED]",
        ),
        (
            "['password'=>'fakefake1234','token'=>'fakefake5678']",
            "['password'=>[REDACTED],'token'=>[REDACTED]]",
        ),
        (
            'password => "Fake1234 token => "fakefake1234"',
            "password => [REDACTED] token => [REDACTED]",
        ),
        (
            'password := "Fake1234 token := "fakefake1234"',
            "password := [REDACTED] token := [REDACTED]",
        ),
        (
            'password="Fake1234 **token:** "fakefake1234"',
            "password=[REDACTED] **token:** [REDACTED]",
        ),
        # Two secrets, where one or both labels end in "key"
        (
            "aws_access_key='fakefake1234', aws_secret_access_key='fakefake5678'",
            "aws_access_key=[REDACTED], aws_secret_access_key=[REDACTED]",
        ),
        (
            "**API Key:** fakefake1234 **Secret Key:** fakefake5678",
            "**API Key:** [REDACTED] **Secret Key:** [REDACTED]",
        ),
        ("secret:\n  secret_key: fakefake1234", "secret:\n  secret_key: [REDACTED]"),
        (
            'password="Fake1234 secret_key="fakefake1234"',
            "password=[REDACTED] secret_key=[REDACTED]",
        ),
        ("password=S3c!secret_key: fakefake5678", "password=[REDACTED]secret_key: [REDACTED]"),
        (
            "| Password | fakefake1234 | Token | fakefake5678 |",
            "| Password | [REDACTED] | Token | [REDACTED] |",
        ),
        (
            '[{"name":"A_TOKEN","value":"fakefake1234"},{"name":"B_KEY","value":"token=fakefake5678"}]',
            '[{"name":"A_TOKEN","value":[REDACTED]},{"name":"B_KEY","value":"token=[REDACTED]"}]',
        ),
        (
            "- name: TOKEN\n  value: fakefake1234\n- name: PASSWORD\n  value: fakefake5678",
            "- name: TOKEN\n  value: [REDACTED]\n- name: PASSWORD\n  value: [REDACTED]",
        ),
        # Two secrets with no separator before one or both
        (
            "password is fakefake1234 and token is fakefake5678",
            "password is [REDACTED] and token is [REDACTED]",
        ),
        (
            "--password fakefake1234 --token fakefake5678",
            "--password [REDACTED] --token [REDACTED]",
        ),
        (
            "password is fakefake1234, token: fakefake5678",
            "password is [REDACTED], token: [REDACTED]",
        ),
        (
            "<token>fakefake1234</token><password>fakefake5678</password>",
            "<token>[REDACTED]</token><password>[REDACTED]</password>",
        ),
        ("<secret>token=fakefake1234</secret>", "<secret>token=[REDACTED]</secret>"),
        # A quoted password inside another quoted value
        (
            '{"name":"DB_PASSWORD","value":"Server=db1;Pwd="fakefake1234";"}',
            '{"name":"DB_PASSWORD","value":[REDACTED];Pwd=[REDACTED];"}',
        ),
        (
            "password='Server=db1;DB_PWD='P@ssw0rd!2024';'",
            "password=[REDACTED];DB_PWD=[REDACTED];'",
        ),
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
        *(
            (
                f"clone https://x-access-token:{password}@github.com/org/repo",
                "clone https://x-access-token:[REDACTED]@github.com/org/repo",
            )
            for password in (_GITHUB_PAT, "$GITHUB_TOKEN", "${GITHUB_TOKEN}", "{token}", "<token>")
        ),
        (
            "Password=fakefake1234;Initial Catalog=Sales",
            "Password=[REDACTED];Initial Catalog=Sales",
        ),
        ("Password=fakefake1234;User id=sa", "Password=[REDACTED];User id=sa"),
        (
            "password=fakefake1234;spring.datasource.url=jdbc:db://host/app",
            "password=[REDACTED];spring.datasource.url=jdbc:db://host/app",
        ),
        ("api_key=fakefake1234|status=200|user=bob", "api_key=[REDACTED]|status=200|user=bob"),
        (r"password=fakefake1234\nuser=bob", r"password=[REDACTED]\nuser=bob"),
        ("<td>token=fakefake1234</td><td>ok</td>", "<td>token=[REDACTED]</td><td>ok</td>"),
        ("token: EventLoopToken = x", "token: [REDACTED] = x"),
        # A field name of several words
        ("Password=fakefake1234;SSL Mode=Require", "Password=[REDACTED];SSL Mode=Require"),
        ("Password=fakefake1234;Min pool size=5", "Password=[REDACTED];Min pool size=5"),
        (r"password: fakefake1234\nUser name: bob", r"password: [REDACTED]\nUser name: bob"),
        ("password: fakefake1234|User name: bob", "password: [REDACTED]|User name: bob"),
        # A query string in capitals
        ("TOKEN=fakefake1234&USER=bob&PORT=5432", "TOKEN=[REDACTED]&USER=bob&PORT=5432"),
        # Table rows with no space around the cells, and an escaped pipe in a cell
        ("|Password|fakefake1234|db.example.com|", "|Password|[REDACTED]|db.example.com|"),
        ("| Password |fakefake1234|bob|", "| Password |[REDACTED]|bob|"),
        (r"| Password | fake\|fake1234 | bob |", "| Password | [REDACTED] | bob |"),
        ("| Password | fakefake1234;user=bob |", "| Password | [REDACTED];user=bob |"),
        ("| Password | <kbd>fakefake1234</kbd> |", "| Password | <kbd>[REDACTED]</kbd> |"),
        ("| API key | `fakeid:fakefake1234` |", "| API key | [REDACTED] |"),
        ("| Password | `Fake1;x:fake` |", "| Password | [REDACTED] |"),
        ("| Password | Fake;x:fake1234 |", "| Password | [REDACTED] |"),
        ("| Password | <b>Fake;x:fake1234</b> |", "| Password | <b>[REDACTED]</b> |"),
        ("|Password|Falcon_Castle47|x|", "|Password|[REDACTED]|x|"),
        # Part of the cell is already redacted
        ("| Password | fakefake1234[GITHUB_PAT_REDACTED] |", "| Password | [REDACTED] |"),
        ('| Secret | s3_token="P@ss w0rd!" | x |', "| Secret | s3_token=[REDACTED] | x |"),
        # Code after a quoted value
        ("c['password'] = 'fakefakefake' if x else y", "c['password'] = [REDACTED] if x else y"),
        # A shell default
        ("SECRET_KEY=${SECRET_KEY:-changeme1}", "SECRET_KEY=${SECRET_KEY:[REDACTED]}"),
        ("PASSWORD=${DJANGO_PASSWORD:-changeme1}", "PASSWORD=${DJANGO_PASSWORD:[REDACTED]}"),
        # The next pair of a name and a value
        (
            "- name: DB_PASSWORD\n  value: fakefake1234\n- name: DB_HOST\n  value: db1.example.com",
            "- name: DB_PASSWORD\n  value: [REDACTED]\n- name: DB_HOST\n  value: db1.example.com",
        ),
        (
            '[{"name":"DB_PASSWORD","value":"fakefake1234"},{"name":"USER","value":"service1"}]',
            '[{"name":"DB_PASSWORD","value":[REDACTED]},{"name":"USER","value":"service1"}]',
        ),
        (
            "{name: TOKEN, value: fakefake1234}, {name: HOST, value: db1.example.com}",
            "{name: TOKEN, value: [REDACTED]}, {name: HOST, value: db1.example.com}",
        ),
        # The rest of a command line or a sentence
        (
            "mysql --password fakefake1234 --host db1.example.com",
            "mysql --password [REDACTED] --host db1.example.com",
        ),
        (
            "The password is fakefake1234, the user is service1",
            "The password is [REDACTED], the user is service1",
        ),
        ("(password fakefake1234).", "(password [REDACTED])."),
        (
            '{"note":"password is fakefake1234","user":"bob"}',
            '{"note":"password is [REDACTED]","user":"bob"}',
        ),
        (r"token is fakefake1234\nNext line", r"token is [REDACTED]\nNext line"),
        ("password fakefake1234,user=bob", "password [REDACTED],user=bob"),
        # The elements around it
        (
            "<user>service1</user><password>fakefake1234</password><url>db1.example.com</url>",
            "<user>service1</user><password>[REDACTED]</password><url>db1.example.com</url>",
        ),
    ],
)
def test_text_around_a_labelled_secret_is_kept(text, expected):
    assert redact_secrets(text) == expected
    assert redact_secrets(expected) == expected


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
        "token = f(user1, g(x))",
        "token = f(user1,\n    x)",
        "password: tuple[int32, str]",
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
        "$password = $this->password;",
        "$token = $request->input('token');",
        "$password = $_POST['password'];",
        "$token = $env:GITHUB_TOKEN",
        "password = $config.password",
        "password=%DB_PASSWORD%",
        '{"client_secret": client_secret,}',
        '{"token": self.token}',
        '{"token": get_token()}',
        "password:=$DB_PASSWORD",
        "TOKEN := $(shell cat token.txt)",
        "'password'=>$password,",
        "'password' => env('DB_PASSWORD'),",
        ":password => ENV.fetch('DB_PASSWORD')",
        "`password` = settings.password",
        # Short words, and the JavaScript arrow
        "secret := foo",
        "token => user",
        "tokens.map(token => token.value)",
        "tokens.filter(token => isExpired(token))",
        # Code that has a digit or a symbol, and references with no quote around them
        "tokens.map(token => token.slice(0, 8))",
        "tokens.map(token => token.split('.')[1])",
        'tokens.map(token => `"${token}"`)',
        "secret => Buffer.from(secret).toString('base64')",
        "secret => s3Client.upload(secret)",
        "password => !password.includes(' ')",
        "'password' => Hash::make($request->password),",
        "'password' => $this->hash($password),",
        ":token => SecureRandom.hex(16),",
        "if (token := get_token()) is not None:",
        "if (token := self._claim.token) is None:",
        "token := generateToken()",
        "secret := hkdf.Extract(sha256.New, seed, salt)",
        "token := &oauth2.Token{}",
        'token = re.sub("([.,!?()])", r" \\1", token)',
        # Numbers, paths and Markdown
        "cost per token: $0.000015",
        "max_token: 1,000,000",
        "token: u64::MAX",
        "Store the token:\n\n![diagram](img.png)",
        "**token**: see the docs",
        "**Token:** see the docs",
        "`token`: see the docs",
        "**Password:** **required**",
        "**Password**: Required. Must be at least 12 characters.",
        "**Token:** Authentication uses OAuth",
        "**Secret:**\nConfigure it in the dashboard.",
        "* **token**: identifier returned by the lexer",
        "- `token`: Optional[str] = None",
        "- `token`: `Optional[str]`",
        "token_: Iterator[Token]",
        "token_: Iterator[Token2]",
        "token_ = parse_token(raw, 2)",
        "token := sign(\n    key2,\n)",
        "password:**required**",
        "the **token**, or `token`, is optional",
        # Names, calls and references after a label that ends in "key"
        "secret_key = settings.secret_key",
        "secret_key = settings.s3_secret_key",
        "SECRET_KEY = config.SECRET_KEY_2",
        "Client(access_key=access_key, secret_key=secret_key)",
        "Client(access_key=s3_access_key, secret_key=s3_secret_key)",
        "access_key: @access_key",
        "passphrase: @passphrase",
        "secret_key: Optional[str] = None",
        'token: str = "client_secret"',
        "password: str = settings.password_2",
        "secret_key = random_alphanumeric(40)",
        "secret_key = key[32:]",
        'SECRET_KEY = os.environ["DJANGO_SECRET_KEY_2"]',
        "SECRET_KEY=$DJANGO_SECRET_KEY",
        "AWS_SECRET_ACCESS_KEY: ${{ secrets.AWS_SECRET_ACCESS_KEY }}",
        "AWS_SECRET_ACCESS_KEY=YOUR_SECRET_ACCESS_KEY",
        "if secret_key == other_key_2:",
        "secret_key=>user2.secret_key",
        "secret_key = k8s_secret_key",
        "secret_key = ed25519_key",
        "new S3({ accessKey: s3AccessKey, secretKey: s3SecretKey })",
        "secretKey: config.s3?.secretKey",
        "secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY!,",
        "secretKey: Uint8Array;",
        "pub secret_key: Option<[u8; 32]>,",
        "token = sign(key2, user,\n    ttl)",
        "token = sign(key2, ttl: 5,\n    x: 1\n)",
        "secretKey: oauth2ClientSecret,",
        # A key with no value, before the next line
        "SECRET_KEY=\nDB_PORT=5432",
        "ENCRYPTION_KEY=\r\nS3_BUCKET=\r\n",
        "SECRET_KEY=\n#DB_PORT2=5432",
        "aws_secret_access_key =\n[profile2]\n",
        "secret_key:\n  s3_bucket: files",
        "[password] => \n    [hostname1] => db1",
        # Algorithms and files
        "Encryption key: AES-256-GCM, rotated every 90 days",
        "Passwords: argon2id with 64 MB of memory",
        "Private key: id_ed25519",
        "Private key: /etc/nginx/ssl/site1.key",
        "Private key: id_ed25519.",
        "Private key: 2048-bit RSA",
        "| password | argon2id | memory 64MB |",
        "|Password|required|db1|",
        "|password|argon2id|64MB|",
        "|API key|${API_KEY_2}|prod|",
        "|token|parse(token2)|x|",
        "| password | nvarchar(255) | no |",
        "cat f | grep token | sha256sum |\n  cut -c1-8",
        # Messages
        '"token": "invalid token please try again"',
        "secret: 'missing webhook signing secret'",
        "$errors['password'] = 'Password is required';",
        "$errors['password'] = 'Password too short';",
        "$errors['password'] = \"Passwords don't match.\";",
        'secret_key = "s3_secret_key"',
        "ACCESS_KEY = 'aws_access_key_id'",
        'access_key: "AWS_ACCESS_KEY_ID"',
        "SECRET_KEY=get_random_v2(50)",
        "secret_key => user2.secret_key",
        "The API key: see the docs",
        "**API Key:** Required. Must be at least 12 characters.",
        "| API Key | Private key |",
        "Passwords: hashed with bcrypt",
        "SECRET_KEY = s3_secret_key",
        '"EncryptionKey": "arn:aws:kms:us-east-1:123456789012:alias/aws/s3"',
        "Get an API Key: <https://example.com/#api-access>",
        "PWD=/home/user1/project_2",
        "pwd = '/home/user1/project_2'",
        "pwd = os.getcwd2()",
        "OLDPWD=fixture_dir_2",
        "password: 'enter the new password here'",
        "password: 'must be at least twelve characters'",
        # Subscripts, arguments and table cells that hold no secret
        "colors[token] = !neutral && level > 9",
        "params[:token] = @token_2",
        "ids[token] = vocab_2[token]",
        "config['password'] = $_POST['password'];",
        'if config["password"] == other["password"]:',
        '"pwd": "required"',
        'params["token"] = "oauth2_token"',
        "[password] => user_2.password",
        "| Secret key | `S3_SECRET_KEY_2` | settings.s3_key |",
        "| token | parse(token2) | x |",
        "| password | required | yes |",
        "define('TEXT_PASSWORD', 'Password');",
        "FIELDS = ('password', 'username')",
        "| password | varchar(255) | no |",
        "| token | string | the session token |",
        "| `API_KEY` | `SERVICE_API_KEYS` |",
        "| token | 2026-01-02 | 12,345,678 |",
        "cat token | sha256sum | cut -c1-8",
        # A name and a value as two fields, with no secret in the value
        "- name: DB_PASSWORD\n  value:\n- name: DB_PORT2\n  value: x",
        "- name: DB_PASSWORD\n  value: $(DB_PASSWORD_2)",
        "- name: DB_PASSWORD\n  valueFrom:\n    secretKeyRef: {name: db1-secret, key: password}",
        '- name: API_KEY\n  value: "{{ .Values.apiKey2 }}"',
        'name = "db_password"\n  value = var.db_password_2',
        '{"name": "max_token", "value": 12345678}',
        '{"name": "cost_per_token", "value": 0.000015}',
        "check(token, value=parse(token2))",
        "def set(token, value: Optional[int32] = None):",
        # Descriptions, names and versions after a label with no separator
        "The password is required",
        "The token is base64-encoded",
        "The token is base64url.",
        "password 12-character minimum",
        "The password is SHA256-hashed.",
        "password PBKDF2-SHA256",
        "The private key is secp256k1",
        "password v1.2.3-beta4",
        "access token OAuth2.0",
        "POST /token HTTP/1.1",
        "The password is user_id2.",
        "The secret is prod-db-2",
        "The token is ERC-1155",
        "token gpt-4o-mini",
        "tiktoken cl100k_base",
        "tiktoken is gpt2compatible",
        "the token OAuth2AccessTokenResponseHttpMessageConverter",
        "the deliberate password `__FROM_STEP_2__`",
        "func parse(token *oauth2.Token) error {",
        "/* secret com.example.s3.synthetic#GetMultipartUploadHeaderOutput */",
        "password user=service1",
        "send the password bob2@example.com asked for",
        "reset password bob2@example.com",
        "curl --token $TOKEN_2",
        "Connect-Db -Password $Password2",
        "mysql --password -h10.0.0.1 -u bob",
        "login --password --retry3times",
        "passphrase =settings2.passphrase",
        "if (password !=client2.password) {",
        "return password ==client2.password",
        "password &&client2.password",
        "password ?client2.password : null",
        "password +=chunk2.text",
        "SecretKey aes256Key = keyGen.generateKey();",
        "Token nextToken2 = lexer.next();",
        "Password password2 = readPassword();",
        "func Sign(privateKey Ed25519PrivateKey, msg []byte) error {",
        'secret "default-token-x7k2p" not found',
        "kubectl get secret payments-prod-db-credentials-2024-01-15-abcdef12",
        "per-token GPT-4-32K price",
        "The password is UTF-16LE encoded before hashing.",
        "The password is SCRAM-SHA-256 hashed.",
        "The password is AES-256-encrypted.",
        "The token is Base64URL-encoded.",
        "mysql --password %DB1_PASSWORD%",
        "Connect-Db -Password $config.Db1Password",
        "Connect-Db -Password $env:DB1_SERVICE_ACCOUNT_PASSWORD",
        # A label and "value" that are not a name and its value
        "const { token, value: tokenValue2 } = obj;",
        "set(token, value: Sha256Hash): void {",
        "struct Entry {\n    kind: Token,\n    value: Ed25519Point,\n}",
        '<input\n  type="password"\n  value={password1Value}\n/>',
        # <password> as a placeholder
        "<code>docker login -u <user> -p <password> registry1.example.com</code>",
        "mysql -u<user> -p<password> mydatabase1 </tmp/dump.sql",
        "docker build --secret id=token2,src=/tmp/token2 .",
        "--private-key /home/user1/key2",
        "grep password config2.yaml",
        "send the token localhost:8080 returns",
        "the token python:3.12-slim",
        "f'{token!r} token {token2!r}'",
        # XML and JSX elements that hold no secret
        "<password>required</password>",
        "<password>${env.DB_PASSWORD_2}</password>",
        "<privateKey>${user.home}/.ssh/id_rsa</privateKey>",
        "<privateKey>/home/service1/.ssh/id_rsa</privateKey>",
        "<password>@jdbc.password@</password>",
        "<password>#{bean.password}</password>",
        "<private-key>/etc/ssl/site1.key</private-key>",
        "<token>user_id2</token>",
        "<token>32 bytes</token>",
        "<Token>{token2}</Token>",
        "<Token>{tokens[0].value2}</Token>",
        "<passwordExpiry>2026-12-24T10:00</passwordExpiry>",
        "<password/><user>service1</user>",
        "<password></password><user>service1</user>",
        "<token>\n  <id>service1</id>\n</token>",
        # Slugs and file names that contain a token prefix
        "sk-learn-compatible-estimators",
        "sk-admin-panel-access-control-settings",
        "task-proj-rename-the-billing-module",
        "risk-admin-dashboard-access-review",
        "disk-service-account-cleanup-notes",
        "highs_and_lows_over_the_last_thirty_days_report",
        "ghr_v0.16.2_linux_amd64.tar.gz.sha256sum-file",
    ],
)
def test_ordinary_text_is_unchanged(text):
    assert redact_secrets(text) == text


@pytest.mark.parametrize(
    "text", ['if config["password"] == other:', "if password string == other:"]
)
def test_comparison_with_a_variable_is_not_flagged(text):
    assert may_contain_secrets(text) is False


def test_url_password_with_a_symbol_is_flagged():
    assert may_contain_secrets("https://bob:p-w1234@host/db") is True


@pytest.mark.parametrize("text", ["password=" + "x" * 2**20, 'password="' + "x" * 2**20 + '"'])
def test_a_long_value_does_not_multiply_memory(text):
    tracemalloc.start()
    try:
        assert redact_secrets(text) == "password=[REDACTED]"
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10 * len(text)
