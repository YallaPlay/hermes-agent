"""Git commit attribution from the session owner or the profile's configured author."""

import subprocess

import pytest

import gateway.session_context as sc
from gateway.session_context import _VAR_MAP, set_session_vars
from terminal_backends import local_git_identity as gi
from terminal_backends.local import _make_run_env

_GIT_KEYS = ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL")


def _configure(monkeypatch, **roles):
    monkeypatch.setattr(gi, "_read_identity_config", lambda role: roles.get(role, ("", "")))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for key in _GIT_KEYS:
        monkeypatch.delenv(key, raising=False)
    saved_ctx = {name: var.get() for name, var in _VAR_MAP.items()}
    saved_engaged = sc._session_context_engaged
    _configure(monkeypatch, committer=("Agent Bot", "agent@example.com"))
    yield
    for var, val in zip(_VAR_MAP.values(), saved_ctx.values()):
        var.set(val)
    sc._session_context_engaged = saved_engaged


def test_email_owner_sets_author_and_configured_committer():
    env = {"HERMES_SESSION_USER_ID": "jane.doe@example.com"}
    gi.apply_git_identity_env(env)
    assert env["GIT_AUTHOR_NAME"] == "Jane Doe"
    assert env["GIT_AUTHOR_EMAIL"] == "jane.doe@example.com"
    assert env["GIT_COMMITTER_NAME"] == "Agent Bot"
    assert env["GIT_COMMITTER_EMAIL"] == "agent@example.com"


@pytest.mark.parametrize("owner", ["", "U012ABCDEF", "not an email@x", "a@b"])
def test_non_email_owner_injects_nothing(owner):
    env = {"HERMES_SESSION_USER_ID": owner}
    gi.apply_git_identity_env(env)
    assert not any(k in env for k in _GIT_KEYS)


@pytest.mark.parametrize("owner", ["", "uid:1000"])
def test_configured_author_covers_a_session_without_an_email_owner(monkeypatch, owner):
    _configure(monkeypatch, author=("", "john.roe@example.com"),
               committer=("Agent Bot", "agent@example.com"))
    env = {"HERMES_SESSION_USER_ID": owner, "HERMES_SESSION_USER_NAME": "ubuntu"}
    gi.apply_git_identity_env(env)
    assert env["GIT_AUTHOR_NAME"] == "John Roe"
    assert env["GIT_AUTHOR_EMAIL"] == "john.roe@example.com"
    assert env["GIT_COMMITTER_EMAIL"] == "agent@example.com"


def test_email_owner_outranks_configured_author(monkeypatch):
    _configure(monkeypatch, author=("Profile Owner", "owner@example.com"))
    env = {"HERMES_SESSION_USER_ID": "a@example.com"}
    gi.apply_git_identity_env(env)
    assert env["GIT_AUTHOR_EMAIL"] == "a@example.com"
    assert env["GIT_AUTHOR_NAME"] == "A"


def test_unreadable_config_injects_nothing_and_says_so(monkeypatch, caplog):
    monkeypatch.undo()
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: 1 / 0)
    env = {"HERMES_SESSION_USER_ID": "uid:1000"}
    with caplog.at_level("WARNING", logger=gi.logger.name):
        gi.apply_git_identity_env(env)
    assert not any(key in env for key in _GIT_KEYS)
    assert "git.author unreadable" in caplog.text


def test_configured_identity_is_read_from_config(monkeypatch):
    monkeypatch.undo()
    config = {"git": {"author": {"name": "", "email": "john.roe@example.com"},
                      "committer": {"name": "Agent Bot", "email": "agent@example.com"}}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    env = {"HERMES_SESSION_USER_ID": "uid:1000"}
    gi.apply_git_identity_env(env)
    assert env["GIT_AUTHOR_EMAIL"] == "john.roe@example.com"
    assert env["GIT_COMMITTER_NAME"] == "Agent Bot"


def test_explicit_exports_win():
    env = {"HERMES_SESSION_USER_ID": "a@example.com", "GIT_AUTHOR_EMAIL": "me@example.org",
           "GIT_COMMITTER_NAME": "Me"}
    gi.apply_git_identity_env(env)
    assert env["GIT_AUTHOR_EMAIL"] == "me@example.org"
    assert env["GIT_COMMITTER_NAME"] == "Me"


def test_empty_committer_config_leaves_committer_to_gitconfig(monkeypatch):
    _configure(monkeypatch)
    env = {"HERMES_SESSION_USER_ID": "a@example.com"}
    gi.apply_git_identity_env(env)
    assert env["GIT_AUTHOR_EMAIL"] == "a@example.com"
    assert "GIT_COMMITTER_NAME" not in env


def test_session_user_name_preferred_and_header_chars_stripped():
    env = {"HERMES_SESSION_USER_ID": "a@example.com", "HERMES_SESSION_USER_NAME": "Ann\n<Bee>"}
    gi.apply_git_identity_env(env)
    assert env["GIT_AUTHOR_NAME"] == "AnnBee"


def test_real_commit_through_run_env(tmp_path):
    set_session_vars(session_key="s1", session_id="s1", user_id="jane.doe@example.com")
    env = _make_run_env({})
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "--allow-empty", "-m", "x"],
                   check=True, env=env)
    out = subprocess.run(["git", "-C", str(tmp_path), "log", "-1", "--format=%an <%ae>|%cn <%ce>"],
                         check=True, capture_output=True, text=True).stdout.strip()
    assert out == "Jane Doe <jane.doe@example.com>|Agent Bot <agent@example.com>"
