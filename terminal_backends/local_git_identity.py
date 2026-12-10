"""Attribute agent git commits to the person the session works for.

The author is the session's ``HERMES_SESSION_USER_ID`` when that is an email, else
``git.author`` in config.yaml: a profile that belongs to one person names them there,
because a gateway-run session carries the host's OS identity (``uid:<n>``) or a chat
platform id, not a login email. Child processes get ``GIT_AUTHOR_*`` for that person and
``GIT_COMMITTER_*`` from ``git.committer``. Git env vars override repo/global gitconfig
without mutating it. With neither an email owner nor a configured author nothing is
injected, so gitconfig decides as before.
"""

import logging
import re

from hermes_cli import config as hermes_config

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f<>]")


def _clean(value: object) -> str:
    # Control chars or angle brackets would corrupt the commit header.
    return _CONTROL_RE.sub("", str(value or "")).strip()


def _name_from_email(email: str) -> str:
    local = email.split("@", 1)[0]
    return " ".join(p.capitalize() for p in re.split(r"[._\-+]+", local) if p) or local


def _read_identity_config(role: str) -> tuple[str, str]:
    """``git.<role>`` (``author`` or ``committer``) from config.yaml as (name, email)."""
    try:
        identity = ((hermes_config.load_config() or {}).get("git") or {}).get(role) or {}
        return _clean(identity.get("name")), _clean(identity.get("email"))
    except Exception:  # health: allow BLE001 -- a spawn must never fail on config; the warning keeps it visible
        # A silent fallback would misattribute the commit, so say so.
        logger.warning("git.%s unreadable; gitconfig decides the identity", role, exc_info=True)
        return "", ""


def _author(env: dict) -> tuple[str, str]:
    email = _clean(env.get("HERMES_SESSION_USER_ID"))
    if _EMAIL_RE.match(email):
        return _clean(env.get("HERMES_SESSION_USER_NAME")), email
    return _read_identity_config("author")


def apply_git_identity_env(env: dict) -> None:
    """Inject author/committer identity into *env* in place. Explicit
    ``GIT_AUTHOR_*`` / ``GIT_COMMITTER_*`` values already present win."""
    name, email = _author(env)
    if not _EMAIL_RE.match(email):
        return
    env.setdefault("GIT_AUTHOR_NAME", name or _name_from_email(email))
    env.setdefault("GIT_AUTHOR_EMAIL", email)
    committer_name, committer_email = _read_identity_config("committer")
    if committer_name and committer_email:
        env.setdefault("GIT_COMMITTER_NAME", committer_name)
        env.setdefault("GIT_COMMITTER_EMAIL", committer_email)
