"""ACP historical catalog without storage initialization or an execution owner."""
import time
from pathlib import Path

from persistence_assembly import open_persistence_reader, profile_scope, store_exists
from acp_adapter.session import (
    _normalize_cwd_for_compare, _parse_model_config, _session_info, _updated_at_sort_key,
)

# A Slack-bot turn is wrapped in a runtime envelope whose first user message starts with this
# marker (the Slack runner's build_hermes_slack_prompt). Slack sessions persist as ACP sessions,
# so this content prefix is the only reliable Slack tell.
_SLACK_CONTEXT_PREFIX = "[Slack runtime context]"


def _is_slack_preview(preview):
    """True when a session's first-user-message preview marks a Slack session."""
    return str(preview or "").lstrip().startswith(_SLACK_CONTEXT_PREFIX)


def _store_scope(home):
    """The profile scope of *home*, a profile's folder."""
    return profile_scope(home=Path(home))


def read_catalog_rows(home, *, include_archived=False, archived_only=False):
    scope = _store_scope(home)
    if not store_exists(scope):
        return {}
    from hermes_cli.gateway_session_store import SurfaceLabelReader
    from persistence.conversation.sessions import SessionQuery, SessionWindow
    # The owner stores an editor thread as ``local`` with ``created_source='acp'``; the surface
    # labels match both in SQL, before the LIMIT.
    with open_persistence_reader(scope.profile_dir) as persistence:
        expanded = SurfaceLabelReader(persistence)._expand(["acp"])
        archive = {"include_archived": include_archived, "archived_only": archived_only}
        query = (SessionQuery(sources=("acp",), **archive) if expanded is None
                 else SessionQuery(sources=tuple(expanded[0]), local_created_sources=tuple(expanded[1]), **archive))
        entries = persistence.sessions.list_sessions(query, SessionWindow(limit=None))
        rows = [entry.as_list_row() for entry in entries]
        return {str(row["id"]): dict(row) for row in rows}


def _local_owners(persistence):
    """Physical id -> retained logical owner, from each private local creation receipt's lineage.
    A canonical reset or compression advances the receipt's physical target but keeps policy/FIFO
    on the creation id. Legacy reset histories have no receipt and stay independent chats."""
    owners = {}
    for receipt in persistence.bindings.list_lineages():
        for physical in receipt.lineage:
            owners[physical] = receipt.owner
    return owners


def read_local_owners(home):
    scope = _store_scope(home)
    if not store_exists(scope):
        return {}
    with open_persistence_reader(scope.profile_dir) as persistence:
        return _local_owners(persistence)


def logical_session_id(home, session_id):
    """The authority's logical id for an id an editor already holds: compression and a canonical
    reset advance the physical transcript, never the session identity (the local receipt's owner,
    else ``SessionAuthority.logical_owner``'s compression root)."""
    scope = _store_scope(home)
    if not store_exists(scope):
        return session_id
    with open_persistence_reader(scope.profile_dir) as persistence:
        lineage = persistence.lineage.lineage(session_id)
        root = lineage[0] if lineage else session_id
        return _local_owners(persistence).get(root, root)


def _lineage_parent(model_config):
    """The display parent of a fork (main's ACP ``_forked_from``) or a gateway branch
    (``_branched_from``), as the physical id it was taken from."""
    meta = _parse_model_config(model_config)
    return str(meta.get("_forked_from") or meta.get("_branched_from") or "").strip() or None


# A delegate child persists a mid-turn heartbeat at most once per minute; a few missed beats
# mean its worker died without ending the row.
_SUBAGENT_LIVE_WINDOW_SECONDS = 300.0


def _subagent_running(row, now=None):
    """Whether a delegate child's row shows a turn in flight: an open row with a fresh activity
    heartbeat. The child runs inside its parent's ``delegate_task`` (often in another process),
    so the row is the only cross-process liveness signal."""
    at = row.get("last_activity_at")
    if row.get("ended_at") is not None or at is None:
        return False
    try:
        return (now if now is not None else time.time()) - float(at) < _SUBAGENT_LIVE_WINDOW_SECONDS
    except (TypeError, ValueError):
        return False


def _subagent_rows(home):
    """Delegate children (``source='subagent'``) with at least one message, as listing rows."""
    scope = _store_scope(home)
    if not store_exists(scope):
        return []
    from persistence.conversation.sessions import SessionQuery, SessionWindow
    with open_persistence_reader(scope.profile_dir) as persistence:
        # A child follows its listed parent's visibility, not its own archived flag.
        query = SessionQuery(sources=("subagent",), include_children=True, min_message_count=1,
                             include_archived=True)
        return [dict(entry.as_list_row()) for entry in persistence.sessions.list_sessions(query, SessionWindow(limit=None))]


def _subagent_run(row):
    """Model and reasoning effort a delegate child's row records it ran with; a key is absent
    when the row does not record it."""
    from agent.reasoning_effort import requested_effort
    run = {}
    if model := str(row.get("model") or "").strip():
        run["model"] = model
    reasoning = _parse_model_config(row.get("model_config")).get("reasoning_config")
    if isinstance(reasoning, dict) and reasoning.get("enabled") is False:
        run["effort"] = "none"
    elif effort := requested_effort(reasoning):
        run["effort"] = effort
    return run


def read_subagent_transcript(home, session_id):
    """``(messages, message_count, running, run)`` of a delegate child (``source='subagent'``),
    else ``None``; ``run`` is the model and effort its row records.

    The owner's ``session.resume`` refuses a child (its parent's ``delegate_task`` runs it), so an
    editor opening one from the listing reads its stored transcript, observation-only.
    """
    scope = _store_scope(home)
    if not store_exists(scope):
        return None
    from persistence.conversation.messages import ConversationRequest
    with open_persistence_reader(scope.profile_dir) as persistence:
        record = persistence.sessions.get(session_id)
        if record is None or record.source != "subagent":
            return None
        row = record.as_session_row()
        messages = [m.as_openai_message() for m in persistence.messages.read_conversation(
            session_id, ConversationRequest())]
    return messages, int(row.get("message_count") or 0), _subagent_running(row), _subagent_run(row)


def catalog_sessions(home, cwd=None, *, include_archived=False, archived_only=False):
    """Listed editor conversations, newest first, plus the delegate children of listed ones.
    A row's ``parent_id`` names the listed conversation it nests under (a fork's or branch's
    origin, a child's delegator); a child carries ``subagent`` and ``running``; ``slack`` marks a
    Slack-bot original. Archived conversations are listed only with ``include_archived``, and
    only they with ``archived_only``."""
    normalized = _normalize_cwd_for_compare(cwd) if cwd else None
    owners = read_local_owners(home)
    results = {}
    logical = {}
    rows = read_catalog_rows(home, include_archived=include_archived, archived_only=archived_only)
    for sid, row in rows.items():
        # The listing projects a compressed chat's tip; the editor must hold the logical id.
        physical = sid
        sid = row.get("_lineage_root_id") or sid
        sid = owners.get(sid, sid)
        # Every physical segment of the conversation names it, so lineage taken from any
        # segment nests under the one listed row.
        for segment in (physical, sid, *(row.get("_lineage_ids") or ())):
            logical[str(segment)] = sid
        count = int(row.get("message_count") or 0)
        session_cwd = row.get('cwd') or _parse_model_config(row.get("model_config")).get("cwd", ".")
        if count <= 0 or (normalized and _normalize_cwd_for_compare(session_cwd) != normalized):
            continue
        info = _session_info(sid, session_cwd, row.get("model") or "", count, row.get("title"),
                             row.get("preview"), row.get("last_active") or row.get("started_at"))
        parent_id = _lineage_parent(row.get("model_config"))
        # A fork copies its parent's Slack envelope; only the original is a Slack session.
        info.update(parent_id=parent_id, slack=not parent_id and _is_slack_preview(row.get("preview")),
                    archived=bool(row.get("archived")))
        # One row per logical conversation: its most recently active segment represents it.
        held = results.get(sid)
        if held is None or _updated_at_sort_key(info.get("updated_at")) > _updated_at_sort_key(held.get("updated_at")):
            results[sid] = info
    for info in results.values():
        if info["parent_id"]:
            info["parent_id"] = logical.get(info["parent_id"], info["parent_id"])
    # Delegate children nest under a listed parent; they inherit its visibility, not their own cwd.
    children = []
    for row in _subagent_rows(home):
        parent_id = logical.get(str(row.get("parent_session_id") or ""))
        if parent_id not in results or str(row["id"]) in results:
            continue
        info = _session_info(str(row["id"]), row.get("cwd") or ".", row.get("model") or "",
                             int(row.get("message_count") or 0), row.get("title"), row.get("preview"),
                             row.get("last_active") or row.get("started_at"))
        info.update(parent_id=parent_id, subagent=True, running=_subagent_running(row))
        children.append(info)
    return sorted([*results.values(), *children],
                  key=lambda row: _updated_at_sort_key(row.get("updated_at")), reverse=True)


def group_session_families(rows):
    """Group a recency-sorted listing into fork/subagent families: a root plus every row reachable
    through ``parent_id`` links within the list. A row whose parent is not listed roots its own
    family, as clients nest lineage. Families keep the order of their freshest member and members
    keep input order, so a page cut on family boundaries never separates a parent from its
    children."""
    by_id = {row["session_id"]: row for row in rows}

    def root_of(row):
        seen = set()
        while True:
            sid = row["session_id"]
            if sid in seen:  # lineage cycle guard
                return sid
            seen.add(sid)
            parent = row.get("parent_id")
            if not parent or parent == sid or parent not in by_id:
                return sid
            row = by_id[parent]

    families = {}
    for row in rows:
        families.setdefault(root_of(row), []).append(row)
    return list(families.values())


def session_list_meta(row):
    """``session/list`` row ``_meta.hermes`` for one catalog row."""
    meta = {}
    if row.get("archived"):
        meta["archived"] = True
    # Lineage: the listed session this one nests under (a fork's origin, a child's delegator).
    if row.get("parent_id"):
        meta["forkedFrom"] = row["parent_id"]
    if row.get("subagent"):
        meta["isSubagent"] = True
        # No ACP turn exists for a child, so clients take its activity dot from here.
        if row.get("running"):
            meta["isRunning"] = True
    # Slack-bot sessions, so clients can badge them.
    if row.get("slack"):
        meta["slack"] = True
    # Progress marker for a session that advances in another process (Slack bot, CLI): clients
    # re-replay an open tab when the stored count moves.
    if row.get("history_len") is not None:
        meta["messageCount"] = row["history_len"]
    return meta
