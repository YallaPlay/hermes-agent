"""The session's own tools under Tool Search.

``agent_init`` appends the memory provider's tools and the context engine's tools to ``agent.tools``
after the registry build, so the registry's Tool Search assembly never saw them and would send
them eagerly beside the bridge. This module assembles them in: a session-local tool that defers
leaves ``tools[]`` for ``agent._session_local_tool_defs``, the catalog bridge dispatch reads
(``tool_search`` / ``tool_describe``) and the scope ``tool_call`` may reach. Init and every rebuild
(``agent.tool_snapshot``) share one assembly, so the first live surface equals a rebuilt one.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from tools import context as tool_context, deferral, schemas as tool_schemas
from tools.registry import registry
from tools.tool_search_catalog import BRIDGE_TOOL_NAMES
from tools.toolsets import agent_tool_surface

logger = logging.getLogger(__name__)


def _name(tool_def: Any) -> Optional[str]:
    return (tool_def.get("function") or {}).get("name") if isinstance(tool_def, dict) else None


def session_local_tool_names(agent, engine_names: Optional[set] = None) -> frozenset:
    """Names of the tools *agent* serves itself, outside the registry: its memory provider's tools
    and its context engine's (``engine_names`` when a rebuild has just staged them, else the
    agent's routing set). A name a registry tool owns is not one of them."""
    names: set = set()
    manager = getattr(agent, "_memory_manager", None)
    get_names = getattr(manager, "get_all_tool_names", None)
    get_schemas = getattr(manager, "get_all_tool_schemas", None)
    if callable(get_names):
        names.update(get_names())
    elif callable(get_schemas):
        names.update(schema.get("name") for schema in get_schemas() if isinstance(schema, dict))
    names.update(engine_names if engine_names is not None else (getattr(agent, "_context_engine_tool_names", None) or ()))
    return frozenset(n for n in names if isinstance(n, str) and n and registry.get_entry(n) is None)


def session_local_tool_defs(agent) -> list:
    """The session-local tool schemas *agent* holds behind the Tool Search bridge."""
    defs = getattr(agent, "_session_local_tool_defs", None)
    return list(defs) if isinstance(defs, list) else []


def session_local_deferred_names(agent) -> frozenset:
    """Names of :func:`session_local_tool_defs` — unregistered, so the registry-derived
    ``tool_call`` scope cannot see them."""
    return frozenset(n for n in map(_name, session_local_tool_defs(agent)) if n)


def defer_session_local_tools(agent, tool_defs: list, local_names: frozenset, enabled, disabled) -> tuple:
    """``(tool_defs, deferred_local_defs)``: *tool_defs* (a registry build with the session-local
    tools appended) assembled for Tool Search with those tools deferrable too. Redone from the
    uncollapsed registry definitions, since the registry build assembled before the append.
    Unchanged when Tool Search is off or no session-local tool is present."""
    local_names = frozenset(local_names) & {_name(t) for t in tool_defs}
    if not local_names or deferral.load_config_readonly().enabled == "off":
        return tool_defs, []
    raw = agent_tool_surface(agent, list(tool_schemas.get_tool_definitions(
        enabled_toolsets=enabled, disabled_toolsets=disabled, quiet_mode=True, skip_tool_search_assembly=True) or []))
    raw_names = {_name(t) for t in raw}
    extra = [t for t in tool_defs if _name(t) not in raw_names and _name(t) not in BRIDGE_TOOL_NAMES]
    try:
        assembled = deferral.assemble_tool_defs(
            raw + extra, context_length=deferral._resolve_active_context_length(), config=deferral.load_config(),
            session_local_names=local_names).tool_defs
    except Exception:  # health: allow BLE001 -- mirrors get_tool_definitions: assembly never breaks tool loading
        logger.warning("Tool search assembly of session-local tools skipped", exc_info=True)
        return tool_defs, []
    # A hosted scope runs only its allowlist (the bridge included), as get_tool_definitions filters.
    assembled = [t for t in assembled if tool_context.hosted_tool_refusal(_name(t)) is None]
    visible = {_name(t) for t in assembled}
    return assembled, [t for t in tool_defs if _name(t) in local_names and _name(t) not in visible]


def finalize_session_tool_surface(agent) -> None:
    """Defer the memory-provider and context-engine tools ``agent_init`` appended after the
    registry build, so the first live surface equals what a rebuild publishes."""
    if not getattr(agent, "tools", None):
        return
    new_defs, deferred = defer_session_local_tools(
        agent, list(agent.tools), session_local_tool_names(agent),
        getattr(agent, "enabled_toolsets", None), getattr(agent, "disabled_toolsets", None))
    agent._session_local_tool_defs = deferred
    if deferred:
        agent.tools = new_defs
        agent.valid_tool_names = {n for n in map(_name, new_defs) if n}
