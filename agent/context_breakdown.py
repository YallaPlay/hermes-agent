"""Live session context-window breakdown for UI surfaces.

Estimates system prompt tiers, tool schemas, and conversation history for the
category breakdown (with per-category drill-down rows), plus the session's
prompt-cache and compaction history. Overall occupancy retains its provider-usage or estimate
provenance; category estimates are not exact tokenizer counts or gate authority.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent.i18n import t

_SKILLS_BLOCK_RE = re.compile(r"<available_skills>.*?</available_skills>", re.DOTALL)
# ``- name: description`` entries inside the skills index (one per skill).
_SKILL_ENTRY_RE = re.compile(r"^\s*-\s+([\w:-]+)\s*:", re.MULTILINE)
# ``## path/to/file.md`` headings inside the project-context block (``prompt_builder.build_context_files_prompt``:
# one per loaded file).
_CONTEXT_FILE_RE = re.compile(r"^## (.+)$", re.MULTILINE)
_SUBAGENT_TOOL_NAMES = frozenset({"delegate_task"})

# A category at zero tokens is dropped from the payload, which reads as "not
# configured" - true for MCP, memory and skills, and false for the
# conversation. Every session has one, so hiding the row at zero makes an empty
# transcript indistinguishable from a breakdown that never measured it (#87903).
#
# The membership rule, stated so a later addition argues from the same
# principle rather than from "this one felt important": a category belongs
# here when zero is a MEASUREMENT of something every session has, not the
# ABSENCE of something optional. "conversation" qualifies because a session
# cannot not have a transcript, so zero means "nothing said yet" and is worth
# showing. "mcp", "memory", "skills" and "subagent_definitions" do not: zero
# there means the user configured none, which is what dropping the row already
# communicates, and a permanent 0-token row would be noise on most hosts.
# "system_prompt" and "tool_definitions" are always present too but are never
# zero in practice, so adding them would buy nothing.
_ALWAYS_REPORTED = frozenset({"conversation"})

# id -> (dashboard color, /context glyph); declaration order is display order. The label is
# ``gateway.context.category.<id>`` resolved when the payload is built (never at import).
_CATEGORIES = {
    "system_prompt": ("var(--context-usage-system)", "■"),
    "tool_definitions": ("var(--context-usage-tools)", "▣"),
    "rules": ("var(--context-usage-rules)", "▩"),
    "skills": ("var(--context-usage-skills)", "▤"),
    "mcp": ("var(--context-usage-mcp)", "▥"),
    "subagent_definitions": ("var(--context-usage-subagents)", "▦"),
    "memory": ("var(--context-usage-memory)", "▧"),
    "conversation": ("var(--context-usage-conversation)", "▨"),
}


def _category_label(category_id: str) -> str:
    return t(f"gateway.context.category.{category_id}")
_FREE_GLYPH = "·"
_CONTEXT_SOURCES = frozenset({"local_estimate", "provider_usage", "provider_usage_plus_estimate"})
_GRID_COLUMNS = 20
_GRID_ROWS = 5  # 100 cells → 1 cell per percent of the context window
_DETAILS_TABLE_LIMIT = 15  # display cap only; the underlying data keeps everything


def _chars_to_tokens(text: str) -> int:
    from agent.model_metadata import estimate_tokens_rough
    return estimate_tokens_rough(text)


def _json_tokens(value: Any) -> int:
    return _chars_to_tokens(json.dumps(value, ensure_ascii=False)) if value else 0


def _bytes_to_tokens(size: Optional[int]) -> Optional[int]:
    from agent.model_metadata import CHARS_PER_TOKEN
    return None if size is None else (int(size) + 3) // CHARS_PER_TOKEN


def _skills_block(stable: str) -> str:
    """The live ``<available_skills>`` block inside the stable tier, or ''."""
    m = _SKILLS_BLOCK_RE.search(stable)
    return m.group(0) if m else ""


def _tool_name(tool: dict) -> str:
    fn = tool.get("function") if isinstance(tool, dict) else None
    return str((fn if isinstance(fn, dict) else tool).get("name") or "")


def _split_tools(tools: Sequence[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    builtin: list[dict] = []
    mcp: list[dict] = []
    subagent: list[dict] = []
    for tool in tools:
        name = _tool_name(tool)
        bucket = mcp if name.startswith("mcp_") else subagent if name in _SUBAGENT_TOOL_NAMES else builtin
        bucket.append(tool)
    return builtin, mcp, subagent


def _memory_blocks(agent: Any) -> tuple[str, str]:
    memory_block = user_block = ""
    store = getattr(agent, "_memory_store", None)
    try:
        if store is not None and getattr(agent, "_memory_enabled", True):
            memory_block = store.format_for_system_prompt("memory") or ""
        if store is not None and getattr(agent, "_user_profile_enabled", True):
            user_block = store.format_for_system_prompt("user") or ""
    except Exception:
        pass
    return memory_block, user_block


def _injected_memory_blocks(agent: Any) -> tuple[str, str]:
    """This turn's user-message injections as sent: the fenced external-memory prefetch (Mnemosyne) and the
    ``pre_llm_call`` plugin context, stashed by ``build_turn_context``. They reach the model only through the
    current user message, never the system prompt."""
    from agent.memory_context import build_memory_context_block
    prefetch, plugin_ctx = (getattr(agent, name, "") for name in ("_last_ext_prefetch_cache", "_last_plugin_user_context"))
    prefetch = prefetch if isinstance(prefetch, str) else ""
    plugin_ctx = plugin_ctx if isinstance(plugin_ctx, str) else ""
    return (build_memory_context_block(prefetch) if prefetch.strip() else ""), plugin_ctx


def _without_injection(messages: list[dict], injection: str) -> list[dict]:
    """*messages* with *injection* taken off the latest user message (its ``api_content`` sidecar or the text
    part appended to list content, both composed by ``turn_context.compose_multimodal_context_part``), so the
    Memory category does not count it a second time."""
    if not injection:
        return messages
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        sidecar, content = msg.get("api_content"), msg.get("content")
        if isinstance(sidecar, str) and sidecar.endswith("\n\n" + injection):
            stripped = {**msg, "api_content": sidecar[:-len(injection) - 2]}
        elif isinstance(content, list) and any(isinstance(p, dict) and p.get("text") == injection for p in content):
            stripped = {**msg, "content": [p for p in content if not (isinstance(p, dict) and p.get("text") == injection)]}
        else:
            return messages
        return [*messages[:idx], stripped, *messages[idx + 1:]]
    return messages


def _strip_blocks(text: str, *blocks: str) -> str:
    for block in blocks:
        if block:
            text = text.replace(block, "")
    return text.strip()


def _join(*parts: str) -> str:
    return "\n\n".join(part for part in parts if part).strip()


def _glyph(cat: dict[str, Any]) -> str:
    return _CATEGORIES.get(str(cat.get("id") or ""), (None, "▪"))[1]


def context_display_source(compressor: Any) -> str:
    """Distinguish the built-in preflight display seed from a provider reading.

    Engines without the built-in real-usage ledger own their occupancy figure.
    A seed never updates that ledger, even if its number later matches real usage.
    """
    real = getattr(compressor, "last_real_prompt_tokens", None)
    shown = getattr(compressor, "last_prompt_tokens", 0) or 0
    return "local_estimate" if isinstance(real, (int, float)) and shown > 0 and shown != real else "provider_usage"


def context_usage_fields(compressor: Any) -> dict[str, Any]:
    """Current occupancy only; lifetime throughput is never a context fallback."""
    used = max(0, getattr(compressor, "last_prompt_tokens", 0) or 0)
    maximum = getattr(compressor, "context_length", 0) or 0
    source = context_display_source(compressor)
    if not used and getattr(compressor, "awaiting_real_usage_after_compression", False):
        used = max(0, getattr(compressor, "last_compression_rough_tokens", 0) or 0)
        source = "local_estimate"
    if not used or not maximum:
        return {}
    used = min(used, maximum)
    return {"context_used": used, "context_max": maximum,
            "context_percent": max(0, min(100, round(used / maximum * 100))),
            "context_source": source, "context_estimated": source != "provider_usage"}


def _categories(system_prompt: str, skills: str, tools: Sequence[dict], messages: list[dict],
                rules: str = "", memory: str = "", memory_detail: Optional[list[dict]] = None) -> dict[str, Any]:
    """The category list in display order and its estimated total. Each category carries its ``detail``
    drill-down rows (``{"label", "tokens"}``, ``tokens`` None for an informational row); *memory_detail*
    splits the memory rows when the caller rendered the blocks apart."""
    from agent.model_metadata import estimate_messages_tokens_rough
    builtin_tools, mcp_tools, subagent_tools = _split_tools(tools)
    tokens_by_id = {
        "system_prompt": _chars_to_tokens(system_prompt),
        "tool_definitions": _json_tokens(builtin_tools),
        "rules": _chars_to_tokens(rules),
        "skills": _chars_to_tokens(skills),
        "mcp": _json_tokens(mcp_tools),
        "subagent_definitions": _json_tokens(subagent_tools),
        "memory": _chars_to_tokens(memory),
        "conversation": estimate_messages_tokens_rough(messages),
    }
    detail_by_id = {
        "system_prompt": [],
        "tool_definitions": _tool_detail(builtin_tools),
        "rules": _rules_detail(rules),
        "skills": _skills_detail(skills),
        "mcp": _tool_detail(mcp_tools),
        "subagent_definitions": _tool_detail(subagent_tools),
        "memory": _memory_detail(memory, "") if memory_detail is None else memory_detail,
        "conversation": _conversation_detail(messages),
    }
    return {
        "categories": [
            {"color": color, "detail": detail_by_id[category_id], "id": category_id,
             "label": _category_label(category_id), "tokens": tokens_by_id[category_id]}
            for category_id, (color, _glyph_) in _CATEGORIES.items()
            if tokens_by_id[category_id] > 0 or category_id in _ALWAYS_REPORTED
        ],
        "estimated_total": sum(tokens_by_id.values()),
    }


def _tool_detail(tools: Sequence[dict]) -> list[dict[str, Any]]:
    """One row per tool schema, costliest first."""
    rows = [{"label": _tool_name(tool) or "(unnamed)", "tokens": _json_tokens(tool)} for tool in tools]
    return sorted(rows, key=lambda row: -int(row["tokens"]))


def _rules_detail(context: str) -> list[dict[str, Any]]:
    """One row per loaded context file (the ``##`` headings in the project-context block)."""
    headings = list(_CONTEXT_FILE_RE.finditer(context))
    return [{"label": match.group(1).strip(),
             "tokens": _chars_to_tokens(context[match.start():headings[i + 1].start() if i + 1 < len(headings) else len(context)])}
            for i, match in enumerate(headings)]


def _skills_detail(skills_index: str) -> list[dict[str, Any]]:
    count = len(_SKILL_ENTRY_RE.findall(skills_index))
    return [{"label": f"{count} skills indexed", "tokens": None}] if count else []


def _memory_detail(memory_block: str, user_block: str, injected_prefetch: str = "",
                   injected_plugin_ctx: str = "") -> list[dict[str, Any]]:
    rows = []
    if memory_block:
        rows.append({"label": "Agent memory", "tokens": _chars_to_tokens(memory_block)})
    if user_block:
        rows.append({"label": "User profile", "tokens": _chars_to_tokens(user_block)})
    if injected_prefetch:
        rows.append({"label": "Memory provider prefetch (injected this turn)", "tokens": _chars_to_tokens(injected_prefetch)})
    if injected_plugin_ctx:
        rows.append({"label": "Plugin context (injected this turn)", "tokens": _chars_to_tokens(injected_plugin_ctx)})
    return rows


def _conversation_detail(messages: Sequence[dict]) -> list[dict[str, Any]]:
    """Message counts and estimates by role: user, assistant, tool, system, then any other role."""
    from agent.model_metadata import estimate_messages_tokens_rough
    by_role: dict[str, list[dict]] = {}
    for msg in messages:
        by_role.setdefault(str(msg.get("role") or "other"), []).append(msg)
    order = [role for role in ("user", "assistant", "tool", "system") if role in by_role]
    order += [role for role in by_role if role not in order]
    return [{"label": f"{len(by_role[role])} {role} message{'s' if len(by_role[role]) != 1 else ''}",
             "tokens": estimate_messages_tokens_rough(by_role[role])} for role in order]


def _session_cache_stats(agent: Any) -> Optional[dict[str, Any]]:
    """Session-cumulative prompt-cache stats from the live agent's counters (``agent.turn_usage``). Hit rate =
    cache_read / (uncached input + cache_read + cache_write) over every API call so far. None before any prompt
    traffic (or when the provider never reports usage), so a UI hides the row instead of showing 0%."""
    def _int(name: str) -> int:
        try:
            return max(0, int(getattr(agent, name, 0) or 0))
        except (TypeError, ValueError):
            return 0

    read, write, uncached = (_int(name) for name in (
        "session_cache_read_tokens", "session_cache_write_tokens", "session_input_tokens"))
    total_prompt = uncached + read + write
    if total_prompt <= 0:
        return None
    return {"read_tokens": read, "write_tokens": write, "uncached_input_tokens": uncached,
            "hit_percent": round(read / total_prompt * 100, 1), "api_calls": _int("session_api_calls")}


def _compaction_events(persistence: Any, session_id: str) -> list[dict[str, Any]]:
    """One event per compaction boundary of *session_id*, from its stored rows (``include_compacted``: the live
    and compaction-archived rows; rewound rows are not history). A boundary is a summary-handoff row (the
    ``compressed_summary`` flag, or ``classify_summary_content`` for rows stored before the flag); rows written
    within one second are one compaction, and a summary repeated verbatim is the same compaction carried
    forward. ``messages_before`` counts the archived rows since the previous boundary (the turns that
    compaction summarized away); None when the transcript holds no archived rows."""
    from agent.context_compressor import ContextCompressor
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from persistence.core.conventions import RowVisibility
    rows = [row for row in persistence.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.ALL))
            if row.visibility is not RowVisibility.REWOUND]
    archived = [int(row.id) for row in rows if row.visibility is RowVisibility.COMPACTION_ARCHIVED]
    seen: set[str] = set()
    groups: list[list[Any]] = []
    for row in sorted(rows, key=lambda r: (float(r.timestamp or 0), int(r.id))):
        content = row.content if isinstance(row.content, str) else str(row.content or "")
        if not (row.compressed_summary or ContextCompressor.classify_summary_content(content) is not None):
            continue
        if content.strip() in seen:
            continue
        seen.add(content.strip())
        if groups and float(row.timestamp or 0) - float(groups[-1][-1].timestamp or 0) < 1.0:
            groups[-1].append(row)
        else:
            groups.append([row])
    events, previous = [], 0
    for group in groups:
        ids = {int(row.id) for row in group}
        boundary = max(ids)
        events.append({
            "timestamp": float(group[0].timestamp or 0) or None,
            "summary_tokens": max(_chars_to_tokens(str(row.content or "")) for row in group),
            "messages_before": sum(1 for mid in archived if previous < mid < boundary and mid not in ids)
            if archived else None,
        })
        previous = boundary
    return events


def _compaction_stats(agent: Any) -> Optional[dict[str, Any]]:
    """Compaction history and the active failure cooldown for the live session, read through the agent's
    storage interface handle (``agent.persistence``). ``count`` is the larger of the live compressor's
    ``compression_count`` (this process) and the stored boundaries (across restarts). None when the session
    never compacted and no cooldown is active, so a UI hides the row."""
    import time
    events: list[dict[str, Any]] = []
    failure = None
    persistence = getattr(agent, "persistence", None)
    session_id = getattr(agent, "session_id", None)
    if persistence is not None and isinstance(session_id, str) and session_id:
        try:
            events = _compaction_events(persistence, session_id)
        except Exception:  # health: allow BLE001 -- a display read must never break the breakdown
            events = []
        try:
            now = time.time()
            if (cooldown := persistence.messages.read_compression_cooldown(session_id, now)) is not None:
                failure = {"error": cooldown.error, "cooldown_until": cooldown.until,
                           "remaining_seconds": round(max(0.0, cooldown.until - now))}
        except Exception:  # health: allow BLE001 -- a display read must never break the breakdown
            failure = None
    try:
        live_count = max(0, int(getattr(getattr(agent, "context_compressor", None), "compression_count", 0) or 0))
    except (TypeError, ValueError):
        live_count = 0
    count = max(live_count, len(events))
    if count <= 0 and failure is None:
        return None
    return {"count": count, "events": events, **({"failure": failure} if failure else {})}


def stored_context_breakdown(system_prompt: str, tools: Sequence[dict], messages: list[dict]) -> dict[str, Any]:
    """Categories and estimated total from a frozen system prompt and tool schemas, without an agent. Only an
    agent re-renders the prompt's tiers apart, so ``rules`` and ``memory`` count inside ``system_prompt``."""
    skills_index = _skills_block(system_prompt)
    return _categories(_strip_blocks(system_prompt, skills_index), skills_index, tools, messages)


def compute_session_context_breakdown(agent: Any, messages: Optional[list[dict]] = None) -> dict[str, Any]:
    """Return a Cursor-style context usage breakdown for one live agent."""
    from agent.prompt_cache_clock import cache_window_payload
    from agent.usage_anchor import anchored_reading
    from agent.system_prompt import build_system_prompt_parts

    messages = messages or []
    parts = build_system_prompt_parts(agent)
    stable = parts.get("stable", "") or ""
    skills_index = _skills_block(stable)
    memory_block, user_block = _memory_blocks(agent)
    injected_prefetch, injected_plugin_ctx = _injected_memory_blocks(agent)
    system_prompt_text = _join(
        _strip_blocks(stable, skills_index), _strip_blocks(parts.get("volatile", "") or "", memory_block, user_block)
    )
    breakdown = _categories(system_prompt_text, skills_index, list(getattr(agent, "tools", None) or []),
                            _without_injection(messages, "\n\n".join(p for p in (injected_prefetch, injected_plugin_ctx) if p)),
                            rules=parts.get("context", "") or "",
                            memory=_join(memory_block, user_block, injected_prefetch, injected_plugin_ctx),
                            memory_detail=_memory_detail(memory_block, user_block, injected_prefetch, injected_plugin_ctx))
    estimated_total = breakdown["estimated_total"]

    comp = getattr(agent, "context_compressor", None)
    context_max = int(getattr(comp, "context_length", 0) or 0) if comp else 0
    # Usage-anchored figure (provider-exact tokens of a response + delta of what was
    # appended since) beats last_prompt_tokens (lags) and the heuristic. Prefer the
    # turn-base anchor: on reasoning models later same-turn responses inflate
    # prompt_tokens with replayed thinking that evaporates at the turn boundary, so
    # anchoring on the LAST response makes the meter sawtooth. Fall back to the
    # last-response anchor, then measured, then estimated.
    reading = (anchored_reading(messages, getattr(agent, "_turn_base_usage_anchor", None), charge_stale_thinking=False)
               or anchored_reading(messages, getattr(agent, "_usage_anchor", None)))
    if reading is None:
        measured_used = int(getattr(comp, "last_prompt_tokens", 0) or 0) if comp else 0
        context_used = measured_used if measured_used > 0 else estimated_total
        source = context_display_source(comp) if measured_used > 0 else "local_estimate"
    else:
        context_used, source = reading
    # A single prompt can never exceed the model window; any excess is estimate drift.
    if context_max:
        context_used = min(context_used, context_max)

    return {
        **breakdown,
        "cache": _session_cache_stats(agent),
        "compaction": _compaction_stats(agent),
        "context_max": context_max,
        "context_percent": max(0, min(100, round(context_used / context_max * 100))) if context_max else 0,
        "context_used": context_used,
        "context_source": source,
        "context_estimated": source != "provider_usage",
        "model": getattr(agent, "model", "") or "",
        "prompt_cache": cache_window_payload(agent),
    }


def compute_context_details(agent: Any) -> dict[str, Any]:
    """Expanded per-skill / per-toolset cost listing for ``/context all``.

    Reuses the ``hermes prompt-size`` attribution (index-line bytes from the
    live skills block; schema bytes via the registry's tool→toolset map).
    """
    from hermes_cli.prompt_size import _compute_skills_breakdown, _compute_toolsets_breakdown
    from agent.system_prompt import build_system_prompt_parts

    skills_block = _skills_block(build_system_prompt_parts(agent).get("stable", "") or "")
    tools = list(getattr(agent, "tools", None) or [])
    return {
        "skills": [
            {
                "name": entry.get("name", ""),
                "index_tokens": _bytes_to_tokens(entry.get("index_line_bytes")) or 0,
                "skill_md_tokens": _bytes_to_tokens(entry.get("skill_md_bytes")),
            }
            for entry in (_compute_skills_breakdown(skills_block) if skills_block else [])
        ],
        "toolsets": [
            {
                "toolset": group.get("toolset", ""),
                "tool_count": int(group.get("tool_count", 0) or 0),
                "schema_tokens": _bytes_to_tokens(group.get("json_bytes")) or 0,
            }
            for group in (_compute_toolsets_breakdown(tools) if tools else [])
        ],
    }


# ── /context rendering (CLI + gateway) ──────────────────────────────────────
# Pure text renderers over the payload above. The gateway skips the glyph grid
# (monospace is not guaranteed on messaging platforms).


def render_context_grid(payload: dict[str, Any]) -> list[str]:
    """Glyph grid: 100 cells, one per percent of the context window; categories
    fill in declaration order, the remainder is free space."""
    context_max = int(payload.get("context_max") or 0)
    total_cells = _GRID_COLUMNS * _GRID_ROWS
    cells: list[str] = []
    if context_max > 0:
        for cat in payload.get("categories") or []:
            tokens = int(cat.get("tokens") or 0)
            # never render a nonzero category as invisible
            n = round(tokens / context_max * total_cells) or (1 if tokens > 0 else 0)
            cells.extend([_glyph(cat)] * n)
        cells = cells[:total_cells]
    cells.extend([_FREE_GLYPH] * (total_cells - len(cells)))
    return [" ".join(cells[row * _GRID_COLUMNS:(row + 1) * _GRID_COLUMNS]) for row in range(_GRID_ROWS)]


def render_context_category_lines(payload: dict[str, Any]) -> list[str]:
    """Render the 'Estimated usage by category' table as plain-text lines."""
    categories = payload.get("categories") or []
    context_max = int(payload.get("context_max") or 0)
    estimated_total = int(payload.get("estimated_total") or 0)
    denom = context_max or estimated_total

    lines = [t("gateway.context.category_header")]
    if not categories:
        return [*lines, t("gateway.context.no_data_yet")]
    free_label = t("gateway.context.free_space")
    width = max(len(free_label), *(len(str(cat.get("label") or "")) for cat in categories))
    for cat in categories:
        tokens, label = int(cat.get("tokens") or 0), str(cat.get("label") or cat.get("id") or "")
        lines.append(t("gateway.context.category_row", glyph=_glyph(cat), label=f"{label:<{width}}",
                       tokens=f"{tokens:>9,}", pct=f"{tokens / denom * 100 if denom else 0.0:>5.1f}"))
    if context_max > 0:
        free = max(0, context_max - estimated_total)
        lines.append(t("gateway.context.category_row", glyph=_FREE_GLYPH, label=f"{free_label:<{width}}",
                       tokens=f"{free:>9,}", pct=f"{free / context_max * 100:>5.1f}"))
    return lines


def _toolset_row(group: dict[str, Any]) -> str:
    return t("gateway.context.toolset_row", toolset=f"{group['toolset']:<24}", count=f"{group['tool_count']:>3}",
             tokens=f"{group['schema_tokens']:>8,}")


def _skill_row(entry: dict[str, Any]) -> str:
    name = str(entry.get("name") or "")
    if len(name) > 28:
        name = name[:27] + "…"
    md = entry.get("skill_md_tokens")
    md_str = f"~{md:>8,}" if md is not None else f"{t('gateway.context.not_available'):>8}"
    return t("gateway.context.skill_row", name=f"{name:<28}", index_tokens=f"{entry['index_tokens']:>6,}", md_tokens=md_str)


def _table(lines: list[str], title: str, rows: list[dict[str, Any]], fmt) -> None:
    """Append a titled, display-capped table (blank-separated from a preceding one)."""
    if not rows:
        return
    if lines:
        lines.append("")
    lines.append(title)
    lines.extend(fmt(row) for row in rows[:_DETAILS_TABLE_LIMIT])
    if len(rows) > _DETAILS_TABLE_LIMIT:
        lines.append(t("gateway.context.and_more", count=len(rows) - _DETAILS_TABLE_LIMIT))


def render_context_details_lines(details: dict[str, Any]) -> list[str]:
    """Render the expanded ``/context all`` per-skill / per-toolset tables."""
    lines: list[str] = []
    _table(lines, t("gateway.context.toolsets_title"), details.get("toolsets") or [], _toolset_row)
    _table(lines, t("gateway.context.skills_title"), details.get("skills") or [], _skill_row)
    return lines


def render_context_breakdown_lines(
    payload: dict[str, Any],
    *,
    details: Optional[dict[str, Any]] = None,
    grid: bool = True,
) -> list[str]:
    """Full /context view. ``grid`` prepends the glyph grid (CLI; the gateway
    keeps its own gauge); ``details`` appends the expanded listings."""
    lines: list[str] = [*render_context_grid(payload), ""] if grid else []
    lines.extend(render_context_category_lines(payload))

    context_max = int(payload.get("context_max") or 0)
    if context_max > 0:
        used, pct = int(payload.get("context_used") or 0), int(payload.get("context_percent") or 0)
        mark = "~" if payload.get("context_estimated") else ""
        lines.extend(["", t("gateway.context.window_line", mark=mark, used=f"{used:,}", max=f"{context_max:,}", pct=pct)])
        source = payload.get("context_source")
        if source:
            source_label = t(f"gateway.context.source.{source}") if source in _CONTEXT_SOURCES else source
            lines.append(t("gateway.context.source_line", source=source_label))
    from agent.prompt_cache_clock import render_prompt_cache_line
    if cache_line := render_prompt_cache_line(payload.get("prompt_cache")):
        lines.append(cache_line)

    if details is None:
        lines.extend(["", t("gateway.context.hint_all")])
    elif detail_lines := render_context_details_lines(details):
        lines.extend(["", *detail_lines])
    return lines
