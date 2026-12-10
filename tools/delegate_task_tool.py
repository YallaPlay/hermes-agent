"""The ``delegate_task`` model tool: its schema, the description built for each session, the shaping of a
model-sent call and the registration. ``agent.subagents.spawn.delegate_task`` does the work."""

from typing import Any

from agent.subagents import config as delegate_tool_config
from agent.subagents.spawn import delegate_task
from agent.subagents.config import _get_max_concurrent_children, _get_max_spawn_depth, _get_orchestrator_enabled
from tools.delegate_tool_tasks import _MAX_TASK_IMAGES
from tools.registry import registry


def check_delegate_requirements() -> bool:
    """Delegation has no external requirements -- always available."""
    return True


# ── OpenAI function-calling schema ──────────────────────────────────────────

def _build_top_level_description(*, independent_completions=None) -> str:
    """delegate_task description: ONLY guidance stated nowhere else in the schema
    (limits live in the 'tasks' parameter description, rebuilt per get_definitions())."""
    try:
        orchestration_available = _get_max_spawn_depth() >= 2 and _get_orchestrator_enabled()
    except Exception:
        orchestration_available = False
    # Mention recursion only where it's actually available. send_message is deliberately not named (gateway-internal
    # vocabulary); model_tools session-filters the list to tools the session has.
    if orchestration_available:
        restrictions_rule = (
            "- Children cannot call clarify, memory, or cronjob.\n"
            f"- Children can themselves delegate while depth remains (max_spawn_depth={_get_max_spawn_depth()}); the "
            "runtime derives this from depth automatically.\n"
        )
    else:
        restrictions_rule = "- Children cannot call delegate_task, clarify, memory, or cronjob.\n"
    from agent.subagents.config import _get_independent_completions

    if independent_completions is None:
        independent_completions = _get_independent_completions()
    delivery = _DELIVERY_INDEPENDENT if independent_completions else _DELIVERY_JOINED
    return _DESCRIPTION_HEAD.format(delivery=delivery) + restrictions_rule + _DESCRIPTION_TAIL

# The independent variant states the dispatch-time choice and its cost: a parent that meant to answer once but left
# tasks ungrouped is woken per result and spends a filler turn on each.
_DELIVERY_JOINED = " (one message per call)"
_DELIVERY_INDEPENDENT = (
    ", one message per `group`. Choose at dispatch: if you will respond only once ALL tasks are done, give every "
    "task the same `group`; give a task its own `group` only when you will act on its result the moment it lands, "
    "because each separate result re-enters alone and costs a turn"
)

_DESCRIPTION_DELIVERY = (
    "Required results return in this tool call by default. Use completion_policy='deferred' only when this "
    "answer does not need the results. Without a later-result consumer (including one-shot CLI and cron), "
    "even deferred calls wait and return results. Otherwise deferred calls return transcript paths and "
    "completions arrive BETWEEN turns{delivery}. Finish independent work, then END YOUR TURN. Never "
    "wait or poll transcripts, artifacts or CI for deferred children. Use action=list/steer/stop for live "
    "control, or action=continue for a finished child.\n\n"
)
_ONESHOT_DESCRIPTION_DELIVERY = "Parallel children are joined and their results return in this tool call.\n\n"
_DESCRIPTION_HEAD = (
    "Delegate reasoning-heavy, context-heavy, or parallel work to isolated subagents. Each has its own "
    "conversation, terminal and tools; only its final summary returns. Use execute_code for mechanical "
    "batches and direct calls for single tools. Children cannot ask the user questions.\n\n"
    + _DESCRIPTION_DELIVERY +
    "Not durable: /stop, /new or process exit halts the whole child tree, with interrupted completions and "
    "partial output. Use cronjob or terminal(background=True, notify=True, persist_on_release=True) for durable "
    "work.\n\n"
    "- Pass all needed context, including output language, tone and style; children have no conversation history.\n"
    "- Summaries are self-reports. For external side effects, require a URL, ID or absolute path and verify "
    "the result yourself before claiming success.\n"
    "- Children return findings, not tracked-work closures; the parent applies the transition.\n"
)
_DESCRIPTION_TAIL = (
    "- Children inherit the parent model unless pinned via delegation.provider / delegation.model in config.yaml."
)

def _build_dynamic_schema_overrides() -> dict:
    """Per-call schema overrides (ToolEntry.dynamic_schema_overrides): every
    get_definitions() pass rewrites the descriptions to the user's actual limits."""
    from agent.subagents.config import _get_independent_completions

    independent_completions = _get_independent_completions()
    overrides_params = {**DELEGATE_TASK_SCHEMA["parameters"]}
    # Copy properties so the static schema dict is never mutated.
    overrides_params["properties"] = {k: dict(v) for k, v in DELEGATE_TASK_SCHEMA["parameters"]["properties"].items()}
    tasks = overrides_params["properties"]["tasks"]
    tasks["maxItems"] = _get_max_concurrent_children()
    if independent_completions:
        tasks["items"] = {**tasks["items"], "required": ["goal", "group"]}
    else:
        tasks["items"] = {**tasks["items"], "properties": {
            k: v for k, v in tasks["items"]["properties"].items() if k != "group"
        }}

    # The active delegation provider's per-task parameters and guidance (delegation.backend; none for the
    # built-in default). Built from config with the rest of the definition, never per turn.
    from agent.subagents.routes import schema_extension
    extra_params, addendum = schema_extension(delegate_tool_config._load_config())
    if extra_params:
        tasks = overrides_params["properties"]["tasks"]
        tasks["items"] = {**tasks["items"], "properties": {**tasks["items"]["properties"], **extra_params}}
    description = _build_top_level_description(independent_completions=independent_completions)
    return {
        "description": f"{description}\n{addendum}" if addendum else description,
        "parameters": overrides_params,
    }

def _p(type_: str, description: str, **extra) -> dict:
    return {"type": type_, **extra, "description": description}

DELEGATE_TASK_SCHEMA: dict[str, Any] = {
    "name": "delegate_task",
    # description is a placeholder: the real text, and tasks.maxItems, are built per get_definitions() call by
    # _build_dynamic_schema_overrides() so the model sees the user's actual max_concurrent_children / max_spawn_depth.
    # Lazy (not at import) so cli.CLI_CONFIG isn't forced to load before the test conftest redirects HERMES_HOME.
    "description": (
        "Spawn one or more subagents in isolated contexts. "
        "Description is rebuilt at every get_definitions() call to reflect the user's current delegation limits."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            # The handler also accepts the legacy single-goal shape (top-level `goal`/`context`/`output_schema`),
            # wrapped into a one-entry batch at dispatch, and a per-task `role` (legacy, ignored: capability is
            # depth-derived). Both unadvertised on purpose (old transcripts only); do not re-add. maxItems is the
            # user's delegation.max_concurrent_children, set by _build_dynamic_schema_overrides(); a constant
            # here would misstate a configured limit. delegate_task() refuses a longer list with a clear error.
            "tasks": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "goal": _p(
                            "string",
                            "What this subagent should accomplish. Be specific and self-contained.",
                        ),
                        "context": _p(
                            "string",
                            "Background THIS child needs: file paths, error messages, constraints. Each child "
                            "sees only its own context — repeat shared background in every task that needs it.",
                        ),
                        "output_schema": _p(
                            "object",
                            "JSON Schema this child's final answer must validate against (told to the "
                            "child up front; parent validates with one bounded correction retry; result gains "
                            "schema_valid, plus schema_errors on failure — the child's raw text is still returned "
                            "as summary, never discarded). Keep it forgiving — require only fields you will read.",
                        ),
                        "images": _p(
                            "array",
                            "Images this child must SEE: local file paths or http(s) URLs — e.g. a "
                            "screenshot the user sent, a design mock, a chart. Vision-capable children receive the "
                            "pixels on their first turn; non-vision children get path hints for vision_analyze. Text "
                            "files do NOT belong here — put paths in 'context' instead.",
                            items={"type": "string"},
                            maxItems=_MAX_TASK_IMAGES,
                        ),
                        "group": _p(
                            "string",
                            "Result-delivery bucket. Tasks sharing a group return together in ONE message once all of "
                            "them finish; a task with its own group returns alone when it finishes. Does not order "
                            "execution; if B needs A's output, dispatch B after A returns.",
                        ),
                    },
                    "required": ["goal"],
                },
                "description": (
                    "One entry per subagent; several run in parallel. The user sets the entry limit with "
                    "delegation.max_concurrent_children. Required when spawning."
                ),
            },
            # `background` (bool) is also accepted — DEPRECATED, ignored: completion_policy decides whether a
            # top-level model call waits or detaches. Unadvertised; do not re-add.
            "completion_policy": _p(
                "string",
                "Whether this answer requires the result. 'required' (default) waits in this tool call; "
                "'deferred' returns immediately and delivers a later completion turn. Orchestrator children "
                "always wait for their own workers so they can synthesize the result.",
                enum=["required", "deferred"], default="required",
            ),
            "action": _p(
                "string",
                "Live control of running children: "
                "'list' = ids/goals/status/transcripts; 'steer' = queue "
                "course-correction text into one child without stopping it; 'stop' = end one child "
                "early (partial result still returns); 'continue' = give a FINISHED child a follow-up: "
                "it resumes its own conversation and returns like a spawn. "
                "Control actions return immediately; tasks are ignored unless spawning.",
                enum=["spawn", "list", "steer", "stop", "continue"], default="spawn",
            ),
            "subagent_id": _p("string", "Required for action='steer'/'stop'/'continue' (ids from the spawn response or action='list')."),
            "message": _p(
                "string",
                "Required for action='steer': the course correction, delivered to the child as a user "
                "message after its current tool calls. Be directive and specific. "
                "For 'continue': the child's next instruction.",
            ),
        },
        "required": [],
    },
}


_LIVE_CONTROL_PARAMS = frozenset({"action", "subagent_id", "message"})


def oneshot_delegate_function(function: dict) -> dict:
    """A built delegate_task definition minus live control and ``group``, for a one-shot or inline-gateway session
    (agent/oneshot_footprint.py): its children are joined inside the call, so ``action`` list/steer/stop never has a
    running child to reach, ``group`` never changes delivery, and the background-delivery paragraph never applies.
    The handler still accepts those arguments."""
    description = function.get("description") or ""
    for delivery in (_DELIVERY_INDEPENDENT, _DELIVERY_JOINED):
        description = description.replace(_DESCRIPTION_DELIVERY.format(delivery=delivery), _ONESHOT_DESCRIPTION_DELIVERY)
    params = function["parameters"]
    properties = {k: v for k, v in params["properties"].items() if k not in _LIVE_CONTROL_PARAMS}
    items = properties["tasks"]["items"]
    properties["tasks"] = {**properties["tasks"], "items": {
        **items, "properties": {k: v for k, v in items["properties"].items() if k != "group"},
        "required": [k for k in items["required"] if k != "group"],
    }}
    return {**function, "description": description, "parameters": {**params, "properties": properties}}


def session_joins_delegation(agent: Any) -> bool:
    """Whether *agent*'s top-level delegations join in the call because the ``delegate_task`` the model sees is the
    joined variant (a gateway session with ``delegation.gateway_mode`` inline). Dispatch follows the schema bytes,
    which ride the session's tools[] pin: a config change can never leave the model reading "results return in
    this tool call" while children detach, or the reverse. One-shot sessions keep their own fallback (and note)."""
    if getattr(agent, "_oneshot_session", None) is True:
        return False
    for tool in getattr(agent, "tools", None) or ():
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and function.get("name") == "delegate_task":
            return _ONESHOT_DESCRIPTION_DELIVERY in (function.get("description") or "")
    return False


def adopt_session_delegation_mode(agent: Any) -> None:
    """Re-freeze *agent*'s inline decision (``agent_joins_delegation``) from the ``delegate_task`` it carries once a
    fresh agent has restored its session's tools[] pin, so the pin is authoritative: a later rebuild from fresh
    definitions (compaction boundary, ``/reload mcp``, Bot Chat refresh) derives the session's variant, not the one
    the current config would build."""
    tools = getattr(agent, "tools", None) or ()
    if any(isinstance(tool, dict) and (tool.get("function") or {}).get("name") == "delegate_task" for tool in tools):
        agent._delegation_inline = session_joins_delegation(agent)


def _model_background_value(args: dict, parent_agent=None) -> bool:
    """Background flag for a MODEL-sent call, shared by ``run_agent._dispatch_delegate_task`` (the live path) and
    the registry fallback. Required results (the default) stay in the current tool call, so the parent cannot
    finalize before evidence that may change its answer arrives; only ``completion_policy='deferred'`` detaches
    (single tasks and fan-out batches alike: one async unit, one consolidated result). Any other value fails
    closed to required. An orchestrator subagent (depth > 0) always waits: it needs its workers' results within its
    own turn. Direct Python callers keep their explicit ``background`` argument."""
    if getattr(parent_agent, "_delegate_depth", 0) > 0:
        return False
    return str(args.get("completion_policy") or "required").strip().lower() == "deferred"

_MODEL_HIDDEN_TASK_FIELDS = {"acp_command", "acp_args"}

def _strip_model_hidden_task_fields(tasks: Any) -> Any:
    """Drop trusted-config-only task fields from model-supplied tasks (same list object back when nothing changed)."""
    if not isinstance(tasks, list) or not any(isinstance(t, dict) and _MODEL_HIDDEN_TASK_FIELDS & t.keys() for t in tasks):
        return tasks
    return [{k: v for k, v in t.items() if k not in _MODEL_HIDDEN_TASK_FIELDS} if isinstance(t, dict) else t for t in tasks]


registry.register(
    name="delegate_task",
    toolset="delegation",
    schema=DELEGATE_TASK_SCHEMA,
    handler=lambda args, **kw: delegate_task(
        goal=args.get("goal"), context=args.get("context"), tasks=_strip_model_hidden_task_fields(args.get("tasks")),
        max_iterations=args.get("max_iterations"), role=args.get("role"),
        background=_model_background_value(args, kw.get("parent_agent")), output_schema=args.get("output_schema"),
        images=args.get("images"), action=args.get("action"), subagent_id=args.get("subagent_id"), message=args.get("message"),
        parent_agent=kw.get("parent_agent"),
    ),
    check_fn=check_delegate_requirements,
    emoji="🔀",
    dynamic_schema_overrides=_build_dynamic_schema_overrides,
    # The single-task top-level shape, kept for old transcripts.
    compat_args=("goal", "context", "images", "max_iterations", "output_schema", "role"),
)
