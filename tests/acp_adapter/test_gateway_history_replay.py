"""A gateway ``session/load`` replays the stored transcript the way the editor rebuilds it.

The gateway viewer (``GatewayACPAgent._resume``) replays ``session.resume``'s live rows through
``acp_adapter.server._history_replay_updates``; these tests drive that attach end to end with a
stubbed gateway and read what the editor received."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from acp.schema import AgentPlanUpdate

from acp_adapter.gateway_server import GatewayACPAgent

TODOS = '{"todos":[{"id":"ship","content":"Ship it","status":"in_progress"}]}'


async def _load(monkeypatch, messages):
    """Updates the editor saw while ``session/load`` attached to a session holding *messages*."""
    monkeypatch.setattr('acp_adapter.catalog.logical_session_id', lambda home, held: 's')
    monkeypatch.setattr('acp_adapter.gateway_session_meta.model_state', lambda *a: None)
    monkeypatch.setattr('acp_adapter.gateway_session_meta.provenance_meta', lambda *a: None)
    snapshot = {'session_id': 's', 'messages': messages, 'prompts': [], 'pending': [], 'replay_epoch': 'e',
                'last_sequence': 1, 'execution_generation': 1, 'revision': 1, 'info': {}}

    async def rpc(method, **params):
        return {'runtime.describe': {'session_create': {'sources': ['acp']}, 'capabilities': []},
                'session.resume': snapshot, 'session.info': {}, 'config.set': {}, 'session.stats': {}}[method]

    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    gateway = type('Gateway', (), {})()
    gateway.events, gateway.rpc = asyncio.Queue(), rpc
    agent._gateway = gateway

    async def client():
        return gateway
    monkeypatch.setattr(agent, '_client', client)
    await asyncio.wait_for(agent.load_session(cwd='/', session_id='s'), 5)
    return [c.kwargs['update'] for c in agent._conn.session_update.await_args_list]


def _todo_rows(tool_name):
    return [
        {'role': 'user', 'content': 'plan it', 'row_id': 1},
        {'role': 'assistant', 'content': '', 'row_id': 2, 'tool_calls': [
            {'id': 'call_todo_1', 'type': 'function', 'function': {'name': tool_name, 'arguments': TODOS}}]},
        {'role': 'tool', 'tool_call_id': 'call_todo_1', 'tool_name': tool_name, 'content': TODOS, 'row_id': 3},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('tool_name', ['todo_list', 'todo'])
async def test_load_replays_the_native_plan_for_a_stored_todo_result(monkeypatch, tool_name):
    """The Todo tool is registered as ``todo_list``; ``todo`` is its legacy alias. Both rebuild the plan
    panel on reload (the replay compared against the literal ``"todo"`` only)."""
    updates = await _load(monkeypatch, _todo_rows(tool_name))
    plans = [u for u in updates if isinstance(u, AgentPlanUpdate)]
    assert len(plans) == 1
    assert [(e.content, e.status) for e in plans[0].entries] == [('Ship it', 'in_progress')]


@pytest.mark.asyncio
async def test_load_stamps_stored_row_times_on_replayed_chunks_and_tool_completions(monkeypatch):
    """vscode-hermes reads ``_meta.hermes.timestamp`` (ISO UTC) on replayed message chunks and tool
    completions to show when each was sent or finished. A row without a stored time stays meta-free, and the
    stamp composes with the compaction-summary flag."""
    from acp.schema import AgentMessageChunk, ToolCallProgress, ToolCallStart, UserMessageChunk
    from agent.context_compressor import SUMMARY_PREFIX

    def call(call_id):
        return {'id': call_id, 'type': 'function', 'function': {'name': 'search_files', 'arguments': '{"pattern":"x"}'}}

    updates = await _load(monkeypatch, [
        {'role': 'user', 'content': 'first question', 'timestamp': 1783000000.5, 'row_id': 1},
        {'role': 'assistant', 'content': 'first answer', 'timestamp': 1783000042.0, 'row_id': 2,
         'tool_calls': [call('c1'), call('c2')]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': '{}', 'timestamp': 1783000042.0, 'row_id': 3},
        {'role': 'tool', 'tool_call_id': 'c2', 'content': '{}', 'row_id': 4},
        {'role': 'user', 'content': 'no stamp here', 'row_id': 5},
        {'role': 'user', 'content': SUMMARY_PREFIX + '\n\n## Active Task\nDo the thing.', 'timestamp': 1783000100.0,
         'row_id': 6},
    ])
    users = [u.field_meta for u in updates if isinstance(u, UserMessageChunk)]
    assert users == [
        {'hermes': {'timestamp': '2026-07-02T13:46:40.500000+00:00'}},
        None,
        {'hermes': {'compactionSummary': True, 'timestamp': '2026-07-02T13:48:20+00:00'}},
    ]
    assert [u.field_meta for u in updates
            if isinstance(u, AgentMessageChunk) and u.content.text == 'first answer'] == [
        {'hermes': {'timestamp': '2026-07-02T13:47:22+00:00'}}]
    assert [u.field_meta for u in updates if isinstance(u, ToolCallStart)] == [None, None]
    completions = {u.tool_call_id: u.field_meta for u in updates if isinstance(u, ToolCallProgress)}
    assert completions == {'c1': {'hermes': {'timestamp': '2026-07-02T13:47:22+00:00'}}, 'c2': None}
    # The wire key the client reads.
    stamped = next(u for u in updates if isinstance(u, ToolCallProgress))
    assert stamped.model_dump(by_alias=True)['_meta'] == {'hermes': {'timestamp': '2026-07-02T13:47:22+00:00'}}
