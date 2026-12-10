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
