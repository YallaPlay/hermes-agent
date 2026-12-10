"""Gateway ``session/load`` reports what a delegate child ran with."""
import asyncio

from acp_adapter.gateway_server import GatewayACPAgent
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


class _Editor:
    async def session_update(self, session_id, update, **kwargs):
        pass


async def _no_gateway():
    raise AssertionError('a delegate child must not reach the owner')


def test_gateway_load_session_reports_what_a_delegate_child_ran_with(tmp_path):
    """The observer shows the child's own model and effort, not the editor's current picks."""
    recorded = {
        'ran-high': ({'effort': 'high', 'enabled': True}, {'model': 'child-model', 'effort': 'high'}),
        'ran-off': ({'enabled': False}, {'model': 'child-model', 'effort': 'none'}),
        'ran-default': (None, {'model': 'child-model'}),
    }
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 'parent', 'acp', cwd=str(tmp_path))
        seed_messages(db, 'parent', {'role': 'user', 'content': 'parent turn'})
        for sid, (reasoning, _) in recorded.items():
            config = {'_delegate_from': 'parent'}
            if reasoning is not None:
                config['reasoning_config'] = reasoning
            seed_session(db, sid, 'subagent', parent_session_id='parent', model='child-model', model_config=config)
            seed_messages(db, sid, {'role': 'user', 'content': 'delegated goal'})
    agent = GatewayACPAgent.__new__(GatewayACPAgent)
    agent._home, agent._conn, agent._client = tmp_path, _Editor(), _no_gateway
    for sid, (_, run) in recorded.items():
        resp = asyncio.run(agent.load_session(cwd=str(tmp_path), session_id=sid, mcp_servers=[]))
        assert resp.field_meta['hermes']['subagentRun'] == run
