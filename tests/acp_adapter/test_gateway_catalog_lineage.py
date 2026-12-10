"""Gateway session/list nests delegate children and forks under their listed parent."""
import asyncio
import time

from acp_adapter.catalog import catalog_sessions
from acp_adapter.gateway_server import GatewayACPAgent
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def _store(home):
    return open_persistence(profile_scope(home=home))


def _seed(home):
    cwd = str(home)
    with _store(home) as db:
        seed_session(db, 'parent', 'acp', cwd=cwd)
        seed_messages(db, 'parent', {'role': 'user', 'content': 'parent turn'})
        seed_session(db, 'child', 'subagent', cwd='/elsewhere', parent_session_id='parent',
                     model_config={'_delegate_from': 'parent'})
        seed_messages(db, 'child', {'role': 'user', 'content': 'delegated goal'})
        seed_session(db, 'fork', 'acp', cwd=cwd, model_config={'_forked_from': 'parent'})
        seed_messages(db, 'fork', {'role': 'user', 'content': 'forked turn'})
        seed_session(db, 'branch', 'acp', cwd=cwd, model_config={'_branched_from': 'parent'})
        seed_messages(db, 'branch', {'role': 'user', 'content': 'branched turn'})
        seed_session(db, 'cli-parent', 'cli', cwd=cwd)
        seed_messages(db, 'cli-parent', {'role': 'user', 'content': 'cli turn'})
        seed_session(db, 'cli-child', 'subagent', cwd=cwd, parent_session_id='cli-parent',
                     model_config={'_delegate_from': 'cli-parent'})
        seed_messages(db, 'cli-child', {'role': 'user', 'content': 'cli delegation'})


def _gateway(home):
    agent = GatewayACPAgent.__new__(GatewayACPAgent)
    agent._home = home
    return agent


def _listed_meta(agent, cwd, **kwargs):
    resp = asyncio.run(agent.list_sessions(cwd=cwd, **kwargs))
    return {s.session_id: (s.field_meta or {}).get('hermes', {}) for s in resp.sessions}


def test_catalog_lists_delegate_children_and_fork_lineage(tmp_path):
    _seed(tmp_path)
    rows = {row['session_id']: row for row in catalog_sessions(tmp_path, str(tmp_path))}
    # A child of an unlisted parent (a CLI chat) stays out; a listed parent's child is in,
    # whatever its own cwd.
    assert set(rows) == {'parent', 'child', 'fork', 'branch'}
    assert rows['child']['subagent'] is True and rows['child']['parent_id'] == 'parent'
    assert rows['fork']['parent_id'] == 'parent' and rows['branch']['parent_id'] == 'parent'
    assert rows['parent']['parent_id'] is None


def test_gateway_list_sessions_stamps_lineage_meta(tmp_path):
    _seed(tmp_path)
    meta = _listed_meta(_gateway(tmp_path), str(tmp_path))
    assert meta['child'] == {'forkedFrom': 'parent', 'isSubagent': True}
    assert meta['fork'] == {'forkedFrom': 'parent'} and meta['branch'] == {'forkedFrom': 'parent'}
    assert 'forkedFrom' not in meta['parent'] and 'isSubagent' not in meta['parent']


def test_gateway_list_sessions_marks_live_delegate_children_running(tmp_path):
    _seed(tmp_path)
    with _store(tmp_path) as db:
        for sid in ('live', 'ended', 'stale'):
            seed_session(db, sid, 'subagent', cwd='/elsewhere', parent_session_id='parent',
                         model_config={'_delegate_from': 'parent'})
            seed_messages(db, sid, {'role': 'user', 'content': f'{sid} goal'})
        db.sessions.touch_activity('live', time.time(), description='tool running: terminal')
        db.sessions.touch_activity('ended', time.time(), description='receiving stream response')
        db.sessions.end('ended', 'agent_close')
        db.sessions.touch_activity('stale', time.time() - 3600, description='receiving stream response')
    meta = _listed_meta(_gateway(tmp_path), str(tmp_path))
    assert meta['live'].get('isRunning') is True
    assert 'isRunning' not in meta['ended'] and 'isRunning' not in meta['stale']
    assert 'isRunning' not in meta['parent']
